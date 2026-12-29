"""align.py — 정답을 아는 합성 데이터 (프레임 누락·수신 시각 흔들림) + segment.py --align 경로."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hgdagger import align as A
from hgdagger import side_log
from hgdagger.segment import SegParams, segment_episode

FPS = 30.0


def motion(t):
    """관절 8개의 부드러운 움직임 (rad)."""
    t = np.asarray(t, float)[:, None]
    w = np.array([0.31, 0.47, 0.23, 0.39, 0.53, 0.29, 0.17, 0.11])
    ph = np.arange(8) * 0.7
    return 0.6 * np.sin(2 * np.pi * w * t + ph) + 0.2 * np.sin(2 * np.pi * 3 * w * t)


def make(n=1500, rise=1000.0, lag=0.33, drop_at=700, jitter=0.004, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    true = rise + lag + k / FPS + (k >= drop_at) / FPS            # drop_at 에서 프레임 하나 빠짐
    S = motion(true)
    ts = np.arange(rise - 2.0, true[-1] + 2.0, 1 / 125)          # 125 Hz 관절 수신
    recv = ts + np.abs(rng.normal(0, jitter, len(ts)))           # 수신 지연 흔들림
    Q = motion(ts)                                                # 값은 실제 시각의 측정값, 기록 시각은 수신 시각
    side = dict(t=recv, Q=Q, windows=[(rise, rise + n / FPS + 0.7)], path="synthetic")
    o = np.argsort(side["t"]); side["t"], side["Q"] = side["t"][o], side["Q"][o]
    return side, dict(episode=0, n=n, fps=FPS, S=S), true


class TestAlign(unittest.TestCase):
    def test_recovers_frame_times_with_dropped_frame(self):
        side, ep, true = make()
        r = A.align_episode(side, ep)
        ft = np.asarray(r["frame_times"])
        err = np.abs(ft - true)
        self.assertLess(np.percentile(err, 99), 1 / 60, err.max())        # 목표: 1/60 s 이내
        self.assertTrue(r["ok"], r)
        self.assertTrue(any(abs(s["frame"] - 700) <= 15 for s in r["lag_steps"]), r["lag_steps"])
        self.assertTrue(np.all(np.diff(ft) >= 0))

    def test_picks_right_record_window(self):
        side, ep, true = make()
        side["windows"] = [(900.0, 905.0), side["windows"][0], (1200.0, 1260.0)]
        r = A.align_episode(side, ep)
        self.assertAlmostEqual(r["record_rise"], 1000.0)
        self.assertLess(np.abs(np.asarray(r["frame_times"]) - true).max(), 0.05)

    def test_static_episode_not_ok(self):
        side, ep, _ = make()
        ep["S"] = np.zeros_like(ep["S"]); side["Q"] = np.zeros_like(side["Q"])
        self.assertFalse(A.align_episode(side, ep)["ok"])

    def test_load_side_formats(self):
        tmp = Path(tempfile.mkdtemp())
        names = list(A.JOINTS) + ["head_p"]
        rows = [dict(t=0.0, k="meta"), dict(t=1.0, k="rec", topic="/record", d=True)]
        for i in range(5):
            rows.append(dict(t=1.0 + i * 0.01, k="js", tj=1.0 + i * 0.01 - 0.002, name=names, pos=[i * 0.1] * 9))
        rows.append(dict(t=2.0, k="rec", topic="/record", d=False))
        (tmp / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        s = A.load_side(tmp / "a.jsonl")
        self.assertEqual(s["Q"].shape, (5, 8)); self.assertEqual(s["windows"], [(1.0, 2.0)])
        self.assertAlmostEqual(s["t"][0], 0.998)


class TestSegmentByTime(unittest.TestCase):
    def test_real_side_log_with_frame_times(self):
        """실기 사이드 로그: tick 번호 ≠ 녹화 프레임 번호. 상태·onoff·status 를 시각으로 찾는지."""
        tmp = Path(tempfile.mkdtemp()) / "side.jsonl"
        log = side_log.SideLog(tmp, t=0.0, round=1, engine="e")
        t0 = 500.0
        for i in range(900):                                   # 노드 tick 30 s (녹화보다 먼저 시작)
            t = t0 + i / 30
            st = "HUMAN" if 10.0 <= t - t0 < 16.0 else ("STOP" if t - t0 < 2.0 else "AUTO")
            log.write(t, "tick", frame=i, loop_state=st, q=[0] * 9)
        log.write(t0 + 10.0, "onoff", d=True); log.write(t0 + 10.0, "status", d=2)
        log.write(t0 + 13.0, "status", d=3)
        log.write(t0 + 16.0, "onoff", d=False); log.write(t0 + 16.0, "status", d=1)
        log.close()
        L = side_log.read(tmp)
        n = 600                                                 # 녹화: t0+5 s 부터 20 s
        ft = [t0 + 5.0 + k / 30 for k in range(n)]
        segs = segment_episode(L, n, SegParams(), frame_times=ft)
        self.assertEqual(len(segs), 1)
        s, e, info = segs[0]
        self.assertAlmostEqual(ft[s] - t0, 13.3, delta=1 / 30 + 1e-6)     # status3 + 0.3 s
        self.assertAlmostEqual(ft[e] - t0, 16.0 - 0.2, delta=1 / 30 + 1e-6)


if __name__ == "__main__":
    unittest.main()
