"""SAM 비동기(12/11): 앙상블 skip, 새 영상일 때만 추론, 마스커 스레드, 어댑터 연결 — GPU·ROS 없이."""
import time
import unittest

import numpy as np

from hgdagger import joint_map as jm
from hgdagger.arbiter import ArbiterConfig, Mode, TemporalEnsembler
from hgdagger.sam_input import SamInput, SamWorker
from hgdagger.tests.test_prestart import DT, FakeMasker, Robot, jpeg, keep_rec


def ramp(n=50, off=0.0):
    return np.tile(np.arange(n, dtype=float)[:, None] + off, (1, 9))


class TestEnsemblerSkip(unittest.TestCase):
    def test_skip_drops_front(self):
        e = TemporalEnsembler(50)
        self.assertTrue(e.add(ramp(), skip=3))
        self.assertEqual(e.current()[0], 3.0)        # 3스텝 전 시점의 chunk → 지금은 index 3
        e.advance(); self.assertEqual(e.current()[0], 4.0)

    def test_skip_too_large_ignored_and_zero_is_old_behavior(self):
        e = TemporalEnsembler(50)
        self.assertFalse(e.add(ramp(), skip=50)); self.assertIsNone(e.current())
        e.add(ramp()); self.assertEqual(e.current()[0], 0.0)

    def test_mixed_skips_expire_without_index_error(self):
        e = TemporalEnsembler(50)
        e.add(ramp(off=100)); e.advance()             # t0=0
        e.add(ramp(off=200), skip=10)                 # t0=-9 → 먼저 만료
        for _ in range(60):
            v = e.current()
            if v is not None:
                self.assertTrue(np.isfinite(v).all())
            e.advance()


class SlowMasker(FakeMasker):
    def __init__(self, delay):
        super().__init__(); self.delay = delay

    def step(self, frame, state):
        time.sleep(self.delay)
        return super().step(frame, state)


class TestWorkerThread(unittest.TestCase):
    def test_keeps_latest_and_drops_backlog(self):
        import cv2
        fm = SlowMasker(0.05); fm.reset()
        w = SamWorker(SamInput("x", masker=fm), lambda d: cv2.imdecode(np.frombuffer(d, np.uint8), 1)[..., ::-1])
        try:
            for i in range(30):                        # 30 Hz 로 1 s, 마스커는 20 Hz 밖에 못 함
                w.submit(jpeg(), 100.0 + i * DT, np.zeros(19), np.full(9, i)); time.sleep(DT)
            time.sleep(0.2)
            r = w.take()
            self.assertIsNotNone(r)
            self.assertEqual(r[2][0], 29)              # 마지막 결과 = 마지막 프레임
            self.assertGreater(w.n_drop, 0)
            self.assertLess(w.n_done, 30)
            n = w.n_done
            w.request_reset(); time.sleep(0.1)
            self.assertIsNone(w.take())
            self.assertGreaterEqual(fm.resets, 2)       # 시작 reset + 요청 reset
            self.assertEqual(w.n_done, n)
        finally:
            w.stop()


class TestAdapterAsync(unittest.TestCase):
    def _robot(self, cap_lag=0.0):
        r = Robot()
        fm = FakeMasker(); fm.reset()
        r.core.sam = SamInput("x", masker=fm)
        r.core.sam_async = True; r.core.sam_sync_worker = True
        r.core.sam_worker = SamWorker(r.core.sam, lambda d: __import__("hgdagger.ros_adapter", fromlist=["x"]).decode_jpeg(d, (36, 64)), sync=True)
        seen = []
        pol = r.policy
        r.policy = lambda rgb, q: (seen.append((rgb.copy(), np.array(q))), pol(rgb, q))[1]
        orig = r.core.on_image
        r.core.on_image = lambda data, t, stamp=None: orig(data, t, t - cap_lag)
        return r, fm, seen

    def test_run_uses_mask_and_latency_comp(self):
        r, fm, seen = self._robot(cap_lag=0.1)
        r.key("s"); r.run(6); r.key("s"); r.run(3.2)
        n0 = len(seen)
        r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertTrue(r.core.loop.latency_comp)
        self.assertGreater(len(fm.frames), 20)
        self.assertEqual(int(seen[-1][0].max()), 0)                        # 마스크 영상으로 추론
        ticks = [x for x in r.rows("tick") if x.get("skip") is not None]
        self.assertTrue(ticks)
        self.assertIn(ticks[-1]["skip"], (3, 4))                            # 0.1 s 전 촬영 → 3스텝 버림
        sams = r.rows("sam")
        self.assertTrue(all(abs(s["age"] - 0.1) < 0.02 for s in sams))

    def test_no_empty_buffer_stop_at_entry(self):
        r, fm, seen = self._robot()
        r.key("s"); r.run(6); r.key("s"); r.run(3.2); r.key("s"); keep_rec(r); r.run(2)
        stops = [e for e in r.rows("event") if "no plan" in str(e)]
        self.assertEqual(stops, [])
        self.assertEqual(r.core.arb.mode, Mode.AUTO)


class CycleMasker(FakeMasker):
    """실행 중 다음 캔: k 20 잡기(원본), k 35 다시 base(마스크)."""
    def step(self, frame, state):
        out, info = super().step(frame, state)
        if 20 <= self.k < 35:
            return frame, dict(info, phase="carrying", event="grasp (gripper closed)" if self.k == 20 else None, masked=False)
        if self.k == 35:
            return np.zeros_like(frame), dict(info, phase="tracking", event="base: 2 cans", masked=True)
        return out, info


class TestEnsResetOnMask(unittest.TestCase):
    def run_mode(self, mode):
        r = Robot(); fm = CycleMasker(); fm.reset()
        r.core.sam = SamInput("x", masker=fm)
        r.core.sam_async = True; r.core.sam_sync_worker = True; r.core.sam_ens_reset = mode
        r.core.sam_worker = SamWorker(r.core.sam, lambda d: __import__("hgdagger.ros_adapter", fromlist=["x"]).decode_jpeg(d, (36, 64)), sync=True)
        r.key("s"); r.run(6); r.key("s"); r.run(3.2); r.key("s"); keep_rec(r); r.run(3)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        return r, [x["why"] for x in r.rows("ens_reset")]

    def test_off(self):
        r, why = self.run_mode("off")
        self.assertEqual(why, [])

    def test_base(self):
        r, why = self.run_mode("base")
        self.assertEqual(len(why), 1); self.assertTrue(why[0].startswith("base"))   # ③ 시작 base(k=4)는 AUTO 전이라 해당 없음
        self.assertEqual([e for e in r.rows("event") if "no plan" in str(e)], [])  # 비운 뒤에도 바로 새 chunk

    def test_all(self):
        r, why = self.run_mode("all")
        self.assertEqual([w.split()[0] for w in why], ["grasp", "base:"])


if __name__ == "__main__":
    unittest.main()


class TestTimeBasedFrames(unittest.TestCase):
    def test_masker_frame_counter_follows_capture_time(self):
        class M:
            def __init__(self): self.t = 0; self.seen = []
            def reset(self): self.t = 0
            def step(self, f, s):
                self.seen.append(self.t); self.t += 1; return f, {}
        m = M(); si = SamInput("x", masker=m); si.reset()
        rgb = np.zeros((4, 4, 3), np.uint8)
        for k in range(10):                      # 10 Hz 로만 넣음 (3프레임마다)
            si.step(rgb, np.zeros(19), 50.0 + k * 0.1)
        self.assertEqual(m.seen, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27])   # 30 fps 프레임 번호
        si.reset(); m.seen.clear()
        for k in range(3):
            si.step(rgb, np.zeros(19), 80.0 + k / 30)
        self.assertEqual(m.seen, [0, 1, 2])


class NeverMasker(FakeMasker):
    """집게를 못 찾는 마스커: 첫 프레임에 'base: right jaws not found', 이후 계속 wait_base 원본."""

    def step(self, frame, state):
        self.frames.append(frame.copy()); self.states.append(np.asarray(state).copy()); self.k += 1
        return frame, dict(t=self.k, phase="wait_base", event="base: right jaws not found" if self.k == 1 else None,
                           masked=False, ms=1.0, d=0.0, grip=float(state[15]))


class DminMasker(FakeMasker):
    def reset(self):
        super().reset(); self.dmin = np.inf


class TestCheckAndRunMask(unittest.TestCase):
    def _robot(self, masker):
        r = Robot(); masker.reset()
        r.core.sam = SamInput("x", masker=masker)
        return r

    def test_force_base_sets_dmin(self):
        m = DminMasker(); si = SamInput("x", masker=m)
        si.reset(); self.assertEqual(m.dmin, np.inf)
        si.reset(force_base=True); self.assertEqual(m.dmin, -1.0)

    def test_check_uses_mask_then_ready(self):
        fm = FakeMasker(); r = self._robot(fm)
        r.key("s"); r.run(6); r.key("s"); r.run(3.5)
        self.assertIs(r.core.seq.phase.value, "READY", r.core.seq.msgs)
        self.assertTrue(any("SAM: base: fake" in m for m in r.core.seq.msgs))
        row = r.rows("prestart_check")[-1]
        self.assertTrue(row["ok"]); self.assertGreater(row["sam_probe"]["n_masked"], 10)

    def test_check_fails_when_no_mask(self):
        r = self._robot(NeverMasker())
        r.key("s"); r.run(6); r.key("s"); r.run(5.5)          # check_s 2 + 3 s
        self.assertIs(r.core.seq.phase.value, "HOMED")
        self.assertTrue(any("SAM 마스크 안 나옴: base: right jaws not found" in m for m in r.core.seq.msgs))

    def test_run_waits_for_first_mask_then_auto(self):
        fm = FakeMasker(); r = self._robot(fm)
        r.key("s"); r.run(6); r.key("s"); r.run(3.5)
        r.key("s"); keep_rec(r); r.run(2 * DT)                 # 첫 3프레임은 원본(wait_base)
        self.assertIs(r.core.seq.phase.value, "RUN")
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        r.run(0.3)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertTrue(any("SAM 첫 마스크" in m for m in r.core.seq.msgs))

    def test_x_cancels_wait_and_timeout_returns_ready(self):
        fm = FakeMasker(); r = self._robot(fm)
        r.key("s"); r.run(6); r.key("s"); r.run(3.5); r.key("s"); r.run(DT); r.key("x"); r.run(0.5)
        self.assertIs(r.core.seq.phase.value, "IDLE"); self.assertEqual(r.core.arb.mode, Mode.STOP)
        r2 = self._robot(FakeMasker())
        r2.key("s"); r2.run(6); r2.key("s"); r2.run(3.5)
        r2.core.sam.m = NeverMasker(); r2.core.sam.m.reset()   # ③ 에서 마스크 안 나옴
        r2.key("s"); keep_rec(r2); r2.run(3.5)
        self.assertIs(r2.core.seq.phase.value, "READY")
        self.assertEqual(r2.core.arb.mode, Mode.STOP)

    def test_r_resume_no_force_no_wait(self):
        m = DminMasker(); r = self._robot(m)
        r.key("s"); r.run(6); r.key("s"); r.run(3.5); r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        r.key("x"); r.run(1.2)
        r.key("r"); keep_rec(r); r.run(2 * DT)
        self.assertEqual(m.dmin, np.inf)                        # r 은 강제 베이스 아님
        r.run(0.2)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)            # 마스크 기다리지 않음

    def test_rgb_model_unchanged(self):
        r = Robot(); r.key("s"); r.run(6); r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase.value, "READY")
        self.assertFalse(any("SAM" in m for m in r.core.seq.msgs))
        r.key("s"); keep_rec(r); r.run(0.2)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)


class TestViewCallback(unittest.TestCase):
    def test_on_result_called_per_mask_and_errors_ignored(self):
        fm = FakeMasker(); fm.reset()
        got = []
        dec = lambda d: __import__("hgdagger.ros_adapter", fromlist=["x"]).decode_jpeg(d, (36, 64))
        w = SamWorker(SamInput("x", masker=fm), dec, sync=True, on_result=lambda rgb, t, info: got.append((rgb.shape, t, info["phase"])))
        for i in range(5):
            w.submit(jpeg(), 10.0 + i, np.zeros(19), np.zeros(9))
        self.assertEqual([g[1] for g in got], [10.0, 11.0, 12.0, 13.0, 14.0])
        self.assertEqual(got[-1][2], "tracking")
        bad = SamWorker(SamInput("x", masker=FakeMasker()), dec, sync=True, on_result=lambda *x: 1 / 0)
        bad.sam.m.reset(); bad.submit(jpeg(), 1.0, np.zeros(19), np.zeros(9))
        self.assertEqual(bad.n_pub_err, 1)
        self.assertIsNotNone(bad.take())                  # 발행 실패해도 정책 입력은 그대로


class TestSamMode(unittest.TestCase):
    def test_mode_cfg(self):
        from hgdagger.sam_input import mode_cfg
        old = {"imgsz", "half"}; new = old | {"dent_tint", "aside_x", "dent_cls"}
        self.assertEqual(mode_cfg(old, "normal", {"imgsz": 768}), {"imgsz": 768})
        self.assertEqual(mode_cfg(new, "normal", {}), {"dent_tint": "", "aside_x": 0.0})
        self.assertEqual(mode_cfg(new, "dent", {"graph_decoder": True}), {"dent_tint": "red", "graph_decoder": True})
        with self.assertRaises(SystemExit):
            mode_cfg(old, "dent", {})

    def test_dent_flag_logged_and_shown(self):
        class DentMasker(FakeMasker):
            def step(self, frame, state):
                out, info = super().step(frame, state); info["dent"] = info["masked"]; return out, info
        r = Robot(); m = DentMasker(); m.reset()
        r.core.sam = SamInput("x", masker=m, mode="dent")
        r.key("s"); r.run(6); r.key("s"); r.run(3.5)
        self.assertTrue(any(x.get("dent") for x in r.rows("sam")))
        self.assertEqual(r.core.sam.mode, "dent")
