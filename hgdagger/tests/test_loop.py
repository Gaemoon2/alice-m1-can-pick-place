"""Isaac 없이 루프 전체: 가짜 텔레옵 + 운동학 로봇(1차 지연) + 더미 정책."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hgdagger import joint_map as jm
from hgdagger import side_log
from hgdagger.arbiter import Mode
from hgdagger.fake_teleop import FakeTeleop, ScriptedOperator
from hgdagger.loop import HGDaggerLoop

DT = 1 / 30


def run(script, seconds=12.0, jump=False, img_gap=None):
    goal = np.array([0.3, -0.2, 0.2, -1.2, 0.0, -0.3, 0.0, 0.5, 0.05])
    policy = lambda rgb, q: np.tile(goal, (50, 1))       # 정책: 늘 goal
    tmp = Path(tempfile.mkdtemp()) / "side.jsonl"
    log = side_log.SideLog(tmp, round=0, ckpt="dummy", clock="sim")
    tp = FakeTeleop(jump=jump)
    op = ScriptedOperator(tp, script, sweep=np.r_[np.full(7, 0.05), 0.1, 0.02])
    loop = HGDaggerLoop(policy, 50, log, teleop=tp)
    q = np.array([0.1, -0.3, 0.1, -1.4, 0.0, -0.2, 0.0, 0.6, 0.0]); t = 0.0
    loop.arb.request_start(0.2)
    for k in range(int(seconds / DT)):
        op.tick(t, q)
        img_t = t if not (img_gap and img_gap[0] <= t < img_gap[1]) else None
        cmd = loop.step(t, "rgb", q, img_t if img_t is not None else loop.last_img_t)
        if cmd is not None:
            q = q + 0.3 * (cmd - q)                    # 로봇: 명령 쪽으로 1차 지연
        t = round(t + DT, 9)
    log.close()
    return loop, side_log.read(tmp)


class TestLoop(unittest.TestCase):
    def test_full_cycle(self):
        loop, L = run([(0, "offset", np.r_[np.full(7, 0.15), 0, 0]), (3.0, "on", None), (8.0, "off", None)])
        ticks = [l for l in L if l["k"] == "tick"]
        st = [l["loop_state"] for l in ticks]
        self.assertEqual(loop.conflicts, 0)
        self.assertEqual(st[int(1.0 / DT)], "AUTO")
        self.assertEqual(st[int(5.0 / DT)], "HUMAN")
        self.assertEqual(st[-1], "AUTO")
        # HUMAN 동안 출처는 텔레옵만, AUTO 동안은 act만
        for l in ticks:
            if l["loop_state"] == "HUMAN":
                self.assertIn(l["src"], ("teleop", None))
                self.assertIsNone(l["sent"])
            if l["loop_state"] == "AUTO":
                self.assertEqual(l["src"], "act")
        # 텔레옵 켠 직후 명령은 측정값에서 시작 (램프)
        first = next(l for l in ticks if l["src"] == "teleop")
        np.testing.assert_allclose(first["applied"], first["q"], atol=1e-6)
        # 모든 필드가 남음
        for k in ("onoff", "status", "c11", "c9", "event", "meta"):
            self.assertTrue(any(l["k"] == k for l in L), k)
        ev = [l["kind"] for l in L if l["k"] == "event"]
        self.assertEqual(ev[:3], ["STOP->AUTO", "onoff", "AUTO->HUMAN"])
        # 정책 밖 관절은 NaN(None) 으로 나감
        c = next(l for l in L if l["k"] == "c11" and l["src"] == "act")
        self.assertEqual(sum(v is not None for v in c["v"]), 8)

    def test_jump_option(self):
        loop, L = run([(0, "offset", np.r_[np.full(7, 0.15), 0, 0]), (3.0, "on", None)], seconds=4, jump=True)
        first = next(l for l in L if l["k"] == "tick" and l["src"] == "teleop")
        self.assertGreater(np.max(np.abs(np.subtract(first["applied"], first["q"]))), 0.14)

    def test_autooff_stops(self):
        loop, L = run([(3.0, "on", None), (6.0, "autooff", None)], seconds=8)
        self.assertIs(loop.arb.mode, Mode.STOP)
        tail = [l for l in L if l["k"] == "tick"][-30:]
        self.assertTrue(all(l["applied"] is None for l in tail))

    def test_status_sequence(self):
        _, L = run([(3.0, "on", None), (8.0, "off", None)], seconds=9)
        s = [(l["t"], l["d"]) for l in L if l["k"] == "status"]
        on = [t for t, d in s if d == 2]; three = [t for t, d in s if d == 3]
        self.assertAlmostEqual(on[0], 3.0, delta=0.05)
        self.assertAlmostEqual(three[0], 6.0, delta=0.12)

    def test_image_gap(self):
        loop, L = run([], seconds=4, img_gap=(1.0, 1.6))
        self.assertIs(loop.arb.mode, Mode.AUTO)       # 0.6 s 끊김: 계획 따라 계속
        loop, L = run([], seconds=4, img_gap=(1.0, 2.5))
        self.assertIs(loop.arb.mode, Mode.STOP)       # 1 s 넘음


if __name__ == "__main__":
    unittest.main()
