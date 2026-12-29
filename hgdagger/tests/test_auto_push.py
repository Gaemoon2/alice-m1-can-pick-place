"""자동 상자 밀기(12/11): SAM 실행 중 캔 다 넣고 베이스에서 2 s 정지 → 정책 정지 → 베이스 자세 → 모션. 가짜 로봇, GPU·ROS 없음."""
import unittest

import numpy as np

from hgdagger.arbiter import Mode
from hgdagger.prestart import Phase
from hgdagger.sam_input import SamInput, SamWorker
from hgdagger.tests.test_prestart import FakeMasker, Robot, keep_rec
from hgdagger.tests.test_push import motion


class DoneMasker(FakeMasker):
    """base(k4, 마스크) → k20 잡기 → k30 놓기 → 그 뒤 wait_base(마스크 없음, d 작음) 계속."""
    def step(self, frame, state):
        out, info = super().step(frame, state)
        if self.k < 20 or self.resets < 3:                   # 점검(②) 동안은 계속 추적 (초기화: 처음·②·③)
            return (out, info) if self.k <= 3 else (np.zeros_like(frame), dict(info, phase="tracking", masked=True))
        if self.k < 30:
            return frame, dict(info, phase="carrying", event="grasp (gripper closed)" if self.k == 20 else None, masked=False)
        return frame, dict(info, phase="wait_base", event="released" if self.k == 30 else None, masked=False, d=0.2)


def robot(auto=1, still=True):
    pol = (lambda rgb, q: np.tile(np.asarray(q, float), (50, 1))) if still else None
    r = Robot(policy=pol)
    r.core.seq.cfg.auto_push = auto
    r.core.seq.motions = {1: dict(name="ep0", traj=motion(), fps=30.0)}
    fm = DoneMasker(); fm.reset()
    r.core.sam = SamInput("x", masker=fm)
    r.core.sam_async = True; r.core.sam_sync_worker = True
    r.core.sam_worker = SamWorker(r.core.sam, lambda d: __import__("hgdagger.ros_adapter", fromlist=["x"]).decode_jpeg(d, (36, 64)), sync=True)
    r.key("s"); r.run(6); r.key("s"); r.run(3.2); r.key("s"); keep_rec(r); r.run(0.5)
    assert r.core.arb.mode is Mode.AUTO, r.core.seq.msgs
    return r


class TestAutoPush(unittest.TestCase):
    def test_done_still_then_home_then_push(self):
        r = robot()
        r.run(2.0)                                            # 놓기(k30 ≈ 1 s) 뒤 아직 2 s 안 됨
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        r.run(2.0)
        self.assertTrue(r.rows("auto_push"), r.core.seq.msgs[-5:])
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        r.run(6)
        self.assertTrue(any("자동: 모션 1 시작" in m for m in r.core.seq.msgs), r.core.seq.msgs[-6:])
        self.assertIn(r.core.seq.phase, (Phase.PUSH, Phase.IDLE))
        r.run(5)
        self.assertTrue(any("모션 1 끝" in m for m in r.core.seq.msgs), r.core.seq.msgs[-4:])

    def test_off_by_default(self):
        r = robot(auto=0)
        r.run(6)
        self.assertFalse(r.rows("auto_push"))
        self.assertEqual(r.core.arb.mode, Mode.AUTO)

    def test_moving_arm_no_trigger(self):
        r = robot(still=False)                                # 정책이 매 주기 1° 씩 움직임
        r.run(5)
        self.assertFalse(r.rows("auto_push"))

    def test_x_cancels(self):
        r = robot()
        r.run(4.0)
        self.assertTrue(r.rows("auto_push"))
        r.run(0.5); r.key("x"); r.run(8)
        self.assertFalse(any("자동: 모션 1 시작" in m for m in r.core.seq.msgs))
        self.assertTrue(any("자동 상자 밀기 취소" in m for m in r.core.seq.msgs))


if __name__ == "__main__":
    unittest.main()


def start_robot(**kw):
    r = Robot(**kw)
    r.core.seq.cfg.auto_start = True
    r.core.seq._chain = True
    return r


class TestAutoStart(unittest.TestCase):
    def test_full_chain_to_auto(self):
        r = start_robot()
        keep_rec(r); r.run(1.2)
        self.assertIs(r.core.seq.phase, Phase.IDLE)                      # 1.5 s 대기 중
        r.run(0.6)
        self.assertIs(r.core.seq.phase, Phase.HOMING)
        r.run(12); keep_rec(r); r.run(2)
        self.assertEqual(r.core.arb.mode, Mode.AUTO, r.core.seq.msgs[-6:])
        self.assertTrue(any("자동 시작 완료" in m for m in r.core.seq.msgs))
        self.assertFalse(r.core.seq._chain)

    def test_x_cancels_before_move(self):
        r = start_robot()
        r.run(0.7); r.key("x"); r.run(5)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertFalse(r.core.seq._chain)

    def test_check_fail_stops_at_homed(self):
        bad = lambda rgb, q: np.tile(np.asarray(q, float) + np.radians(30.0) * (np.arange(9) == 0), (50, 1))   # a0 30° 벗어남
        r = start_robot(policy=bad)
        keep_rec(r); r.run(16)
        self.assertIs(r.core.seq.phase, Phase.HOMED, r.core.seq.msgs[-4:])
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertTrue(any("자동 시작 멈춤 — HOMED" in m for m in r.core.seq.msgs), r.core.seq.msgs[-4:])
        n = len([m for m in r.core.seq.msgs if "정책 점검" in m]); r.run(5)
        self.assertEqual(n, len([m for m in r.core.seq.msgs if "정책 점검" in m]))   # 다시 점검 안 함

    def test_no_image_waits(self):
        r = start_robot()
        r.img_ok = False
        r.run(8)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertTrue(r.core.seq._chain)


class TestSDuringRunGoesToPush(unittest.TestCase):
    def test_s_in_run_goes_home_then_push(self):
        r = robot(still=False)                                # 아직 캔 집는 중(움직임) — 자동 판정은 안 걸림
        r.run(1.0); r.key("s"); r.run(0.2)
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertTrue(any(x.get("by") == "s" for x in r.rows("auto_push")))
        r.run(8)
        self.assertTrue(any("자동: 모션 1 시작" in m for m in r.core.seq.msgs), r.core.seq.msgs[-6:])
        r.run(5)
        self.assertTrue(any("모션 1 끝" in m for m in r.core.seq.msgs))

    def test_without_auto_push_old_behavior(self):
        r = robot(auto=0, still=False)
        r.run(1.0); r.key("s"); r.run(8)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertFalse(r.rows("auto_push"))
        self.assertTrue(any("다음 s = 베이스 자세로" in m for m in r.core.seq.msgs))
