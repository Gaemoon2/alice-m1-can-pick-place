import math
import unittest

import numpy as np

from hgdagger import joint_map as jm
from hgdagger.fake_teleop import FakeTeleop, ScriptedOperator, load_target_limits


class TestTargetLimits(unittest.TestCase):
    def test_limits_file(self):
        lo, hi = load_target_limits()
        i = jm.POLICY_JOINTS.index("r_sh_r")
        self.assertAlmostEqual(math.degrees(hi[i]), -17.9, delta=0.1)   # 실기 IK 상한
        self.assertTrue(np.all(lo < hi))
        lo2, hi2 = load_target_limits(grip=jm.GRIP_1204)
        self.assertEqual((lo2[jm.GRIP_IDX], hi2[jm.GRIP_IDX]), (0.0, 0.7))

    def test_target_clipped(self):
        lo, hi = load_target_limits()
        tp = FakeTeleop(grip=jm.GRIP_1127, lo=lo, hi=hi)
        tp.set_target(np.full(9, 2.0))
        np.testing.assert_allclose(tp.target[:7], hi[:7])
        self.assertEqual(tp.target[jm.GRIP_IDX], -0.08)
        tp.nudge(1, 1.0)
        self.assertAlmostEqual(tp.target[1], hi[1])

    def test_scripted_offset_clipped(self):
        lo, hi = load_target_limits()
        tp = FakeTeleop(grip=jm.GRIP_1127, lo=lo, hi=hi)
        q = np.r_[0.1, math.radians(-20), 0.1, -1.2, 0, -0.3, 0, -0.6, 0]
        op = ScriptedOperator(tp, [(0, "offset", np.full(9, math.radians(8))), (0.1, "on", None)],
                              sweep=np.full(9, math.radians(4)))
        for k in range(200):
            op.tick(k / 30, q)
            self.assertLessEqual(tp.ik_target()[1], hi[1] + 1e-9)
            c = tp.command9(k / 30)
            if c is not None:
                self.assertLessEqual(c[1], max(q[1], hi[1]) + 1e-9)   # 램프는 측정값→목표 사이


if __name__ == "__main__":
    unittest.main()
