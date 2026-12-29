"""python3 -m unittest discover -s hgdagger/tests -t ."""
import json
import math
import unittest
from pathlib import Path

import numpy as np

from hgdagger import joint_map as jm

SAMPLE = json.loads((Path(__file__).parent / "real_cmd_sample_20261204.json").read_text())


def nan_list(v):
    return [float("nan") if x is None else x for x in v]


class TestOrders(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(len(jm.CMD11_ORDER), 19)
        self.assertEqual(len(jm.IK_ORDER), 19)
        self.assertEqual(set(jm.CMD11_ORDER), set(jm.IK_ORDER))
        self.assertEqual(len(jm.POLICY_JOINTS), 9)

    def test_cmd11_matches_real_log(self):
        """실기: 램프가 끝난 뒤 Command(11) == IK 목표(deg). 정책 9차원으로 두 경로가 같아야 한다."""
        for s in SAMPLE:
            c11 = nan_list(s["c11"])
            p_from_cmd = jm.cmd11_to_policy(c11)
            p_from_ik = jm.ik_to_policy(s["fja"])
            np.testing.assert_allclose(p_from_cmd[:7], p_from_ik[:7], atol=math.radians(0.5))
            np.testing.assert_allclose(p_from_cmd[8], p_from_ik[8], atol=math.radians(0.5))

    def test_real_toggle_nan_pattern(self):
        """12/4 16:31 이후 토글(오른팔 + 허리 회전)에서 실기 명령은 정책 8개 관절만 숫자."""
        c11 = nan_list(SAMPLE[1]["c11"])
        self.assertEqual(set(jm.controlled_joints(c11)), set(jm.POLICY_BODY))


class TestRoundTrip(unittest.TestCase):
    a9 = np.array([0.1, -0.3, 0.2, -1.2, 0.05, -0.4, -0.1, 0.35, 0.02], np.float32)

    def test_policy_cmd11_roundtrip(self):
        v = jm.policy_to_cmd11(self.a9)
        self.assertEqual(set(jm.controlled_joints(v)), set(jm.POLICY_BODY))
        back = jm.cmd11_to_policy(v, r_gripper=float(self.a9[7]))
        np.testing.assert_allclose(back, self.a9, atol=1e-6)

    def test_cmd11_units_and_slots(self):
        v = jm.policy_to_cmd11(self.a9)
        self.assertAlmostEqual(v[1], math.degrees(0.1), places=4)    # r_sh_p 는 index 1
        self.assertAlmostEqual(v[7], math.degrees(-1.2), places=4)   # r_el_p 는 index 7
        self.assertAlmostEqual(v[13], math.degrees(-0.1), places=4)  # r_wr_r 는 index 13
        self.assertAlmostEqual(v[16], math.degrees(0.02), places=4)  # waist_y 는 index 16
        self.assertTrue(all(math.isnan(v[i]) for i in (0, 2, 14, 15, 17, 18)))

    def test_hold_fill(self):
        hold = {f"l_{j}": 0.0 for j in jm.ARM}
        v = jm.policy_to_cmd11(self.a9, hold_deg=hold, nan_others=False)
        self.assertFalse(any(math.isnan(x) for x in v))
        self.assertEqual(v[14], 38.0)   # head_p
        self.assertEqual(v[17], -55.0)  # waist_upper_pitch
        with self.assertRaises(KeyError):
            jm.policy_to_cmd11(self.a9, nan_others=False)  # 왼팔 hold 없음

    def test_ik_roundtrip(self):
        hold = {n: 0.5 for n in jm.IK_ORDER}
        v = jm.policy_to_ik(self.a9, hold)
        self.assertEqual(v[0], 0.5)                       # head_p
        self.assertAlmostEqual(v[2], 0.02, places=6)      # waist_y
        self.assertAlmostEqual(v[12], 0.1, places=6)      # r_sh_p
        np.testing.assert_allclose(jm.ik_to_policy(v, float(self.a9[7])), self.a9, atol=1e-6)


class TestGripper(unittest.TestCase):
    def test_1204_identity_and_clip(self):
        self.assertAlmostEqual(jm.GRIP_1204.to_cmd(0.35), 0.35)
        self.assertEqual(jm.GRIP_1204.to_cmd(0.9), 0.7)
        self.assertEqual(jm.GRIP_1204.to_cmd(-0.1), 0.0)

    def test_cmd9_layout(self):
        a9 = np.zeros(9); a9[7] = 0.4
        self.assertEqual(jm.policy_to_cmd9(a9), [0.7, 0.4])

    def test_real_cmd9_in_range(self):
        for s in SAMPLE:
            self.assertTrue(0.0 <= s["c9"][1] <= 0.7)

    def test_1127_range(self):
        self.assertEqual(jm.GRIP_1127.to_cmd(0.3), -0.08)
        self.assertAlmostEqual(jm.GRIP_1127.to_cmd(-0.5), -0.5)


if __name__ == "__main__":
    unittest.main()
