"""상자 밀기 모션 재생(12/11): 실행 중 s=정지 → s=베이스 → 숫자 키=모션. 가짜 로봇, GPU·ROS 없음."""
import math
import unittest
from pathlib import Path

import numpy as np

from hgdagger import joint_map as jm
from hgdagger.arbiter import Mode
from hgdagger.prestart import Phase, _S19
from hgdagger.sam_input import STATE19
from hgdagger.tests.test_prestart import DT, Robot, keep_rec

NPZ = Path(__file__).resolve().parents[1] / "motions/push_ssamm_waist_v21.npz"


def motion(n=60, jump=False):
    s = np.zeros((n, 19))
    for k, v in dict(r_sh_p=19.1, r_sh_r=-17.9, r_sh_y=7.8, r_el_p=-80, r_wr_y=-15.2, r_wr_p=-25.8, r_wr_r=-7.5,
                     waist_y=-2.8, waist_upper_pitch=-55, waist_lower_pitch=-55).items():   # 왼팔은 가짜 로봇처럼 0 에서
        s[:, _S19.index(k)] = math.radians(v)
    s[:, _S19.index("l_gripper")] = s[:, _S19.index("r_gripper")] = 0.7
    s[:, _S19.index("r_sh_y")] += np.radians(np.linspace(0, 20, n))      # 오른팔 천천히
    s[:, _S19.index("l_sh_y")] = np.radians(np.linspace(0, -15, n))      # 왼팔도 움직임
    if jump:
        s[n // 2:, _S19.index("waist_y")] += math.radians(30)            # 한 프레임에 30° 점프
    return s


class TestPush(unittest.TestCase):
    def homed(self, live=True, traj=None):
        r = Robot(live=live)
        r.core.seq.motions = {1: dict(name="ep0", traj=traj if traj is not None else motion(), fps=30.0)}
        r.key("s"); r.run(6)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        return r

    @unittest.skipUnless(NPZ.exists(), "실기 녹화 모션 파일은 저장소에 포함하지 않음")
    def test_npz_order_matches_dataset(self):
        z = np.load(NPZ)
        self.assertEqual(tuple(str(n) for n in z["names"]), STATE19)
        self.assertEqual([len(z[f"ep{i}"]) for i in range(4)], [1564, 823, 1029, 736])
        self.assertEqual(float(z["fps"]), 30.0)

    def test_s_during_run_stops_then_home_then_push(self):
        r = self.homed()
        r.key("s"); r.run(3.5); r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        r.run(0.6); r.key("s"); r.run(0.5)                       # 정책 실행 중 s = 정지 (실행 시작 1 s 뒤)
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        r.run(1); r.key("s"); r.run(6)                           # s = 베이스 자세로
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        n0 = len(r.sent)
        r.core.request_push(1, r.t); r.run(0.1)
        self.assertIs(r.core.seq.phase, Phase.PUSH)
        r.run(2.5 + 60 * DT + 0.5)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertTrue(any("모션 1 끝" in m for m in r.core.seq.msgs))
        cmds = [m for m in r.sent[n0:] if m.command == 11]
        last = cmds[-1].value
        self.assertFalse(math.isnan(last[jm.CMD11_ORDER.index("l_sh_y")]))    # 왼팔도 명령
        self.assertTrue(math.isnan(last[jm.CMD11_ORDER.index("head_p")]))      # 머리는 그대로
        self.assertAlmostEqual(last[jm.CMD11_ORDER.index("l_sh_y")], -15.0, delta=1.0)
        np.testing.assert_allclose([m.value for m in r.sent[n0:] if m.command == 9][-1], [0.7, 0.7], atol=1e-5)
        self.assertTrue(any(x["src"] == "push" for x in r.rows("c11")))
        n1 = len(r.sent); r.run(1)
        self.assertEqual(len(r.sent), n1)                         # 끝나면 발행 없음

    def test_digit_only_in_homed(self):
        r = Robot(); r.core.seq.motions = {1: dict(name="ep0", traj=motion(), fps=30.0)}
        r.run(0.1); r.core.request_push(1, r.t); r.run(0.2)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertTrue(any("HOMED" in m for m in r.core.seq.msgs))
        r2 = self.homed(); r2.run(1.1); r2.core.request_push(3, r2.t); r2.run(0.2)
        self.assertIs(r2.core.seq.phase, Phase.HOMED)              # 없는 모션 번호
        self.assertTrue(any("모션 없음" in m for m in r2.core.seq.msgs))

    def test_x_aborts_push(self):
        r = self.homed(); r.run(1.1); r.core.request_push(1, r.t); r.run(1.0)
        r.key("x"); r.run(0.1); n = len(r.sent); r.run(1)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertEqual(len(r.sent), n)

    def test_rate_limited_and_dry(self):
        r = self.homed(traj=motion(jump=True)); r.run(1.1); n0 = len(r.sent)
        r.core.request_push(1, r.t); r.run(5)
        wy = [m.value[jm.CMD11_ORDER.index("waist_y")] for m in r.sent[n0:] if m.command == 11]
        self.assertLessEqual(np.abs(np.diff(wy)).max(), 4.0 + 1e-4)
        d = self.homed(live=False); d.run(1.1); d.core.request_push(1, d.t); d.run(5)
        self.assertEqual(d.sent, [])
        self.assertIs(d.core.seq.phase, Phase.IDLE)                # dry 도 끝까지 진행


if __name__ == "__main__":
    unittest.main()


class TestPushLag(unittest.TestCase):
    """12/11 실기: 로봇이 ~0.4 s 늦게 따라가서 빠른 구간(87°/s)에서 정상 동작이 중단됨 → 최근 0.8 s 명령과 비교."""
    def fast(self):
        s = motion(n=120)
        s[:, _S19.index("r_sh_y")] = math.radians(7.8) + np.radians(np.clip(np.arange(120) - 30, 0, 20) * 3.0)  # 90°/s 로 60° (실기 ep0 87°/s)
        return s

    def test_slow_follower_fast_motion_not_aborted(self):
        r = TestPush.homed(self, traj=self.fast())
        r.follow = 0.1                                          # 시정수 ~0.3 s: 빠른 구간에서 지금 명령과는 20° 넘게 벌어짐
        r.run(1.1); r.core.request_push(1, r.t); r.run(2.5 + 120 * DT + 1.0)
        self.assertTrue(any("모션 1 끝" in m for m in r.core.seq.msgs), r.core.seq.msgs[-3:])

    def test_stuck_arm_still_aborts(self):
        r = TestPush.homed(self, traj=self.fast())
        r.run(1.1); r.core.request_push(1, r.t); r.run(2.2)
        r.follow = 0.0                                          # 팔이 멈춤 (걸림)
        r.run(120 * DT + 1.0)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertTrue(any("모션 중단" in m for m in r.core.seq.msgs), r.core.seq.msgs[-3:])
