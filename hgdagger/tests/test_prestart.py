"""실행 전 단계(prestart.py) — rclpy·GPU·로봇 없이. 가짜 로봇은 받은 명령 쪽으로 1차 지연으로 따라간다."""
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from hgdagger import joint_map as jm
from hgdagger import side_log
from hgdagger.arbiter import Mode
from hgdagger.prestart import BasePose, Phase, PrestartConfig
from hgdagger.ros_adapter import AdapterCore, PolicyMeta

DT = 1 / 30
HW = (36, 64)
NAMES = list(jm.TORSO) + [f"l_{j}" for j in jm.ARM] + [f"r_{j}" for j in jm.ARM] + ["l_gripper", "r_gripper"]
BASE = BasePose.load()
HOME_Q = np.radians([10, 0, 0, -80, 0, -10, 0, 0, 0]); HOME_Q[jm.GRIP_IDX] = 0.695   # 12/11 오전 실측 홈 자세
HOME_TORSO = {"head_p": math.radians(20), "head_y": 0.0, "waist_upper_pitch": math.radians(-50),
              "waist_lower_pitch": math.radians(-50)}


def jpeg():
    return cv2.imencode(".jpg", np.full((*HW, 3), 120, np.uint8))[1].tobytes()


class Robot:
    def __init__(self, live=True, teleop=True, policy=None, follow=0.3, torso_follow=0.3):
        self.tmp = Path(tempfile.mkdtemp()) / "side.jsonl"
        self.log = side_log.SideLog(self.tmp, round=0, clock="test")
        self.sent, self.n_infer = [], 0
        self.q, self.torso = HOME_Q.copy(), dict(HOME_TORSO)
        self.follow, self.torso_follow = follow, torso_follow
        self.policy = policy or (lambda rgb, q: np.tile(np.asarray(q, float) + np.where(np.arange(9) == jm.GRIP_IDX, 0.0, np.radians(1.0)), (50, 1)))

        def pol(rgb, q):
            self.n_infer += 1
            return self.policy(rgb, q)
        from hgdagger.arbiter import ArbiterConfig
        cfg = ArbiterConfig(require_human_off_signal=False, require_teleop=teleop)
        self.core = AdapterCore(pol, PolicyMeta(jm.POLICY_JOINTS, 50, HW, 30.0, jm.GRIP_1204, "1204"), self.log,
                                live=live, publish=self.sent.append if live else None, cfg=cfg,
                                prestart=PrestartConfig(), base=BASE)
        self.core.recording_ok = lambda now: True
        self.core.arb.recording_ok = lambda: True
        self.t, self.status, self.onoff, self.img_ok = 100.0, 1, False, True
        self.el_eff = 5.0                    # 팔꿈치 effort (평소 ~9 이하)
        self.run(0.2)                       # 관절·status·영상이 먼저 들어온 상태

    def key(self, k):
        {"s": self.core.request_start, "r": self.core.request_resume, "x": self.core.request_stop}[k](self.t)

    def run(self, seconds):
        for _ in range(int(round(seconds / DT))):
            self.core.on_status(self.status, self.t)
            if self.img_ok:
                self.core.on_image(jpeg(), self.t)
            pos = {**{n: 0.0 for n in NAMES}, **self.torso, **dict(zip(jm.POLICY_JOINTS, self.q))}
            eff = [self.el_eff if n == "r_el_p" else 1.0 for n in NAMES]
            self.core.on_joint_state(NAMES, [pos[n] for n in NAMES], self.t, eff)
            out = self.core.tick(self.t)
            if out:
                c11, c9 = out[0].value, out[1].value
                a = jm.cmd11_to_policy(c11, jm.GRIP_1204.from_cmd(c9[1]))
                self.q = self.q + self.follow * (a - self.q)
                for n in self.torso:
                    v = c11[jm.CMD11_ORDER.index(n)]
                    if v == v:
                        self.torso[n] += self.torso_follow * (math.radians(v) - self.torso[n])
            self.t = round(self.t + DT, 9)
        self.core.recording_ok = lambda now: True
        self.core.arb.recording_ok = lambda: True
        return self

    def home_sent(self):
        return [m for m in self.sent if m.command == 11]

    def rows(self, k):
        self.log.f.flush()
        return [r for r in side_log.read(self.tmp) if r["k"] == k]


def keep_rec(r):   # fresh_loop 이 새 Arbiter 를 만들면 녹화 확인 람다를 다시 붙인다 (노드에서는 core.recording_ok 경유)
    r.core.arb.recording_ok = lambda: True


class TestPrestart(unittest.TestCase):
    def test_full_sequence_live(self):
        r = Robot()
        r.key("s"); r.run(0.1)
        self.assertIs(r.core.seq.phase, Phase.HOMING)
        r.run(6)
        self.assertIs(r.core.seq.phase, Phase.HOMED, r.core.seq.msgs)
        dev = np.degrees(np.abs(np.delete(r.q - BASE.q9, jm.GRIP_IDX)))
        self.assertLess(dev.max(), 2.0)
        self.assertLess(abs(math.degrees(r.torso["head_p"]) - 38), 3)
        c11 = r.home_sent()[-1].value
        self.assertTrue(all(math.isnan(c11[jm.CMD11_ORDER.index(f"l_{j}")]) for j in jm.ARM))   # 왼팔 NaN
        # 이동 중 한 주기 변화량 ≤ 속도 상한 (10°/s → 0.33°/주기, 코사인 보간 최대 π/2 배)
        v = np.asarray([[m.value[jm.CMD11_ORDER.index(n)] for n in ("r_sh_r", "head_p")] for m in r.home_sent()])
        self.assertLess(np.abs(np.diff(v, axis=0)).max(), 10 / 30 * math.pi / 2 + 1e-6)
        n_home = len(r.sent)
        r.run(1)
        self.assertEqual(len(r.sent), n_home)                 # HOMED 는 발행 없음
        r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase, Phase.READY, r.core.seq.msgs)
        self.assertEqual(len(r.sent), n_home)                 # 점검도 발행 없음
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        old_loop = r.core.loop
        r.key("s"); keep_rec(r); r.run(0.5)
        self.assertIsNot(r.core.loop, old_loop)               # 새 Arbiter·앙상블
        self.assertIs(r.core.seq.phase, Phase.RUN)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertGreater(len(r.sent), n_home)
        self.assertEqual(len(r.rows("fresh_loop")), 1)

    def test_dry_publishes_nothing(self):
        r = Robot(live=False)
        r.key("s"); r.run(5)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        np.testing.assert_allclose(r.q, HOME_Q)               # 로봇 그대로
        r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase, Phase.READY)          # 홈 자세에서도 정책 출력이 q 근처면 통과
        r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertEqual(r.sent, [])

    def test_check_fails_on_jump_and_wobble(self):
        far = lambda rgb, q: np.tile(np.asarray(q) + np.radians(35.0), (50, 1))
        r = Robot(policy=far); r.key("s"); r.run(6); r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        self.assertTrue(any("점검 실패" in m and "튐" in m for m in r.core.seq.msgs))
        rng = np.random.default_rng(0)
        wob = lambda rgb, q: np.tile(np.asarray(q) + np.radians(rng.uniform(-4, 4, 9)), (50, 1))
        r = Robot(policy=wob); r.key("s"); r.run(6); r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        self.assertTrue(any("흔들림" in m for m in r.core.seq.msgs))

    def test_check_fails_without_images(self):
        r = Robot(); r.key("s"); r.run(6); r.img_ok = False; r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        self.assertTrue(any("추론" in m and "끊김" in m for m in r.core.seq.msgs))

    def test_x_aborts_homing_and_stops_publishing(self):
        r = Robot(); r.key("s"); r.run(1)
        n = len(r.sent); self.assertGreater(n, 0)
        r.key("x"); r.run(1)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertEqual(len(r.sent), n)

    def test_homing_refused_when_teleop_on(self):
        r = Robot(); r.status = 3; r.run(0.1); r.key("s"); r.run(0.5)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertEqual(r.sent, [])
        self.assertTrue(any("이동 거부" in m for m in r.core.seq.msgs))

    def test_tracking_abort(self):
        r = Robot(follow=0.0)               # 로봇이 안 따라옴 (모터 꺼짐 등): 총 이동 18° < 20° → 도달 시간 초과로 걸림
        r.key("s"); r.run(7)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertTrue(any("이동 실패" in m for m in r.core.seq.msgs))
        far = Robot(follow=0.0)             # 30° 넘게 떨어진 자세 → 이동 중 명령과의 차이 20° 초과로 중단
        far.q[3] += math.radians(30); far.run(0.1)
        far.key("s"); far.run(5)
        self.assertIs(far.core.seq.phase, Phase.IDLE)
        self.assertTrue(any("벌어짐" in m for m in far.core.seq.msgs))

    def test_ready_rechecks_if_pose_moved(self):
        r = Robot(); r.key("s"); r.run(6); r.key("s"); r.run(3.2)
        self.assertIs(r.core.seq.phase, Phase.READY)
        r.q = r.q + np.radians(6.0); r.run(0.1)
        r.key("s"); r.run(0.2)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        self.assertEqual(r.core.arb.mode, Mode.STOP)

    def test_after_run_stop_s_goes_home_r_resumes_in_place(self):
        r = Robot(); r.key("s"); r.run(6); r.key("s"); r.run(3.2); r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        r.key("x"); r.run(1.2)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        q_stop = r.q.copy()
        r.key("r"); keep_rec(r); r.run(0.5)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)          # 그 자리에서 바로 (이동 없음)
        self.assertEqual(r.core.n_fresh, 2)
        self.assertLess(np.degrees(np.abs(np.delete(r.q - q_stop, jm.GRIP_IDX))).max(), 10)

    def test_r_refused_before_first_run(self):
        r = Robot(); r.run(0.1); r.key("r"); r.run(0.5)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertEqual(r.core.arb.mode, Mode.STOP)

    def test_held_s_key_does_not_skip_phases(self):
        r = Robot()
        for _ in range(int(12 / DT)):          # s 를 12 s 꾹 누름 = 키 반복 30 Hz (이동 3 s + 점검 2 s 보다 김)
            r.key("s"); r.run(DT)
        self.assertIs(r.core.seq.phase, Phase.HOMED)          # 첫 s 로 이동만, 나머지는 무시
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertEqual(r.n_infer, 0)
        r.run(1.0); r.key("s"); r.run(0.1)                    # 떼었다가 다시 누르면 다음 단계
        self.assertIs(r.core.seq.phase, Phase.CHECKING)

    def test_double_tap_and_right_after_phase_change_ignored(self):
        r = Robot(); r.key("s"); r.run(0.3); r.key("s"); r.run(6)
        self.assertIs(r.core.seq.phase, Phase.HOMED)
        r.key("s"); r.run(3.2)                                  # HOMED 된 지 1 s 넘음 → 점검 → READY
        self.assertIs(r.core.seq.phase, Phase.READY)
        r.key("s"); r.run(0.1)                                  # READY 된 지 1.2 s → 받아들임
        self.assertIs(r.core.seq.phase, Phase.RUN)
        r2 = Robot(); r2.key("s"); r2.run(4.0)                  # HOMED 직후(<1 s) s
        self.assertIs(r2.core.seq.phase, Phase.HOMED)
        r2.key("s"); r2.run(0.1)
        self.assertIs(r2.core.seq.phase, Phase.HOMED, r2.core.seq.msgs)
        self.assertTrue(any("단계 바뀐 직후" in m for m in r2.core.seq.msgs))

    def _running(self, live=True):
        r = Robot(live=live); r.key("s"); r.run(6); r.key("s"); r.run(3.2); r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        return r

    def test_torque_trip_holds_measured_pose_then_stops(self):
        r = self._running()
        r.el_eff = 35.0
        n0 = len(r.sent)
        r.run(3 * DT)                                         # 3주기 연속 초과
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertIn("torque r_el_p", r.core.arb.stop_reason)
        q_at = r.q.copy()
        r.run(1.0)
        hold = [m for m in r.sent[n0:] if m.command == 11][-10:]
        self.assertEqual(len([m for m in r.sent[n0:] if m.command == 11]) - 2, 10)   # 초과 2주기 ACT + 유지 10주기
        held = jm.cmd11_to_policy(hold[-1].value)
        np.testing.assert_allclose(np.delete(held, jm.GRIP_IDX), np.delete(q_at, jm.GRIP_IDX), atol=math.radians(1.5))
        self.assertTrue(all(math.isnan(hold[-1].value[jm.CMD11_ORDER.index(n)]) for n in ("head_p", "l_sh_p")))
        n1 = len(r.sent); r.run(1.0)
        self.assertEqual(len(r.sent), n1)                     # 유지 후 발행 없음
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        self.assertEqual(r.core.n_torque_trips, 1)
        self.assertEqual(len(r.rows("torque_trip")), 1)

    def test_torque_short_spike_ignored(self):
        r = self._running()
        r.el_eff = 35.0; r.run(2 * DT); r.el_eff = 5.0; r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertEqual(r.core.n_torque_trips, 0)

    def test_torque_trip_during_homing(self):
        r = Robot(); r.key("s"); r.run(1.0)
        r.el_eff = 30.0; r.run(0.2)
        self.assertIs(r.core.seq.phase, Phase.IDLE)
        r.run(0.5)                                            # 유지 명령 10주기 끝
        self.assertEqual(r.rows("c11")[-1]["src"], "hold")
        n = len(r.sent); r.run(1.0)
        self.assertEqual(len(r.sent), n)

    def test_torque_ignored_when_idle_and_when_off(self):
        r = Robot(); r.el_eff = 50.0; r.run(1)
        self.assertEqual(r.core.n_torque_trips, 0)            # 발행 안 하는 중에는 감시 안 함
        r = self._running(); r.core.torque_limit = 0; r.el_eff = 50.0; r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)

    def test_torque_trip_dry_publishes_nothing(self):
        r = self._running(live=False); r.el_eff = 35.0; r.run(1)
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertEqual(r.sent, [])

    def test_legacy_without_prestart(self):
        r = Robot(); r.core.seq = None
        r.key("s"); keep_rec(r); r.run(0.5)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)


if __name__ == "__main__":
    unittest.main()


class FakeMasker:
    """DeployMasker 흉내: BGR 받아 BGR 돌려줌. wait_base 동안 원본, 그 뒤 검정 이미지."""

    def __init__(self):
        self.frames, self.states, self.resets = [], [], 0
        self.cfg = None

    def reset(self):
        self.resets += 1; self.k = 0

    @staticmethod
    def render(frame, masks):                 # DeployMasker.render 와 같음
        out = np.zeros_like(frame)
        for m in masks:
            if m is not None:
                out[m] = frame[m]
        return out

    def _select(self, frame):                 # 점검(②) 검출 확인용: 집게·캔 찾음
        self.sel_debug = dict(points=[[10.0, 20]], chosen=0, row_tol=5)
        return (None, None), "1 cans, picked can_stand at [10, 18]"

    def step(self, frame, state):
        self.frames.append(frame.copy()); self.states.append(np.asarray(state).copy()); self.k += 1
        if self.k > 3:
            return np.zeros_like(frame), dict(t=self.k, phase="tracking", event="base: fake" if self.k == 4 else None,
                                              masked=True, ms=1.0, d=0.0, grip=float(state[15]))
        return frame, dict(t=self.k, phase="wait_base", event=None, masked=False, ms=1.0, d=0.0, grip=float(state[15]))


class TestSamWiring(unittest.TestCase):
    def _robot(self):
        from hgdagger.sam_input import SamInput
        r = Robot()
        fm = FakeMasker(); fm.reset()
        r.core.sam = SamInput("unused", masker=fm)
        seen = []
        pol = r.policy
        r.policy = lambda rgb, q: (seen.append(rgb.copy()), pol(rgb, q))[1]
        return r, fm, seen

    def test_masker_in_check_and_run_reset_each_time_policy_gets_mask(self):
        r, fm, seen = self._robot()
        resets0 = fm.resets
        r.key("s"); r.run(6)
        self.assertEqual(len(fm.frames), 0)                    # 이동 중에는 마스커 안 돎
        r.key("s"); r.run(3.5)
        self.assertEqual(fm.resets, resets0 + 1)               # ② 시작 때 초기화
        self.assertGreater(len(fm.frames), 20)                 # ② 동안 마스커 돎
        self.assertIs(r.core.seq.phase, Phase.READY, r.core.seq.msgs)
        n_check = len(fm.frames)
        r.key("s"); keep_rec(r); r.run(1)
        self.assertEqual(fm.resets, resets0 + 2)               # ③ 시작 때 다시 초기화
        self.assertGreater(len(fm.frames), n_check)
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertEqual(int(seen[-1].max()), 0)               # 정책 입력 = 마스크(검정) 영상
        self.assertEqual(len(fm.states[-1]), 19)
        self.assertTrue(any(x["event"] == "base: fake" for x in r.rows("sam")))

    def test_state19_order_matches_dataset(self):
        from hgdagger.sam_input import STATE19, js_to_state19
        names = ["l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r", "l_gripper", "r_sh_p", "r_sh_r",
                 "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper", "waist_y", "waist_upper_pitch",
                 "waist_lower_pitch"]                         # data/pickplace_1204_real_v2_invgrip meta/info.json
        self.assertEqual(list(STATE19), names)
        js = names[::-1] + ["head_p", "left_wheel_joint"]
        pos = [0.01 * (i + 1) for i in range(len(js))]
        pos[js.index("r_gripper")] = 1.4                      # 0~1 로 자름
        s = js_to_state19(js, pos)
        for k, n in enumerate(names):
            self.assertAlmostEqual(s[k], 1.0 if n == "r_gripper" else pos[js.index(n)])

    def test_rgb_bgr_roundtrip(self):
        from hgdagger.sam_input import SamInput

        class Echo:
            def reset(self): pass

            def step(self, f, s):
                self.f = f.copy(); out = f.copy(); return out, dict(masked=True)
        e = Echo(); si = SamInput("x", masker=e)
        rgb = np.zeros((4, 4, 3), np.uint8); rgb[..., 0] = 200        # 빨강
        out, _ = si.step(rgb, np.zeros(19), 0.0)
        self.assertEqual(int(e.f[0, 0, 2]), 200)                       # 마스커는 BGR 로 받음
        np.testing.assert_array_equal(out, rgb)                        # 다시 RGB

    def test_live_allowed_only_with_masker(self):
        from types import SimpleNamespace
        from hgdagger.ros_node import check_live_allowed
        m = PolicyMeta(jm.POLICY_JOINTS, 50, HW, 30.0, jm.GRIP_1204, "1204", image_input="sam_mask")
        a = SimpleNamespace(live=True, allow_grip_mismatch=False)
        with self.assertRaises(SystemExit):
            check_live_allowed(m, a, sam_loaded=False)
        check_live_allowed(m, a, sam_loaded=True)
