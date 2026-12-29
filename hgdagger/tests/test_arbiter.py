import math
import unittest

import numpy as np

from hgdagger.arbiter import Arbiter, ArbiterConfig, Mode, TemporalEnsembler

DT = 1 / 30


class Harness:
    """30 Hz 루프 흉내: status 10 Hz, 영상·관절 매 주기 (끊김 조절 가능)."""

    def __init__(self, cfg=None, recording=True):
        self.rec = recording
        self.arb = Arbiter(cfg or ArbiterConfig(), recording_ok=lambda: self.rec)
        self.t = 0.0
        self.status = 1
        self.img_ok = True
        self.status_ok = True
        self.q = np.zeros(9)
        self.policy = np.zeros(9)
        self.ens = TemporalEnsembler(chunk=50)
        self.sent = []   # (t, mode, action)
        self.n_infer = 0
        self.resets = 0

    def tick(self):
        k = round(self.t / DT)
        if self.status_ok and k % 3 == 0:
            self.arb.on_status(self.status, self.t)
        if self.img_ok:
            self.arb.on_image(self.t)
        self.arb.on_joint_state(self.q, self.t)
        plan = self.arb.pre_tick(self.t)
        if plan.reset_buffer:
            self.ens.reset(); self.resets += 1
        if plan.infer:
            self.n_infer += 1
            self.ens.add(np.tile(self.policy, (50, 1)))
        out = self.arb.post_tick(self.t, self.ens.current() if plan.mode is Mode.AUTO else None)
        if out.action is not None:
            self.q = out.action.astype(float)   # 완벽 추종
        self.sent.append((self.t, out.mode, out.action))
        self.ens.advance()
        self.t = round(self.t + DT, 9)
        return out

    def run(self, seconds):
        outs = [self.tick() for _ in range(int(round(seconds / DT)))]
        return outs

    def press_on(self):
        self.arb.on_onoff(True, self.t)
        self.status = 2

    def press_off(self, human=True):
        self.arb.on_onoff(False, self.t, human=human)
        self.status = 1

    def start(self):
        self.run(0.2)
        self.arb.request_start(self.t)
        self.tick()


class TestStart(unittest.TestCase):
    def test_starts_in_stop_and_needs_request(self):
        h = Harness(); h.run(1.0)
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertTrue(all(a is None for _, _, a in h.sent))
        h.arb.request_start(h.t); h.tick()
        self.assertIs(h.arb.mode, Mode.AUTO)

    def test_start_rejected_when_teleop_on(self):
        h = Harness(); h.press_on(); h.run(0.3)
        h.arb.request_start(h.t); h.tick()
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertEqual(h.arb.events[-1].kind, "start_rejected")

    def test_start_rejected_when_not_recording(self):
        h = Harness(recording=False); h.start()
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertIn("recording", h.arb.events[-1].detail)


class TestHandover(unittest.TestCase):
    def test_on_stops_commands_same_tick(self):
        h = Harness(); h.start(); h.run(0.5)
        h.press_on()
        out = h.tick()
        self.assertIs(out.mode, Mode.HUMAN)
        self.assertIsNone(out.action)

    def test_shadow_inference_in_human(self):
        h = Harness(); h.start(); h.press_on(); h.tick()
        n0 = h.n_infer; h.run(1.0)
        self.assertGreater(h.n_infer - n0, 25)          # shadow 추론은 계속
        self.assertTrue(all(a is None for t, m, a in h.sent[-30:]))

    def test_human_off_resumes_after_wait_with_buffer_reset(self):
        h = Harness(); h.start(); h.press_on(); h.run(1.0)
        r0 = h.resets
        h.press_off(human=True); t_off = h.t
        h.run(0.8)
        auto = [t for t, m, a in h.sent if m is Mode.AUTO and t > t_off]
        self.assertTrue(auto)
        self.assertGreaterEqual(auto[0] - t_off, 0.5 - 1e-6)
        self.assertLess(auto[0] - t_off, 0.5 + 2 * DT)
        self.assertEqual(h.resets, r0 + 1)

    def test_off_without_human_signal_stops(self):
        h = Harness(); h.start(); h.press_on(); h.run(1.0)
        h.press_off(human=False); h.run(1.0)
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertIn("without human", h.arb.stop_reason)

    def test_real_mode_off_ok_without_signal_if_image_fresh(self):
        h = Harness(ArbiterConfig(require_human_off_signal=False)); h.start(); h.press_on(); h.run(1.0)
        h.press_off(human=False); h.run(1.0)
        self.assertIs(h.arb.mode, Mode.AUTO)

    def test_off_while_image_stale_stops(self):
        h = Harness(ArbiterConfig(require_human_off_signal=False)); h.start(); h.press_on(); h.run(1.0)
        h.img_ok = False; h.run(0.5)          # Data Studio 멈춤: 미리보기 먼저 끊김
        h.press_off(human=False); h.run(0.5)
        self.assertIs(h.arb.mode, Mode.STOP)

    def test_status_only_on_detected(self):
        """실기: status=2 가 onoff 보다 0.14 s 먼저 온 사례."""
        h = Harness(); h.start(); h.run(0.3)
        h.status = 2; h.run(0.15)
        self.assertIs(h.arb.mode, Mode.HUMAN)

    def test_reon_during_wait_cancels_resume(self):
        h = Harness(); h.start(); h.press_on(); h.run(0.5)
        h.press_off(); h.run(0.2); h.press_on(); h.run(1.0)
        self.assertIs(h.arb.mode, Mode.HUMAN)


class TestStops(unittest.TestCase):
    def test_status_timeout(self):
        h = Harness(); h.start(); h.status_ok = False; h.run(0.7)
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertIn("status timeout", h.arb.stop_reason)

    def test_image_gap_follows_plan_then_stops(self):
        h = Harness(); h.start(); h.run(0.5)
        h.img_ok = False
        h.run(0.3 + DT / 2)                                     # 0.3 s 까지는 같은 이미지로 추론
        n0 = h.n_infer
        outs = h.run(0.6)
        self.assertEqual(h.n_infer, n0)                         # 0.3 s 넘으면 새 추론 없음
        self.assertTrue(all(o.mode is Mode.AUTO and o.action is not None for o in outs))   # 계획대로 계속
        h.run(0.2)
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertIn("image timeout", h.arb.stop_reason)

    def test_short_gap_resumes_inference(self):
        h = Harness(); h.start(); h.img_ok = False; h.run(0.5); h.img_ok = True; n0 = h.n_infer; h.run(0.3)
        self.assertIs(h.arb.mode, Mode.AUTO); self.assertGreater(h.n_infer, n0)

    def test_policy_jump_stops(self):
        h = Harness(); h.start(); h.run(0.3)
        h.policy = np.zeros(9); h.policy[0] = math.radians(40); h.ens.reset()
        h.run(0.1)
        self.assertIs(h.arb.mode, Mode.STOP)
        self.assertIn("policy jump", h.arb.stop_reason)

    def test_entry_jump_stops_by_default(self):
        h = Harness(); h.policy = np.zeros(9); h.policy[3] = math.radians(-36)
        h.start(); h.run(0.1)
        self.assertIs(h.arb.mode, Mode.STOP); self.assertIn("policy jump", h.arb.stop_reason)

    def test_entry_grace_rate_limits_instead_of_stop(self):
        """sim --entry-grace: 진입 직후 튐은 STOP 대신 변화량 제한으로 따라가고, 기록은 한 번."""
        h = Harness(ArbiterConfig(entry_grace=0.5)); h.policy = np.zeros(9); h.policy[3] = math.radians(-36)
        h.start(); h.run(1.5)
        self.assertIs(h.arb.mode, Mode.AUTO)
        kinds = [e.kind for e in h.arb.events]
        self.assertEqual(kinds.count("entry_grace_jump"), 1)
        steps = np.abs(np.diff([a[3] for _, m, a in h.sent if a is not None]))
        self.assertLessEqual(steps.max(), math.radians(4.0) + 1e-6)
        self.assertAlmostEqual(h.sent[-1][2][3], math.radians(-36), places=4)

    def test_entry_grace_does_not_cover_later_jumps(self):
        h = Harness(ArbiterConfig(entry_grace=0.5)); h.start(); h.run(1.0)
        h.policy = np.zeros(9); h.policy[0] = math.radians(40); h.ens.reset(); h.run(0.1)
        self.assertIs(h.arb.mode, Mode.STOP)

    def test_nan_stops(self):
        h = Harness(); h.start(); h.policy = np.full(9, np.nan); h.ens.reset(); h.run(0.1)
        self.assertIs(h.arb.mode, Mode.STOP)

    def test_manual_resume_only(self):
        h = Harness(); h.start(); h.status_ok = False; h.run(0.7); h.status_ok = True; h.run(1.0)
        self.assertIs(h.arb.mode, Mode.STOP)
        h.arb.request_start(h.t); h.tick()
        self.assertIs(h.arb.mode, Mode.AUTO)


class TestRateLimit(unittest.TestCase):
    def test_slow_start_then_normal(self):
        cfg = ArbiterConfig(max_step=(math.radians(1.0),) * 9)
        h = Harness(cfg); h.policy = np.zeros(9); h.policy[0] = math.radians(20)
        h.start(); h.run(1.5)
        acts = [a[0] for t, m, a in h.sent if a is not None]
        d = np.diff([0.0] + acts)
        self.assertAlmostEqual(d[0], math.radians(0.5), places=5)     # 첫 0.5 s: 절반
        self.assertAlmostEqual(d[16], math.radians(1.0), places=5)    # 이후 정상 상한
        self.assertAlmostEqual(acts[-1], math.radians(20), places=5)  # 결국 목표 도달

    def test_first_command_from_measured(self):
        h = Harness(); h.q = np.full(9, 0.3); h.policy = np.full(9, 0.3); h.start()
        first = next(a for t, m, a in h.sent if a is not None)
        np.testing.assert_allclose(first, 0.3, atol=1e-6)


class TestEnsembler(unittest.TestCase):
    def test_weights_and_expiry(self):
        e = TemporalEnsembler(chunk=3, k=0.01)
        e.add(np.array([[1.0], [1.0], [1.0]])); e.advance()
        e.add(np.array([[2.0], [2.0], [2.0]]))
        v = e.current()[0]
        w = np.exp(-0.01 * np.arange(2)); w /= w.sum()
        self.assertAlmostEqual(v, w[0] * 1 + w[1] * 2)
        e.advance(); e.advance()
        self.assertAlmostEqual(e.current()[0], 2.0)    # 첫 chunk 만료
        e.advance()
        self.assertIsNone(e.current())


if __name__ == "__main__":
    unittest.main()
