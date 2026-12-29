"""실기 어댑터 핵심(AdapterCore) — rclpy·GPU 없이. 실기 토픽 순서대로 콜백을 흉내 낸다."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from hgdagger import joint_map as jm
from hgdagger import side_log
from hgdagger.arbiter import ArbiterConfig, Mode
from hgdagger.ros_adapter import (AdapterCore, PolicyMeta, command_values, decode_jpeg, js_to_q9,
                                             recording_from_status)
from hgdagger.ros_node import check_live_allowed, make_cfg, parse_args

DT = 1 / 30
JS_NAMES = list(jm.TORSO) + [f"l_{j}" for j in jm.ARM] + [f"r_{j}" for j in jm.ARM] + ["l_gripper", "r_gripper"]
HW = (36, 64)
_RIGS = []
GOAL = np.array([0.3, -0.5, 0.2, -1.2, 0.0, -0.3, 0.0, 0.5, 0.05])


def meta(grip="1204"):
    conv = {"1204": jm.GRIP_1204, "1127": jm.GRIP_1127}[grip]
    return PolicyMeta(jm.POLICY_JOINTS, 50, HW, 30.0, conv, grip)


def jpeg(hw=HW):
    return cv2.imencode(".jpg", np.full((*hw, 3), 120, np.uint8))[1].tobytes()


def js_msg(q9):
    pos = {n: 0.0 for n in JS_NAMES}
    pos.update(dict(zip(jm.POLICY_JOINTS, q9)))
    return JS_NAMES, [pos[n] for n in JS_NAMES]


class Rig:
    """가짜 로봇: 명령 쪽으로 1차 지연. 텔레옵은 status/onoff만."""

    def __init__(self, live, recording=True, grip="1204", policy=None):
        self.tmp = Path(tempfile.mkdtemp()) / "side.jsonl"
        self.log = side_log.SideLog(self.tmp, round=0, clock="test")
        _RIGS.append(self)
        self.sent = []
        self.n_infer = 0

        def pol(rgb, q):
            self.n_infer += 1
            assert rgb.shape == (*HW, 3) and rgb.dtype == np.uint8
            return np.tile(GOAL, (50, 1)) if policy is None else policy(rgb, q)
        self.core = AdapterCore(pol, meta(grip), self.log, live=live, publish=self.sent.append if live else None)
        self.q = np.array([0.1, -0.4, 0.1, -1.4, 0.0, -0.2, 0.0, 0.6, 0.0])
        self.t = 100.0
        self.status, self.recording = 1, recording
        self.img_ok = True

    def run(self, seconds, events=()):
        ev = sorted(events)
        for _ in range(int(round(seconds / DT))):
            while ev and ev[0][0] <= self.t:
                _, kind, v = ev.pop(0)
                if kind == "onoff":
                    self.core.on_onoff(v, self.t); self.status = 2 if v else 1
                elif kind == "start":
                    self.core.request_start(self.t)
                elif kind == "stop":
                    self.core.request_stop(self.t)
                elif kind == "img":
                    self.img_ok = v
            self.core.on_status(self.status, self.t)
            self.core.on_recording_status({"available": True, "recording": self.recording, "error": None}, self.t)
            if self.img_ok:
                self.core.on_image(jpeg(), self.t)
            self.core.on_joint_state(*js_msg(self.q), self.t)
            before = len(self.sent)
            out = self.core.tick(self.t)
            if self.core.live and out:
                c11, c9 = out[0].value, out[1].value
                a = jm.cmd11_to_policy(c11, jm.GRIP_1204.from_cmd(c9[1]))
                self.q = self.q + 0.3 * (a - self.q)
            assert len(self.sent) - before == len(out)
            self.t = round(self.t + DT, 9)
        return self

    def lines(self):
        self.log.f.flush()
        return side_log.read(self.tmp)


class TestConversions(unittest.TestCase):
    def test_js_to_q9_by_name_and_grip_clip(self):
        names, pos = js_msg([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.4, -0.2])
        q = js_to_q9(names[::-1], pos[::-1])          # 순서 무관
        np.testing.assert_allclose(q, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0, -0.2], atol=1e-6)
        q = js_to_q9(*js_msg([0] * 7 + [-0.3, 0]))
        self.assertEqual(q[jm.GRIP_IDX], 0.0)          # Data Studio 처럼 0~1
        self.assertIsNone(js_to_q9(["r_sh_p"], [0.0]))

    def test_command_values(self):
        c11, c9 = command_values(GOAL, jm.GRIP_1204)
        self.assertEqual(len(c11), 19)
        self.assertAlmostEqual(c11[jm.CMD11_ORDER.index("r_el_p")], math.degrees(-1.2))
        self.assertTrue(math.isnan(c11[jm.CMD11_ORDER.index("l_sh_p")]))
        self.assertTrue(math.isnan(c11[jm.CMD11_ORDER.index("head_p")]))
        self.assertEqual(c9, [0.7, 0.5])
        c11, _ = command_values(GOAL, jm.GRIP_1204, nan_others=False, hold_deg={f"l_{j}": 0.0 for j in jm.ARM})
        self.assertEqual(c11[jm.CMD11_ORDER.index("head_p")], 38.0)

    def test_decode_jpeg_rejects_other_size(self):
        self.assertEqual(decode_jpeg(jpeg(), HW).shape, (*HW, 3))
        self.assertIsNone(decode_jpeg(jpeg((40, 64)), HW))
        self.assertIsNone(decode_jpeg(b"junk", HW))

    def test_recording_from_status(self):
        real = {"available": True, "error": None, "recording": False, "data_path": "pick&place_1204"}
        self.assertFalse(recording_from_status(real))
        self.assertTrue(recording_from_status(dict(real, recording=True)))
        self.assertFalse(recording_from_status(dict(real, recording=True, error="x")))
        self.assertFalse(recording_from_status(None))

    def test_meta_load_checks_joints(self):
        d = dict(joint_names=list(jm.POLICY_JOINTS), chunk=50, image_hw=[360, 640], fps=30.0, grip_convention="1127", step=1)
        p = Path(tempfile.mkdtemp()) / "m.meta.json"
        p.write_text(json.dumps(d))
        m = PolicyMeta.load(p)
        self.assertEqual((m.grip_name, m.chunk, m.image_hw), ("1127", 50, (360, 640)))
        p.write_text(json.dumps(dict(d, joint_names=["a"] * 9)))
        with self.assertRaises(ValueError):
            PolicyMeta.load(p)


class TestNodeArgs(unittest.TestCase):
    base = ["--engine", "e", "--meta", "m", "--round", "0"]

    def test_default_is_dry_run(self):
        self.assertFalse(parse_args(self.base).live)

    def test_live_refuses_old_grip_and_no_rec_check(self):
        a = parse_args(self.base + ["--live"])
        with self.assertRaises(SystemExit):
            check_live_allowed(meta("1127"), a)
        check_live_allowed(meta("1204"), a)
        check_live_allowed(meta("1127"), parse_args(self.base))       # dry-run 은 허용
        with self.assertRaises(SystemExit):
            parse_args(self.base + ["--live", "--no-recording-check"])

    def test_live_refuses_sam_mask_input(self):
        live = parse_args(self.base + ["--live"])
        sam = meta("1204"); sam.image_input = "sam_mask"
        with self.assertRaises(SystemExit):
            check_live_allowed(sam, live)
        with self.assertRaises(SystemExit):
            check_live_allowed(sam, parse_args(self.base + ["--live", "--allow-grip-mismatch"]))
        check_live_allowed(sam, parse_args(self.base))                # dry-run 은 허용
        self.assertEqual(meta("1204").image_input, "rgb")

    def test_meta_load_input_field(self):
        d = dict(joint_names=list(jm.POLICY_JOINTS), chunk=50, image_hw=[360, 640], fps=30.0, grip_convention="1204", step=1)
        p = Path(tempfile.mkdtemp()) / "m.meta.json"
        p.write_text(json.dumps(d))
        self.assertEqual(PolicyMeta.load(p).image_input, "rgb")
        p.write_text(json.dumps(dict(d, input="sam_mask")))
        self.assertEqual(PolicyMeta.load(p).image_input, "sam_mask")


class TestCore(unittest.TestCase):
    def tearDown(self):
        while _RIGS:
            f = _RIGS.pop().log.f
            f.closed or f.close()

    def test_dry_run_never_publishes(self):
        r = Rig(live=False).run(6, [(100.2, "start", None), (102.0, "onoff", True), (104.0, "onoff", False)])
        self.assertEqual(r.sent, [])
        self.assertGreater(r.n_infer, 100)                 # 추론·상태 전환은 함
        kinds = [e["kind"] for e in r.lines() if e["k"] == "event"]
        self.assertIn("STOP->AUTO", kinds); self.assertIn("AUTO->HUMAN", kinds); self.assertIn("HUMAN->AUTO", kinds)

    def test_live_auto_only_and_converges(self):
        r = Rig(live=True).run(4, [(100.2, "start", None)])
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        self.assertTrue(r.sent and all(m.command in (9, 11) for m in r.sent))
        self.assertTrue(all(m.style == (1 if m.command == 11 else 0) for m in r.sent))
        np.testing.assert_allclose(r.q[:7], GOAL[:7], atol=0.02)

    def test_teleop_on_stops_publish_same_tick_and_resumes(self):
        r = Rig(live=True).run(2, [(100.2, "start", None)])
        n = len(r.sent)
        r.run(1.0, [(r.t, "onoff", True)])
        self.assertEqual(len(r.sent), n)                   # on 받은 주기부터 발행 없음
        self.assertEqual(r.core.arb.mode, Mode.HUMAN)
        t_off = r.t
        r.run(1.0, [(t_off, "onoff", False)])              # 실기 Y: 사람 신호 없이 off → 0.5 s 뒤 AUTO
        self.assertEqual(r.core.arb.mode, Mode.AUTO)
        ev = [e for e in r.lines() if e["k"] == "event" and e["kind"] == "HUMAN->AUTO"]
        self.assertAlmostEqual(ev[-1]["t"] - t_off, 0.5, delta=0.04)
        self.assertGreater(len(r.sent), n)

    def test_start_rejected_without_recording(self):
        r = Rig(live=True, recording=False).run(1, [(100.2, "start", None)])
        self.assertEqual(r.sent, [])
        rej = [e for e in r.lines() if e["k"] == "event" and e["kind"] == "start_rejected"]
        self.assertIn("Data Studio not recording", rej[0]["detail"])

    def test_image_loss_stops(self):
        r = Rig(live=True).run(2, [(100.2, "start", None)])
        r.run(1.5, [(r.t, "img", False)])
        self.assertEqual(r.core.arb.mode, Mode.STOP)
        self.assertIn("image timeout", r.core.arb.stop_reason)

    def test_no_joint_states_stays_stop(self):
        r = Rig(live=True)
        r.core.request_start(r.t)
        for _ in range(10):
            r.core.on_status(1, r.t); r.core.on_image(jpeg(), r.t)
            self.assertEqual(r.core.tick(r.t), [])
            r.t += DT
        self.assertEqual(r.core.arb.mode, Mode.STOP)

    def test_teleop_commands_logged_only_outside_auto(self):
        r = Rig(live=False)
        for i in range(8):
            r.core.on_command_seen(11, [0.0] * 19, r.t + i)
        self.assertEqual(sum(1 for l in r.lines() if l["k"] == "c11" and l["src"] == "teleop"), 2)

    def test_side_log_passes_checker(self):
        from hgdagger.check_side_log import check
        r = Rig(live=True).run(8, [(100.2, "start", None), (102.0, "onoff", True), (104.0, "onoff", False)])
        r.log.close()
        res = check(r.tmp)
        self.assertTrue(res["on_stops_act_same_tick"][0], res["on_stops_act_same_tick"])
        self.assertTrue(res["single_command_source"][0])
        self.assertTrue(res["fields_present"][0], res["fields_present"])


if __name__ == "__main__":
    unittest.main()


class TestCheckDryrun(unittest.TestCase):
    def test_dry_run_log_analysis(self):
        from hgdagger.check_dryrun import analyze
        r = Rig(live=False)
        r.log.write(r.t, "perf", ticks=30, p50_ms=10.0, max_ms=12.0, over_period=0, bad_images=0)
        r.run(1.0, [(100.1, "start", None)])
        r.run(0.1, [(r.t, "onoff", True)])
        c11, c9 = command_values(GOAL + np.r_[np.full(7, math.radians(2.0)), 0, 0], jm.GRIP_1204)
        for _ in range(30):                       # HUMAN 중 벤더 텔레옵 명령이 토픽에 보임
            for _ in range(4):
                r.core.on_command_seen(11, c11, r.t); r.core.on_command_seen(9, c9, r.t)
            r.run(DT)
        t_off = r.t
        r.run(1.0, [(t_off, "onoff", False)])
        r.log.close()
        res = analyze(r.tmp)
        self.assertEqual(res["switch"]["on_from_auto"], "1/1")
        self.assertTrue(res["switch"]["ok"], res["switch"])
        self.assertGreater(res["shadow"]["n"], 20)
        self.assertAlmostEqual(res["shadow"]["mae_deg"]["r_el_p"], 2.0, delta=0.05)
        self.assertEqual(res["shadow"]["jumps_over_30deg"], 0)
        self.assertEqual(r.sent, [])
        self.assertTrue(res["image"]["ok"])


class TestInferMonitor(unittest.TestCase):
    def test_monitor_flags_and_no_commands(self):
        from hgdagger.ros_adapter import InferMonitor, SafetyLimits, format_summary
        q = np.array([0.1, -0.4, 0.1, -1.0, 0.0, -0.2, 0.0, 0.6, 0.0])
        ch = np.tile(q, (50, 1)); ch[:, 3] = np.linspace(-1.0, -1.1, 50)
        mon = InferMonitor(lambda rgb, qq: ch, meta(), None)
        t = 50.0
        self.assertIsNone(mon.tick(t))                          # 입력 없으면 추론 안 함
        for k in range(30):
            mon.on_image(jpeg(), t); mon.on_joint_state(*js_msg(q), t)
            r = mon.tick(t); t += DT
        self.assertFalse(r["hard"].any() or r["jump"].any() or r["train"].any())
        s = mon.summary()
        self.assertTrue(s["ok"]); self.assertEqual(s["n"], 30)
        txt = format_summary(s)
        self.assertIn("r_el_p", txt); self.assertIn("발행 없음", txt)
        # 한계 밖·튐
        bad = ch.copy(); bad[:, 3] = 0.3; bad[0, 0] = q[0] + math.radians(40)
        f = SafetyLimits.load().check(bad, q)
        self.assertTrue(f["hard"][3] and f["jump"][0] and f["train"][3])
        self.assertFalse(f["hard"][0])

    def test_infer_only_refuses_live(self):
        with self.assertRaises(SystemExit):
            parse_args(["--engine", "e", "--meta", "m", "--round", "0", "--live", "--infer-only"])


class TestClip(unittest.TestCase):
    def test_live_commands_clipped_to_joint_limits(self):
        over = GOAL.copy(); over[3] = math.radians(-85.0); over[7] = 0.75     # 팔꿈치 한계 −80° 밖, 그리퍼 0.7 밖
        r = Rig(live=True, policy=lambda rgb, q: np.tile(over, (50, 1))).run(4, [(100.2, "start", None)])
        c11 = [m.value for m in r.sent if m.command == 11]
        c9 = [m.value for m in r.sent if m.command == 9]
        el = [v[jm.CMD11_ORDER.index("r_el_p")] for v in c11]
        self.assertAlmostEqual(min(el), -80.0, places=4)                 # −85 로 가려 해도 −80 에서 멈춤
        self.assertLessEqual(max(v[1] for v in c9), 0.7)
        self.assertGreater(r.core.n_clipped, 0)
        self.assertTrue(any(l["k"] == "clip" and "r_el_p" in l["joints"] for l in r.lines()))

    def test_small_overshoot_is_clip_not_hard(self):
        from hgdagger.ros_adapter import SafetyLimits
        q = GOAL.copy(); q[3] = math.radians(-79.0)
        ch = np.tile(q, (50, 1)); ch[10:, 3] = math.radians(-80.2); ch[5:, 7] = 0.704
        f = SafetyLimits.load().check(ch, q)
        self.assertTrue(f["clip"][3] and f["clip"][7])
        self.assertFalse(f["hard"].any())
        ch[20:, 3] = math.radians(-81.0)
        f = SafetyLimits.load().check(ch, q)
        self.assertTrue(f["hard"][3]); self.assertFalse(f["clip"][3])


class TestNoTeleop(unittest.TestCase):
    def _core(self, sent):
        from hgdagger.arbiter import ArbiterConfig
        tmp = Path(tempfile.mkdtemp()) / "s.jsonl"
        log = side_log.SideLog(tmp, round=0); self.addCleanup(lambda: log.f.closed or log.f.close())
        cfg = ArbiterConfig(require_human_off_signal=False, require_teleop=False)
        core = AdapterCore(lambda rgb, q: np.tile(GOAL, (50, 1)), meta(), log, live=True, publish=sent.append, cfg=cfg)
        core.recording_ok = lambda now: True
        return core

    def test_runs_without_status_and_stops_on_image_loss(self):
        sent = []
        core = self._core(sent)
        q = np.array([0.1, -0.4, 0.1, -1.4, 0.0, -0.2, 0.0, 0.6, 0.0]); t = 10.0
        for k in range(100):                      # status 한 번도 없음
            if k < 60:
                core.on_image(jpeg(), t)
            core.on_joint_state(*js_msg(q), t)
            if k == 2:
                core.request_start(t)
            core.tick(t); t += DT
        self.assertGreater(len(sent), 50)
        self.assertEqual(core.arb.mode, Mode.STOP)
        self.assertIn("image timeout", core.arb.stop_reason)

    def test_manual_stop(self):
        sent = []
        core = self._core(sent)
        q = GOAL.copy(); t = 10.0
        for k in range(30):
            core.on_image(jpeg(), t); core.on_joint_state(*js_msg(q), t)
            if k == 1:
                core.request_start(t)
            if k == 15:
                core.request_stop(t)
            core.tick(t); t += DT
        n = len(sent)
        self.assertEqual(core.arb.mode, Mode.STOP)
        self.assertLessEqual(n, 2 * 14)

    def test_args(self):
        b = ["--engine", "e", "--meta", "m", "--round", "0"]
        a = parse_args(b + ["--live", "--no-teleop"])
        self.assertTrue(a.live and a.no_teleop and a.no_recording_check)
        with self.assertRaises(SystemExit):
            parse_args(b + ["--live", "--no-recording-check"])

    def test_entry_grace_arg(self):
        b = ["--engine", "e", "--meta", "m", "--round", "0"]
        self.assertEqual(make_cfg(parse_args(b)).entry_grace, 0.0)                 # 기본 꺼짐
        self.assertEqual(make_cfg(parse_args(b + ["--live", "--entry-grace", "0.5"])).entry_grace, 0.5)
        for bad in ("-0.1", "1.5"):
            with self.assertRaises(SystemExit):
                parse_args(b + ["--entry-grace", bad])


class TestEventAlerts(unittest.TestCase):
    def _arb(self):
        from hgdagger.arbiter import Arbiter
        a = Arbiter(ArbiterConfig())
        a.t_auto = 10.0
        return a

    def test_parse_jump(self):
        from hgdagger.ros_adapter import parse_jump
        self.assertEqual(parse_jump("policy jump idx [3] [-0.633]"), [("r_el_p", -0.633)])
        self.assertEqual(parse_jump("policy jump idx [0, 8] [0.6, -0.7]"), [("r_sh_p", 0.6), ("waist_y", -0.7)])
        self.assertIsNone(parse_jump("teleop off"))

    def test_jump_banner_and_repeat(self):
        from hgdagger.ros_adapter import EventAlerts
        arb = self._arb(); al = EventAlerts(bell=False)
        arb._log(10.0, "STOP->AUTO", "start"); arb._log(10.03, "AUTO->STOP", "policy jump idx [3] [-0.633]")
        out = "\n".join(al.poll(arb))
        self.assertIn("STOP->AUTO", out); self.assertIn("정책 튐", out); self.assertIn("r_el_p", out)
        self.assertIn("-36.3°", out); self.assertIn("재개 직후", out); self.assertEqual(al.n_jump, 1)
        self.assertEqual(al.poll(arb), [])                                  # 같은 이벤트 두 번 안 냄
        arb.t_auto = 12.0; arb._log(12.0, "STOP->AUTO", "start"); arb._log(12.03, "AUTO->STOP", "policy jump idx [3] [-0.636]")
        out = "\n".join(al.poll(arb))
        self.assertIn("반복 2회", out); self.assertEqual(al.n_jump, 2)

    def test_other_stop_is_one_line(self):
        from hgdagger.ros_adapter import EventAlerts
        arb = self._arb(); al = EventAlerts(bell=False)
        arb._log(11.0, "AUTO->STOP", "image timeout 1.20s"); arb._log(11.5, "start_rejected", "teleop not off (status=2, onoff=True)")
        out = al.poll(arb)
        self.assertEqual(len(out), 2); self.assertEqual(al.n_jump, 0)
        self.assertIn("image timeout", out[0]); self.assertIn("teleop not off", out[1])

    def test_real_arbiter_jump_produces_banner(self):
        """실제 Arbiter 가 낸 jump STOP 문구를 그대로 읽는지 (문구가 바뀌면 깨지도록)."""
        from hgdagger.arbiter import Arbiter
        from hgdagger.ros_adapter import EventAlerts
        arb = Arbiter(ArbiterConfig(require_teleop=False)); al = EventAlerts(bell=False)
        q = np.zeros(9)
        arb.on_image(0.0); arb.on_joint_state(q, 0.0); arb.request_start(0.0); arb.pre_tick(0.0)
        a = np.zeros(9); a[3] = math.radians(-40)
        arb.post_tick(0.0, a)
        self.assertIs(arb.mode, Mode.STOP)
        self.assertIn("r_el_p", "\n".join(al.poll(arb))); self.assertEqual(al.n_jump, 1)
