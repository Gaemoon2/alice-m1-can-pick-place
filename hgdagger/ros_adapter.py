"""실기 ROS 어댑터의 핵심 (rclpy 없음 → 데스크톱에서 테스트). ROS 연결은 `ros_node.py`.

    core = AdapterCore(policy_fn, meta, log, live=False)          # live=False(dry-run) 이면 publish 를 절대 부르지 않는다
    ROS 콜백 → core.on_onoff / on_status / on_image / on_joint_state / on_command_seen / on_record
    30 Hz 타이머 → core.tick(now) → 발행한 메시지 목록 (dry-run 은 항상 [])

명령은 Arbiter 가 AUTO 일 때만, Command(11)(deg, 정책 밖 관절 NaN) + Command(9)([l, r] rad)로 나간다.
시각은 전부 Orin 수신 시각(time.time()). 로봇 header stamp 는 쓰지 않는다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import joint_map as jm
from .arbiter import ArbiterConfig, Mode
from .loop import HGDaggerLoop

CMD_TOPIC = "/aeirobot/alice_mobile/command"
STATE_GRIP_CLIP = (0.0, 1.0)   # Data Studio 가 state 그리퍼를 0~1로 잘라 기록함 → 학습 입력과 같게


@dataclass
class PolicyMeta:
    joint_names: tuple
    chunk: int
    image_hw: tuple
    fps: float
    grip: jm.GripperConvention
    grip_name: str
    step: int | None = None
    source: str = ""
    image_input: str = "rgb"     # "rgb" = 카메라 원본 그대로. "sam_mask" = 마스킹 영상으로 학습(노드에 마스킹 모듈 없음 → live 금지)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        names = tuple(d["joint_names"])
        if names != jm.POLICY_JOINTS:
            raise ValueError(f"policy joints {names} != {jm.POLICY_JOINTS}")
        g = d["grip_convention"]
        conv = {"1204": jm.GRIP_1204, "1127": jm.GRIP_1127}[g]
        return cls(names, int(d["chunk"]), tuple(d["image_hw"]), float(d["fps"]), conv, g, d.get("step"), str(path),
                   str(d.get("input", "rgb")))


def js_to_q9(names, positions, grip_clip=STATE_GRIP_CLIP):
    """/joint_states → 정책 state 9차원(rad, float32). 필요한 관절이 없으면 None."""
    idx = {n: i for i, n in enumerate(names)}
    if any(n not in idx for n in jm.POLICY_JOINTS):
        return None
    q = np.asarray([positions[idx[n]] for n in jm.POLICY_JOINTS], dtype=np.float32)
    if grip_clip is not None:
        q[jm.GRIP_IDX] = min(max(q[jm.GRIP_IDX], grip_clip[0]), grip_clip[1])
    return q


def decode_jpeg(data, hw=None):
    """CompressedImage.data → RGB uint8 (H,W,3). 크기가 hw 와 다르면 None (리사이즈 안 함: 학습과 같게)."""
    import cv2
    bgr = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    if hw is not None and bgr.shape[:2] != tuple(hw):
        return None
    return np.ascontiguousarray(bgr[..., ::-1])


def command_values(a9, grip: jm.GripperConvention, nan_others=True, hold_deg=None):
    """정책 9차원 → (Command(11) 19개 deg, Command(9) [l, r] rad)."""
    c11 = jm.policy_to_cmd11(a9, hold_deg=hold_deg, nan_others=nan_others)
    c9 = jm.policy_to_cmd9(a9, grip)
    assert len(c11) == 19 and len(c9) == 2 and all(math.isfinite(x) for x in c9)
    return c11, c9


def recording_from_status(d) -> bool:
    """Data Studio `/api/collection/status` 응답 → 녹화 중 여부."""
    return bool(isinstance(d, dict) and d.get("available") and d.get("recording") and not d.get("error"))


@dataclass
class Published:
    command: int
    style: int
    value: list


@dataclass
class AdapterCore:
    policy_fn: object                 # (rgb uint8 HxWx3, q9 float32) -> (chunk, 9) rad
    meta: PolicyMeta
    log: object = None
    live: bool = False                # False = dry-run: 아무것도 발행하지 않음
    publish: object = None            # (Published) -> None, live 일 때만 호출
    cfg: ArbiterConfig = field(default_factory=lambda: ArbiterConfig(require_human_off_signal=False))
    rec_timeout: float = 3.0          # Data Studio 상태가 이보다 오래되면 녹화 아님으로 본다
    teleop_log_every: int = 4         # HUMAN 중 토픽에서 본 텔레옵 명령은 n개 중 1개만 기록
    nan_others: bool = True
    limits: "SafetyLimits | None" = None   # 발행 직전 관절 한계 자르기 (None = safety_limits_1204.json 의 hard)
    prestart: object = None           # prestart.PrestartConfig 면 s 세 번(이동→점검→새 시작). None = 예전(s 바로 시작)
    base: object = None               # prestart.BasePose (None = base_pose_1211.json)
    # 12/11 토크 감시: AUTO·베이스 자세 이동 중 |effort(torque_joint)| > torque_limit 가 torque_ticks 주기 연속이면
    # ① 현재 측정 자세를 목표로 hold_ticks 주기 발행(마지막 목표가 책상 안쪽이어도 모터가 계속 밀지 않게) ② STOP.
    # 기준: 12/4 live 228 s 팔꿈치 |eff| 최대 19.1(p99 8.6), 12/11 box120k 접촉 전 최대 9.2, 책상 눌림 35.6. 0 = 끔
    torque_limit: float = 20.0
    torque_joint: str = "r_el_p"
    torque_ticks: int = 3
    hold_ticks: int = 10
    sam: object = None                # sam_input.SamInput: meta input "sam_mask" 모델이면 정책 영상을 마스크로 (실행 단계에서만)
    on_policy_image: object = None    # (rgb, t, info, rgb_raw) -> None : 마스커를 거친 정책 입력 영상 저장용 (노드)
    sam_async: bool = False           # True: 마스커를 별도 스레드(SamWorker)로, 지연만큼 chunk 앞부분 버림 (12/11)
    sam_sync_worker: bool = False     # 테스트용: 스레드 없이 즉시 처리
    sam_on_result: object = None      # (rgb, cap_t, info) -> None : 마스커 스레드에서 마스크마다 (화면용 토픽 발행)
    view_cb: object = None            # (rgb, cap_t, info) -> None : 점검(②) 검출 결과 화면용 (prestart 가 부름)
    sam_ens_reset: str = "off"        # 12/11: 실행 중 화면이 바뀔 때 앙상블 비우기. off | base(마스크 켜짐) | all(+잡기: 마스크 꺼짐)

    def __post_init__(self):
        if self.limits is None:
            self.limits = SafetyLimits.load()
        self.n_clipped = 0
        if self.live and self.publish is None:
            raise ValueError("live 모드에는 publish 함수가 필요")
        self._rec = (False, None)     # (recording, 수신 시각)
        self.now = 0.0
        self.loop = self._new_loop()
        self.arb = self.loop.arb
        self.q9 = None
        self.t_js = None
        self.torso = {}               # /joint_states 의 머리·허리 pitch (rad, 베이스 자세 이동용)
        self.n_fresh = 0
        self.seq = None
        if self.prestart is not None:
            from .prestart import Prestart
            self.seq = Prestart(self, self.base, self.prestart)
        self.img_bytes, self.img_t, self.rgb, self.rgb_t = None, None, None, None
        self.bad_images = 0
        self.n_published = 0
        self.state19 = None           # 마스커용 observation.state 19개
        self.img_cap = None           # 최근 영상 촬영 시각 (header stamp, Orin 시계. 수신 시각과 0.5 s 넘게 다르면 수신 시각)
        self.q_img = None             # 비동기 마스크 영상을 찍은 순간의 관절 (정책 입력)
        self._sam_sub_t = None
        self.sam_worker = None
        if self.sam is not None and self.sam_async:
            from .sam_input import SamWorker
            self.sam_worker = SamWorker(self.sam, lambda d: decode_jpeg(d, self.meta.image_hw), sync=self.sam_sync_worker,
                                        on_result=self.sam_on_result)
        self.sam_frames = 0
        self.eff = None               # |effort(torque_joint)|, 최근 /joint_states
        self.t_eff = None
        self._over = 0
        self._hold = None             # (a9, 남은 주기) 토크 정지 뒤 현재 자세 유지 명령
        self.n_torque_trips = 0
        self._seen = {9: 0, 11: 0}    # 명령 종류별 (하나로 세면 11/9 가 번갈아 올 때 한쪽만 기록됨)

    # ------------------------------------------------------------ ROS 콜백
    def on_onoff(self, v: bool, t: float):
        self.arb.on_onoff(bool(v), t)
        self.log and self.log.write(t, "onoff", d=bool(v), human=None)

    def on_status(self, v: int, t: float):
        self.arb.on_status(int(v), t)
        self.log and self.log.write(t, "status", d=int(v))

    def on_image(self, data, t: float, stamp: float | None = None):
        self.img_cap = stamp if (stamp is not None and abs(t - stamp) < 0.5) else t
        self.img_bytes, self.img_t = data, t          # 디코드는 tick 에서 (최신 것만)

    def on_joint_state(self, names, positions, t: float, effort=None):
        q = js_to_q9(names, positions)
        if effort is not None and len(effort) == len(names) and self.torque_joint in names:
            v = float(effort[list(names).index(self.torque_joint)])
            if math.isfinite(v):
                self.eff, self.t_eff = abs(v), t
        if q is not None:
            self.q9, self.t_js = q, t
            self.arb.on_joint_state(q.astype(np.float64), t)
            from .sam_input import js_to_state19
            s19 = js_to_state19(names, positions)       # 양팔·허리 전체 (마스커·모션 재생용)
            if s19 is not None:
                self.state19 = s19
            for n, v in zip(names, positions):
                if n in ("head_p", "head_y", "waist_upper_pitch", "waist_lower_pitch"):
                    self.torso[n] = float(v)

    def _new_loop(self):
        return HGDaggerLoop(self.policy_fn, self.meta.chunk, self.log, teleop=None, cfg=self.cfg,
                            recording_ok=lambda: self.recording_ok(self.now), grip=self.meta.grip)

    def fresh_loop(self, now: float, force_base: bool = True):
        """노드를 새로 켠 것처럼: Arbiter·앙상블 버퍼·last_cmd 를 새로 만들고 최근 관측(텔레옵 상태·영상·관절 시각)만 넘긴다.
        사이드 로그 frame 번호는 이어간다(정렬·분할이 시각 기준이라 영향 없음)."""
        old, frame = self.arb, self.loop.frame
        self.loop = self._new_loop()
        self.loop.frame = frame
        self.loop.last_img_t = None
        arb = self.arb = self.loop.arb
        for k in ("last_status", "t_status", "last_onoff", "t_onoff", "t_human_off", "t_img", "t_js", "q_meas"):
            setattr(arb, k, getattr(old, k))
        arb.n_events = old.n_events                 # EventAlerts 누적 카운터와 맞춤
        if self.sam is not None:
            if self.sam_worker is not None:
                self.loop.latency_comp = True        # 새 영상일 때만 추론 + 지연만큼 chunk 앞부분 버림
            self.sam_restart(now, "run", force_base=force_base)
        self.n_fresh += 1
        self.log and self.log.write(now, "fresh_loop", n=self.n_fresh, frame=frame)

    def on_record(self, topic: str, v: bool, t: float):
        self.log and self.log.write(t, "rec", topic=topic, d=bool(v))

    def on_recording_status(self, d, t: float):
        self._rec = (recording_from_status(d), t)

    def on_command_seen(self, command: int, value, t: float):
        """명령 토픽에서 본 메시지. AUTO 가 아닐 때 = 벤더 텔레옵(일부만 기록)."""
        if command not in (9, 11) or self.arb.mode is Mode.AUTO:
            return
        if self.seq is not None and self.seq.phase.value in ("HOMING", "PUSH"):
            return                                   # 우리 이동·모션 명령
        self._seen[command] += 1
        if self.log and self._seen[command] % self.teleop_log_every == 0:
            self.log.write(t, f"c{command}", v=list(value), src="teleop")

    def recording_ok(self, now: float) -> bool:
        rec, t = self._rec
        return rec and t is not None and now - t <= self.rec_timeout

    def request_start(self, t: float):
        if self.seq is not None:
            self.seq.on_s(t)
        else:
            self.arb.request_start(t)

    def request_push(self, k: int, t: float):
        if self.seq is not None:
            self.seq.on_push(int(k), t)

    def request_resume(self, t: float):
        if self.seq is not None:
            self.seq.on_r(t)
        else:
            self.arb.request_start(t)

    def request_stop(self, t: float, reason="manual"):
        if self.seq is not None:
            self.seq.on_x(t, reason)
        self.arb.request_stop(t, reason)
        self.log and self.log.flush_events(self.arb)

    def _tick_sam_async(self, now: float):
        """새 카메라 프레임은 마스커 스레드에 맡기고(최신 것만), 끝난 마스크 영상이 있으면 정책 입력으로 바꾼다."""
        w = self.sam_worker
        if self.img_bytes is not None and self.img_t != self._sam_sub_t and self.state19 is not None and self.q9 is not None:
            w.submit(self.img_bytes, self.img_cap if self.img_cap is not None else self.img_t, self.state19, self.q9)
            self._sam_sub_t = self.img_t
        r = w.take()
        if r is None:
            return
        out, cap_t, q9_img, info, raw = r
        self.rgb, self.rgb_t, self.q_img = out, cap_t, q9_img.astype(np.float32)
        self.sam_frames += 1
        self.sam.last = info
        self.log and self.log.write(now, "sam", img_t=cap_t, age=round(now - cap_t, 4), mt=info.get("t"),
                                    n_in=w.n_in, n_drop=w.n_drop,
                                    **{k: info.get(k) for k in ("phase", "event", "masked", "dent", "ms", "wall_ms", "d", "grip", "grow_clip")},
                                    **({"select": info["select"]} if info.get("select") else {}))
        if self.on_policy_image is not None:
            self.on_policy_image(out, now, info, raw)
        self._ens_reset_on_event(now, info)

    def _ens_reset_on_event(self, now: float, info: dict):
        """실행(AUTO) 중 마스커 이벤트로 정책 입력 화면이 바뀌면 예전 화면에서 뽑은 chunk 를 버린다 (--sam-ens-reset).
        base = 원본→마스크(다음 캔 고름, 마스크가 실제로 나온 경우만), all = + grasp(마스크→원본). 바로 다음 추론 chunk 만 쓰게 된다."""
        if self.sam_ens_reset == "off" or self.arb.mode is not Mode.AUTO:
            return
        ev = str(info.get("event") or "")
        hit = (ev.startswith("base") and info.get("masked")) or (self.sam_ens_reset == "all" and ev.startswith("grasp"))
        if not hit:
            return
        age = self.now - self.rgb_t if (getattr(self, "now", None) is not None and self.rgb_t is not None) else 0.0
        if age > self.arb.cfg.img_stale:          # 이 마스크로는 추론 못 함 → 비우면 계획이 없어짐. 비우지 않는다
            self.log and self.log.write(now, "ens_reset_skip", why=ev[:60], age=round(age, 3))
            return
        n = len(self.loop.ens.buf)
        self.loop.ens.reset()
        self.n_ens_reset = getattr(self, "n_ens_reset", 0) + 1
        self.log and self.log.write(now, "ens_reset", why=ev[:60], dropped=n)

    def sam_restart(self, now: float, why: str, force_base: bool = True):
        """마스커 초기화 (+ force_base: 첫 프레임을 베이스로 — ②·③ s 시작. r 재개는 False: 그 자리·캔을 든 채일 수 있음).
        그 전 프레임·결과·정책 입력 관절은 버린다."""
        if self.sam_worker is not None:
            self.sam_worker.request_reset(force_base=force_base)
        else:
            self.sam.reset(force_base=force_base)
        self.sam.n_masked = 0
        self.sam.last = {}
        self.sam.last_base = None
        self.q_img = None
        self._sam_sub_t = None
        self.log and self.log.write(now, "sam_reset", why=why, async_=self.sam_worker is not None, force_base=force_base)

    def close(self):
        if self.sam_worker is not None:
            self.sam_worker.stop()

    def _sam_active(self) -> bool:
        """마스커는 점검(②)·실행(③) 단계에서만 돈다. 둘 다 시작할 때 초기화 + 첫 프레임 베이스(sam_restart)."""
        if self.sam is None:
            return False
        return self.seq is not None and self.seq.phase.value in ("CHECK", "RUN")

    # ------------------------------------------------------------ 토크 감시
    def _torque_check(self, now: float):
        moving = self.arb.mode is Mode.AUTO or (self.seq is not None and self.seq.phase.value in ("HOMING", "PUSH"))
        if self.torque_limit <= 0 or not moving or self.eff is None or self.t_eff is None or now - self.t_eff > 0.2:
            self._over = 0
            return
        self._over = self._over + 1 if self.eff > self.torque_limit else 0
        if self._over < self.torque_ticks or self.q9 is None:
            return
        reason = f"torque {self.torque_joint} {self.eff:.1f} > {self.torque_limit:.0f} ({self._over}주기)"
        hold = np.asarray(self.q9, np.float32).copy()          # 측정 자세 그대로 (그리퍼도 지금 값 → 닫던 중이면 멈춤)
        self._hold = [hold, self.hold_ticks]
        self.n_torque_trips += 1
        self._over = 0
        self.log and self.log.write(now, "torque_trip", joint=self.torque_joint, eff=self.eff, limit=self.torque_limit,
                                    mode=self.arb.mode.value, phase=None if self.seq is None else self.seq.phase.value, hold=hold)
        if self.seq is not None:
            self.seq.on_x(now, reason)
        self.arb.request_stop(now, reason)

    def _hold_msgs(self, now: float):
        if self._hold is None or self.arb.mode is Mode.AUTO:
            self._hold = None
            return None
        a, n = self._hold
        self._hold = None if n <= 1 else [a, n - 1]
        a, _ = self.limits.clip(a)
        c11, c9 = command_values(a, self.meta.grip, nan_others=self.nan_others)
        self.log and self.log.write(now, "c11", v=c11, src="hold")
        self.log and self.log.write(now, "c9", v=c9, src="hold")
        return [Published(11, 1, c11), Published(9, 0, c9)]

    # ------------------------------------------------------------ 주기
    def tick(self, now: float) -> list[Published]:
        self.now = now
        self._torque_check(now)
        if self.sam_worker is not None and self._sam_active():
            self._tick_sam_async(now)
        elif self.img_bytes is not None and self.img_t != self.rgb_t:
            rgb = decode_jpeg(self.img_bytes, self.meta.image_hw)
            if rgb is None:
                self.bad_images += 1
            else:
                if self._sam_active() and self.state19 is not None:
                    rgb_raw = rgb
                    rgb, info = self.sam.step(rgb, self.state19, now)
                    self.sam_frames += 1
                    self.log and self.log.write(now, "sam", img_t=self.img_t, mt=info.get("t"), **{k: info.get(k) for k in
                                                ("phase", "event", "masked", "dent", "ms", "wall_ms", "d", "grip", "grow_clip")},
                                                **({"select": info["select"]} if info.get("select") else {}))
                    if self.on_policy_image is not None:
                        self.on_policy_image(rgb, now, info, rgb_raw)
                    self._ens_reset_on_event(now, info)
                self.rgb, self.rgb_t = rgb, self.img_t
        if self.q9 is None:
            self.arb.pre_tick(now)                     # 관절 없음 → 타임아웃 처리만 (STOP 유지)
            self.log and self.log.flush_events(self.arb)
            if self.seq is not None:
                self.seq.tick(now)
            return []
        cmd_before = self.loop.frame
        qp = self.q_img if (self.sam_worker is not None and self._sam_active()) else None
        a = self.loop.step(now, self.rgb, self.q9, self.rgb_t, q_policy=qp)
        assert self.loop.frame == cmd_before + 1
        hold = self._hold_msgs(now)
        if hold is not None:
            if self.seq is not None:
                self.seq.tick(now)
            if not self.live:
                return []
            for m in hold:
                self.publish(m)
            return hold
        if self.seq is not None:
            home = self.seq.tick(now)                  # 이동·점검 단계 (Arbiter 는 STOP 이라 위에서 발행 없음)
            if home is not None and self.arb.mode is not Mode.AUTO:
                c11, c9 = home
                src = "push" if self.seq.phase.value == "PUSH" else "home"
                self.log and self.log.write(now, "c11", v=c11, src=src)
                self.log and self.log.write(now, "c9", v=c9, src=src)
                msgs = [Published(11, 1, c11), Published(9, 0, c9)]
                if not self.live:
                    return []
                for m in msgs:
                    self.publish(m)
                return msgs
        if a is None or self.arb.mode is not Mode.AUTO:
            return []
        a, clipped = self.limits.clip(a)               # 관절 한계(joint_limit.yaml, 그리퍼 0~0.7) 안으로
        if clipped.any():
            self.n_clipped += 1
            self.log and self.log.write(now, "clip", joints=[j for j, c in zip(jm.POLICY_JOINTS, clipped) if c])
        c11, c9 = command_values(a, self.meta.grip, nan_others=self.nan_others)
        msgs = [Published(11, 1, c11), Published(9, 0, c9)]
        if not self.live:
            return []
        for m in msgs:
            self.publish(m)
        self.n_published += 1
        return msgs


# ---------------------------------------------------------------------------------------------- 추론 모니터
SAFETY_LIMITS = Path(__file__).with_name("safety_limits_1204.json")


@dataclass
class SafetyLimits:
    hard_lo: np.ndarray
    hard_hi: np.ndarray
    train_lo: np.ndarray
    train_hi: np.ndarray
    jump: np.ndarray            # 현재 측정값에서 chunk 첫 스텝까지 이보다 크면 튐 (Arbiter stop_step 과 같은 값)
    step: np.ndarray            # chunk 안 인접 스텝 차가 이보다 크면 '빠름' (Arbiter max_step, 실제로는 제한됨)
    tol: np.ndarray = field(default_factory=lambda: np.r_[np.full(7, math.radians(0.5)), 0.01, math.radians(0.5)])

    @classmethod
    def load(cls, path=SAFETY_LIMITS, cfg: ArbiterConfig | None = None):
        d = json.loads(Path(path).read_text())["joints"]
        g = lambda k, i: np.asarray([d[j][k][i] for j in jm.POLICY_JOINTS])
        cfg = cfg or ArbiterConfig()
        return cls(g("hard", 0), g("hard", 1), g("train", 0), g("train", 1), np.asarray(cfg.stop_step), np.asarray(cfg.max_step))

    def clip(self, a9):
        """발행 직전 9차원을 관절 한계 안으로. (잘린 값, 관절별 잘림 여부)"""
        a = np.asarray(a9, float)
        c = np.clip(a, self.hard_lo, self.hard_hi)
        return c.astype(np.float32), c != a

    def check(self, chunk, q):
        """chunk (n,9) rad, q (9,) 측정값 → 관절별 플래그 (bool 배열) dict.
        hard = 한계를 tol 넘게 벗어남(이상), clip = tol 이내로 살짝 넘음(발행 때 잘려서 나감, 학습 데이터가 한계에 붙어 있어 정상)."""
        c = np.asarray(chunk, float)
        tol = self.tol
        over = np.maximum(self.hard_lo - c, c - self.hard_hi).max(0)
        return dict(hard=over > tol, clip=(over > 0) & (over <= tol),
                    train=(c < self.train_lo).any(0) | (c > self.train_hi).any(0),
                    jump=np.abs(c[0] - q) > self.jump,
                    fast=(np.abs(np.diff(c, axis=0)) > self.step).any(0),
                    finite=bool(np.isfinite(c).all()))


@dataclass
class InferMonitor:
    """텔레옵·상태 머신 없이 실시간 영상·관절로 추론만 하고 값을 검사한다. 명령은 만들지도 보내지도 않는다."""
    policy_fn: object
    meta: PolicyMeta
    log: object = None
    limits: SafetyLimits = field(default_factory=SafetyLimits.load)
    img_stale: float = 0.3
    full_chunk_every: int = 30

    def __post_init__(self):
        self.q9, self.t_js = None, None
        self.img_bytes, self.img_t, self.rgb, self.rgb_t = None, None, None, None
        self.bad_images = self.n = self.skipped = 0
        self.window = []          # 최근 결과 (출력 주기마다 비움)

    def on_image(self, data, t):
        self.img_bytes, self.img_t = data, t

    def on_joint_state(self, names, positions, t):
        q = js_to_q9(names, positions)
        if q is not None:
            self.q9, self.t_js = q, t

    def tick(self, now):
        import time as _time
        if self.img_bytes is not None and self.img_t != self.rgb_t:
            rgb = decode_jpeg(self.img_bytes, self.meta.image_hw)
            if rgb is None:
                self.bad_images += 1
            else:
                self.rgb, self.rgb_t = rgb, self.img_t
        age = math.inf if self.rgb_t is None else now - self.rgb_t
        if self.q9 is None or self.rgb is None or age > self.img_stale or now - self.t_js > 0.2:
            self.skipped += 1
            return None
        s = _time.perf_counter()
        chunk = np.asarray(self.policy_fn(self.rgb, self.q9), np.float64)
        ms = (_time.perf_counter() - s) * 1e3
        f = self.limits.check(chunk, self.q9)
        r = dict(t=now, q=self.q9.astype(float), a0=chunk[0], lo=chunk.min(0), hi=chunk.max(0), infer_ms=ms, img_age=age, **f)
        self.window.append(r)
        if self.log:
            extra = dict(chunk=chunk) if self.n % self.full_chunk_every == 0 else {}
            self.log.write(now, "infer", q=r["q"], a0=chunk[0], lo=r["lo"], hi=r["hi"], infer_ms=round(ms, 2),
                           img_age=round(age, 3), hard=f["hard"].tolist(), clip=f["clip"].tolist(), train=f["train"].tolist(),
                           jump=f["jump"].tolist(), fast=f["fast"].tolist(), finite=f["finite"], **extra)
        self.n += 1
        return r

    def summary(self):
        """최근 결과 요약 (출력용) 후 창 비움."""
        W, self.window = self.window, []
        if not W:
            return None
        A = lambda k: np.asarray([w[k] for w in W])
        out = dict(n=len(W), infer_p50=float(np.median(A("infer_ms"))), infer_max=float(A("infer_ms").max()),
                   img_age_max=float(A("img_age").max()), q=W[-1]["q"], a0=W[-1]["a0"],
                   dev_max=np.abs(A("a0") - A("q")).max(0), lo=A("lo").min(0), hi=A("hi").max(0),
                   hard=A("hard").any(0), clip=A("clip").any(0), train=A("train").any(0), jump=A("jump").any(0), fast=A("fast").any(0),
                   finite=bool(all(w["finite"] for w in W)))
        out["ok"] = out["finite"] and not (out["hard"].any() or out["jump"].any())
        return out


def format_summary(s, bad_images=0, skipped=0):
    """InferMonitor.summary → 터미널 표 (팔·허리 deg, 그리퍼 rad)."""
    if s is None:
        return f"추론 없음 (영상·관절 대기, 건너뜀 {skipped})"
    conv = lambda j, v: (f"{v:7.3f}" if j == "r_gripper" else f"{math.degrees(v):7.1f}")
    st = "OK" if s["ok"] else "!! 주의"
    lines = [f"[{st}] 추론 {s['n']}회/s  infer p50 {s['infer_p50']:.1f} ms max {s['infer_max']:.1f}  영상 지연 max {s['img_age_max'] * 1e3:.0f} ms"
             f"  깨진영상 {bad_images}  (발행 없음: 모니터 전용)",
             f"{'joint':10s}{'현재q':>8s}{'a[0]':>8s}{'|a0-q|max':>10s}{'chunk min':>10s}{'chunk max':>10s}  flags"]
    for i, j in enumerate(jm.POLICY_JOINTS):
        fl = " ".join(n for n in ("hard", "jump", "clip", "train", "fast") if s[n][i])
        lines.append(f"{j:10s}{conv(j, s['q'][i]):>8s}{conv(j, s['a0'][i]):>8s}{conv(j, s['dev_max'][i]):>10s}"
                     f"{conv(j, s['lo'][i]):>10s}{conv(j, s['hi'][i]):>10s}  {fl}")
    lines.append("단위: 팔·허리 deg, 그리퍼 rad | hard=관절 한계를 0.5°(그리퍼 0.01) 넘게 벗어남  clip=그 이내로 살짝 넘음(발행 때 잘림)  jump=현재값에서 30° 넘게 튐  train=학습 범위(±5°) 밖  fast=스텝당 4° 초과(실제론 제한됨)")
    return "\n".join(lines)


# ---------------------------------------------------------------- STOP 알림 (12/9: '정책 튐' STOP 을 실기 화면에서 바로 알 수 있게)
import re  # noqa: E402

_JUMP_RE = re.compile(r"policy jump idx \[([^\]]*)\] \[([^\]]*)\]")


def parse_jump(detail: str):
    """'policy jump idx [3] [-0.633]' → [(관절 이름, rad)]. 아니면 None."""
    m = _JUMP_RE.search(detail or "")
    if not m:
        return None
    idx = [int(x) for x in m.group(1).split(",") if x.strip()]
    d = [float(x) for x in m.group(2).split(",") if x.strip()]
    return [(jm.POLICY_JOINTS[i], v) for i, v in zip(idx, d)]


def _clock(t: float) -> str:
    """Orin 시각(epoch s)이면 HH:MM:SS.s, 작은 값(sim·시험)이면 초 그대로."""
    if t > 1e9:
        import time as _time
        return _time.strftime("%H:%M:%S", _time.localtime(t)) + f".{int((t % 1) * 10)}"
    return f"{t:.2f}"


class EventAlerts:
    """Arbiter 이벤트를 주기마다 읽어 사람에게 보일 줄로 바꾼다. 상태 전환은 한 줄, '정책 튐' STOP 은 눈에 띄는 경고.

    resume_window: AUTO 진입 후 이 시간(s) 안의 튐은 '재개 직후'로 표시. repeat_window: 직전 튐 STOP 뒤
    이 시간 안에 또 튐 STOP 이면 같은 자세에서 다시 시작한 것으로 보고 반복 횟수와 대처를 강조한다.
    """

    def __init__(self, resume_window=1.0, repeat_window=10.0, bell=True):
        self.seen = 0
        self.n_jump = 0
        self.repeat = 0
        self.last_jump_t = None
        self.resume_window, self.repeat_window, self.bell = resume_window, repeat_window, bell

    def poll(self, arb) -> list[str]:
        out = []
        new = arb.n_events - self.seen              # events 는 deque(maxlen) 라 누적 카운터로 새 것만
        evs = list(arb.events)[-min(new, len(arb.events)):] if new > 0 else []
        self.seen = arb.n_events
        for e in evs:
            if e.kind.endswith("->STOP") and (e.detail or "").startswith("torque"):
                bar = "!" * 60
                out += [("\a" if self.bell else "") + bar, f"!! [{_clock(e.t)}] STOP: 토크 초과 — {e.detail}",
                        "!!   현재 측정 자세를 목표로 잠깐 보낸 뒤 발행 중단 (책상·물체에 눌림 가능성)",
                        "!! 대처: 주변 확인 → s(베이스 자세부터) 또는 텔레옵으로 빼낸 뒤 시작", bar]
                continue
            jump = parse_jump(e.detail) if e.kind.endswith("->STOP") else None
            if jump is None:
                if "->" in e.kind or e.kind == "start_rejected":
                    out.append(f"[{_clock(e.t)}] {e.kind} {e.detail}".rstrip())
                continue
            self.n_jump += 1
            self.repeat = self.repeat + 1 if (self.last_jump_t is not None and e.t - self.last_jump_t < self.repeat_window) else 1
            self.last_jump_t = e.t
            since = e.t - arb.t_auto if arb.t_auto is not None else float("nan")
            lim = math.degrees(arb.cfg.stop_step[0])
            bar = "!" * 60
            out += [("\a" if self.bell else "") + bar,
                    f"!! [{_clock(e.t)}] STOP: 정책 튐 (policy jump) — 이번 실행 {self.n_jump}번째"
                    + (f", 같은 자세 반복 {self.repeat}회" if self.repeat > 1 else ""),
                    *[f"!!   {j:8s} {math.degrees(v) if j != 'r_gripper' else v:+7.1f}"
                      f"{'°' if j != 'r_gripper' else ' (그리퍼)'}  (마지막 명령 대비, 한도 {lim:.0f}°)" for j, v in jump],
                    f"!!   AUTO 진입 후 {since:.2f} s" + ("  ← 재개 직후 (사람이 옮긴 자세가 학습 분포 밖일 가능성)" if since < self.resume_window else ""),
                    "!! 대처: Y on → 손을 베이스 자세·캔 근처로 → Y off → r (그 자리 재개; s 는 베이스 자세로 이동 — 캔 들고 있으면 놓침)"
                    + ("  (같은 자세에서 r 만 누르면 또 STOP)" if self.repeat > 1 or since < self.resume_window else ""),
                    bar]
        return out
