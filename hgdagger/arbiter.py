"""HG-DAgger ACT 실행 루프의 상태 머신 (ROS·Isaac 무관). 

sim(`sim_m1/scripts/run_hgdagger_sim.py`)과 실기 루프가 같은 코드를 쓴다. 시각은 호출자가 넘긴다
(sim = sim 시각, 실기 = 데스크톱 수신 시각; 로봇 header stamp는 약 7 s 빨라서 쓰지 않는다).

루프 한 주기 사용법:
    arb.on_status(v, t) / arb.on_onoff(v, t, human=...) / arb.on_image(t) / arb.on_joint_state(q9, t)   # 이벤트 들어올 때
    plan = arb.pre_tick(now)            # 상태 전환, 이번 주기에 추론할지·버퍼를 비울지
    if plan.reset_buffer: ens.reset()
    if plan.infer: ens.add(policy(obs))  # AUTO: 명령용, HUMAN: shadow
    out = arb.post_tick(now, ens.current() if plan.mode is AUTO else None)
    if out.action is not None: publish(out.action)
"""
from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


class Mode(str, enum.Enum):
    AUTO = "AUTO"
    HUMAN = "HUMAN"
    STOP = "STOP"


@dataclass
class ArbiterConfig:
    control_hz: float = 30.0
    status_timeout: float = 0.5     # /aeirobot/teleop/status(10 Hz) 미수신 → STOP
    img_stale: float = 0.3          # 넘으면 새 추론 안 함(기존 chunk 따라감)
    img_stop: float = 1.0           # 넘으면 STOP (12/4 A안)
    js_timeout: float = 0.2         # /joint_states 미수신 → STOP
    resume_wait: float = 0.5        # off 수신 후 AUTO 재개까지 대기
    human_off_window: float = 0.5   # "사람이 끔" 신호와 off 이벤트 사이 허용 시차
    require_human_off_signal: bool = True  # sim/API 끄기 = True. 실기 Y 버튼 = False (영상 감시로 대신)
    require_teleop: bool = True     # False = 텔레옵 없이 시험(status 미수신 허용). 사람 넘겨받기 없음 → 정지는 키보드·비상정지
    slow_start: float = 0.5         # AUTO 진입 후 변화량 절반 제한 시간
    # 주기당 변화량 상한 (rad/주기). 팔·허리 4°/주기 = 120°/s (벤더 IK 180°/s, AAM 250°/s보다 낮게), 그리퍼 0.2 rad/주기
    max_step: tuple = (math.radians(4.0),) * 7 + (0.2, math.radians(4.0))
    # 정책 출력이 마지막 명령에서 이만큼 넘게 튀면 이상으로 보고 STOP (rad)
    stop_step: tuple = (math.radians(30.0),) * 7 + (0.7, math.radians(30.0))
    # AUTO 진입 후 이 시간(s) 동안은 '정책 튐' STOP 대신 변화량 제한만 적용 (튐은 entry_grace_jump 로 기록).
    # 기본 0 = 끔(실기 노드). sim 은 run_hgdagger_sim.py --entry-grace (2026-12-09, 사람 개입 뒤 재개 튐 완화)
    entry_grace: float = 0.0


@dataclass
class TickPlan:
    mode: Mode
    infer: bool              # 이번 주기에 정책 추론 (AUTO: 명령용, HUMAN: shadow)
    reset_buffer: bool       # temporal ensembling 버퍼 비우기
    img_age: float


@dataclass
class TickOut:
    mode: Mode
    action: np.ndarray | None   # 발행할 9차원 (None = 발행 안 함)
    raw: np.ndarray | None      # 제한 전 정책 출력
    limited: bool = False
    reason: str = ""


@dataclass
class Event:
    t: float
    kind: str
    detail: str = ""


class Arbiter:
    def __init__(self, cfg: ArbiterConfig | None = None, recording_ok=lambda: True):
        self.cfg = cfg or ArbiterConfig()
        self.recording_ok = recording_ok
        self.mode = Mode.STOP
        self.stop_reason = "startup"
        self.events: deque[Event] = deque(maxlen=1000)
        self.n_events = 0          # 지금까지 쌓인 이벤트 수 (deque 가 넘쳐도 사이드 로그가 빠뜨리지 않게)
        self.last_status: int | None = None
        self.t_status: float | None = None
        self.last_onoff: bool | None = None
        self.t_onoff: float | None = None
        self.t_human_off: float | None = None
        self.t_off_pending: float | None = None   # HUMAN 중 off를 받은 시각 (resume_wait 대기)
        self.t_img: float | None = None
        self.t_js: float | None = None
        self.q_meas: np.ndarray | None = None
        self.last_sent: np.ndarray | None = None
        self.t_auto: float | None = None
        self._grace_logged = False
        self._enter_auto_now = False
        self._start_requested: float | None = None

    # ---------------------------------------------------------------- 입력
    def on_status(self, v: int, t: float):
        self.last_status, self.t_status = int(v), t

    def on_onoff(self, v: bool, t: float, human: bool | None = None):
        """human=True: 사람이 끈다는 신호가 함께 옴(sim 가짜 텔레옵, API 스크립트)."""
        v = bool(v)
        if human:
            self.t_human_off = t
        if v == self.last_onoff:
            return
        self.last_onoff, self.t_onoff = v, t
        self._log(t, "onoff", str(v))
        if not v and self.mode is Mode.HUMAN:
            self._classify_off(t)

    def on_human_off_signal(self, t: float):
        self.t_human_off = t

    def on_image(self, t: float):
        self.t_img = t

    def on_joint_state(self, q9, t: float):
        self.q_meas, self.t_js = np.asarray(q9, dtype=np.float64), t

    def request_start(self, t: float):
        """사람의 시작(재개) 명령. 다음 pre_tick에서 시작 점검 후 AUTO."""
        self._start_requested = t

    def request_stop(self, t: float, reason="manual"):
        self._stop(t, reason)

    # ---------------------------------------------------------------- 판정
    def teleop_on(self, now: float) -> bool:
        """status(2·3 = on)와 onoff 중 나중에 들어온 쪽을 따른다.
        실기에서 status=2 가 onoff=True 보다 0.14 s 먼저 온 사례가 있고, off 때는 onoff 직후에도 이전 status(3)가 최대 0.1 s 남는다."""
        st_fresh = self._fresh(self.t_status, now, self.cfg.status_timeout)
        if self.t_onoff is not None and (not st_fresh or self.t_onoff >= self.t_status):
            return bool(self.last_onoff)
        return st_fresh and self.last_status in (2, 3)

    def img_age(self, now: float) -> float:
        return math.inf if self.t_img is None else now - self.t_img

    def start_check(self, now: float) -> list[str]:
        c, fail = self.cfg, []
        if c.require_teleop:
            if self.teleop_on(now) or self.last_status not in (0, 1):
                fail.append(f"teleop not off (status={self.last_status}, onoff={self.last_onoff})")
            if not self._fresh(self.t_status, now, c.status_timeout):
                fail.append("status not received")
        elif self.teleop_on(now):
            fail.append("teleop on")
        if self.img_age(now) > c.img_stale:
            fail.append(f"image stale {self.img_age(now):.2f}s")
        if not self._fresh(self.t_js, now, c.js_timeout):
            fail.append("joint_states not received")
        if not self.recording_ok():
            fail.append("Data Studio not recording")
        return fail

    # ---------------------------------------------------------------- 주기
    def pre_tick(self, now: float) -> TickPlan:
        c = self.cfg
        reset = False
        if self.mode is not Mode.STOP:
            if c.require_teleop and not self._fresh(self.t_status, now, c.status_timeout):
                self._stop(now, "teleop status timeout")
            elif self.img_age(now) > c.img_stop:
                self._stop(now, f"image timeout {self.img_age(now):.2f}s")
            elif not self._fresh(self.t_js, now, c.js_timeout):
                self._stop(now, "joint_states timeout")
        if self.mode is Mode.AUTO and self.teleop_on(now):
            self._set(now, Mode.HUMAN, "teleop on")          # 같은 주기 안에서 발행 중단
        if self.mode is Mode.HUMAN and self.teleop_on(now):
            self.t_off_pending = None                         # 대기 중 다시 켜면 취소
        if self.mode is Mode.HUMAN and not self.teleop_on(now):
            if self.t_off_pending is None:                    # status로 먼저 off를 본 경우
                self._classify_off(now)
            if self.mode is Mode.HUMAN and now - self.t_off_pending >= c.resume_wait:
                reset = self._enter_auto(now, "teleop off")
        if self.mode is Mode.STOP and self._start_requested is not None:
            fail = self.start_check(now)
            self._start_requested = None
            if fail:
                self._log(now, "start_rejected", "; ".join(fail))
            else:
                reset = self._enter_auto(now, "start")
        fresh_img = self.img_age(now) <= c.img_stale
        if reset and not fresh_img:   # 새 chunk 없이 AUTO에 들어가지 않는다
            self._stop(now, f"image stale at AUTO entry {self.img_age(now):.2f}s")
            reset = False
        infer = self.mode in (Mode.AUTO, Mode.HUMAN) and fresh_img
        return TickPlan(self.mode, infer, reset, self.img_age(now))

    def post_tick(self, now: float, a_raw) -> TickOut:
        if self.mode is not Mode.AUTO:
            return TickOut(self.mode, None, None, reason=self.stop_reason if self.mode is Mode.STOP else "")
        if a_raw is None:
            self._stop(now, "no plan (chunk buffer empty)")
            return TickOut(self.mode, None, None, reason=self.stop_reason)
        a_raw = np.asarray(a_raw, dtype=np.float64)
        if not np.all(np.isfinite(a_raw)):
            self._stop(now, "policy output not finite")
            return TickOut(self.mode, None, a_raw, reason=self.stop_reason)
        ref = self.last_sent if self.last_sent is not None else self.q_meas
        d = a_raw - ref
        big = np.abs(d) > np.asarray(self.cfg.stop_step)
        if big.any():
            msg = f"policy jump idx {np.flatnonzero(big).tolist()} {np.round(d[big], 3).tolist()}"
            if now - self.t_auto < self.cfg.entry_grace:
                if not self._grace_logged:            # 진입마다 한 번만 기록
                    self._log(now, "entry_grace_jump", msg); self._grace_logged = True
            else:
                self._stop(now, msg)
                return TickOut(self.mode, None, a_raw, reason=self.stop_reason)
        lim = np.asarray(self.cfg.max_step) * (0.5 if now - self.t_auto < self.cfg.slow_start else 1.0)
        a = ref + np.clip(d, -lim, lim)
        self.last_sent = a
        return TickOut(self.mode, a.astype(np.float32), a_raw.astype(np.float32), limited=bool((np.abs(d) > lim).any()))

    # ---------------------------------------------------------------- 내부
    def _classify_off(self, t: float):
        """HUMAN 중 off: 사람이 끈 것인지(→ 대기 후 AUTO) 저절로 꺼진 것인지(→ STOP)."""
        c = self.cfg
        if c.require_human_off_signal and (self.t_human_off is None or abs(t - self.t_human_off) > c.human_off_window):
            self._stop(t, "teleop off without human signal")
            return
        if self.img_age(t) > c.img_stale:
            self._stop(t, f"teleop off while image stale {self.img_age(t):.2f}s")
            return
        self.t_off_pending = t

    def _enter_auto(self, now: float, why: str) -> bool:
        if self.q_meas is None:
            self._stop(now, "no joint_states")
            return False
        self.last_sent = self.q_meas.copy()   # 첫 명령은 현재 측정 관절에서 출발
        self.t_auto = now
        self._grace_logged = False
        self._set(now, Mode.AUTO, why)
        return True

    def _set(self, t: float, mode: Mode, why: str):
        if mode is not self.mode:
            self._log(t, f"{self.mode.value}->{mode.value}", why)
        self.mode = mode
        self.t_off_pending = None

    def _stop(self, t: float, reason: str):
        self.stop_reason = reason
        self._set(t, Mode.STOP, reason)

    def _log(self, t, kind, detail=""):
        self.events.append(Event(t, kind, detail))
        self.n_events += 1

    @staticmethod
    def _fresh(t_last, now, timeout) -> bool:
        return t_last is not None and now - t_last <= timeout


@dataclass
class AdaptiveWindowConfig:
    """파지·놓기 구간에서 앙상블 창을 줄이는 옵션 (2026-12-10, 기본 꺼짐 — sim 재생으로만 확인 중).

    평소에는 겹치는 묶음 전부(최대 chunk 개)를 섞는다. 아래 조건이면 최근 w_small 개 묶음만 섞는다.
      켜기: 최신 묶음의 앞 lookahead 스텝 안에서 그리퍼 예측이 열림·닫힘 중간값 grip_mid 를 넘어,
            지금 내보내는 그리퍼 값과 반대쪽으로 감 (= 정책이 '곧 잡는다/놓는다'고 예고).
            (12/10 첫 판은 '지금 값과 0.15 rad 차이'였는데, 캔을 든 채 0.1 rad 언저리로 흔들리는 약한 놓기 예측에도
            켜져 실행의 77~85% 동안 창이 작았다 → 중간값 넘나듦으로 바꿈)
      유지: 켜진 뒤 켜기 조건이 계속되거나, 내보내는 그리퍼 명령이 스텝당 grip_rate 이상 움직이는 동안 (켜지는 조건은 아님).
      끄기: 둘 다 아닌 상태가 hold 스텝 이어지면.
    줄일 때는 스텝당 ramp 개씩(50→10 이 약 0.33 s), 늘릴 때는 버린 옛 묶음을 다시 섞지 않고 새 묶음이
    쌓이는 만큼(스텝당 1개, 10→50 이 약 1.3 s) — 바뀌는 순간 명령이 튀거나 뒤로 가지 않게.
    근거: Bernoulli-Continuation(arXiv 2608.03483), Mixture of Horizons(2511.19433) — 접촉 구간에서 재계획을 자주.
    """
    w_small: int = 10
    lookahead: int = 15        # 30 Hz 에서 0.5 s
    grip_mid: float = 0.35     # rad, 1204 (0=잡음, 0.7=벌림)의 중간. 1127 단위(−0.7=벌림, −0.08=잡음)면 −0.39
    grip_rate: float = 0.01    # rad/스텝 (닫힘 동작은 스텝당 약 0.05–0.07)
    hold: int = 15
    ramp: int = 4
    grip_idx: int = 7          # joint_map.GRIP_IDX


class TemporalEnsembler:
    """ACT temporal ensembling (k=0.01, 오래된 예측일수록 가중치 큼 — ACT 원 구현과 같은 exp(-k·i), i=0 이 가장 오래됨).
    추론하지 않은 주기에도 이미 받은 chunk로 계속 행동을 낸다. 남은 예측이 없으면 None.
    adaptive 를 주면 파지·놓기 구간에서 최근 묶음만 섞는다 (AdaptiveWindowConfig). None = 원래 동작 그대로."""

    def __init__(self, chunk: int, k: float = 0.01, adaptive: AdaptiveWindowConfig | None = None):
        self.chunk, self.k, self.adaptive = chunk, k, adaptive
        self.t = 0
        self.buf: deque[tuple[int, np.ndarray]] = deque()
        self.window = chunk        # 지금 섞는 최대 묶음 수 (로그용)
        self.active = False        # 적응 창 켜짐 여부 (로그용)
        self._quiet = 0
        self._last_out = None
        self._floor = None         # 적응 창이 버린 묶음의 경계 시각 (복귀 때 다시 섞지 않게)

    def reset(self):
        self.buf.clear()
        self.window, self.active, self._quiet, self._last_out, self._floor = self.chunk, False, 0, None, None

    def add(self, chunk_actions, skip: int = 0):
        """skip = 이 chunk 의 첫 스텝이 몇 주기 전 시점인지 (영상 촬영~지금 지연, 12/11 SAM 비동기). 0 = 예전과 같음.
        skip 만큼 앞부분은 이미 지나간 시점이라 버려진다(현재 시점 이후 행동끼리만 섞임)."""
        a = np.asarray(chunk_actions, dtype=np.float64)
        assert a.shape[0] == self.chunk, a.shape
        skip = max(0, int(skip))
        if skip >= self.chunk:
            return False
        self.buf.append((self.t - skip, a))
        return True

    def _update_window(self):
        c = self.adaptive
        t0, a = self.buf[-1]
        s = self.t - t0
        future = a[s:s + c.lookahead, c.grip_idx]
        ref = self._last_out[c.grip_idx] if self._last_out is not None else a[s, c.grip_idx]
        side = ref >= c.grip_mid
        predicted = future.size > 0 and bool(np.any((future >= c.grip_mid) != side))
        moving = False
        if self.active and self._last_out is not None:
            # 이번 스텝 출력과 직전 출력의 그리퍼 변화 — 실제 명령이 움직이는 중인지 (유지 조건만)
            moving = abs(self._peek(self.window)[c.grip_idx] - self._last_out[c.grip_idx]) >= c.grip_rate
        if predicted or moving:
            self.active, self._quiet = True, 0
        elif self.active:
            self._quiet += 1
            if self._quiet >= c.hold:
                self.active = False
        if self.active:
            # 줄일 때만 스텝당 ramp 개씩. 이때 쓰인 가장 오래된 묶음 시각을 바닥으로 기억
            self.window = max(c.w_small, min(self.window - c.ramp, len(self.buf)))
            self._floor = self.buf[-min(self.window, len(self.buf))][0]
        elif self._floor is not None:
            # 복귀: 바닥보다 오래된(이미 버린) 묶음은 다시 섞지 않는다 → 새 묶음이 쌓이며 창이 스텝당 1씩 자연히 커짐
            if self.buf[0][0] >= self._floor:
                self._floor = None
        n_new = len(self.buf) if self._floor is None else sum(t0 >= self._floor for t0, _ in self.buf)
        if not self.active:
            self.window = n_new

    def _peek(self, window: int):
        items = list(self.buf)[-window:]
        cand = [a[self.t - t0] for t0, a in items]
        w = np.exp(-self.k * np.arange(len(cand)))
        w /= w.sum()
        return (np.stack(cand) * w[:, None]).sum(0)

    def current(self):
        while self.buf and self.buf[0][0] + self.chunk <= self.t:
            self.buf.popleft()
        if any(t0 + self.chunk <= self.t for t0, _ in self.buf):     # skip 이 섞이면 시작 시각 순서가 아닐 수 있음
            self.buf = deque((t0, a) for t0, a in self.buf if t0 + self.chunk > self.t)
        if not self.buf:
            return None
        if self.adaptive is None:
            return self._peek(len(self.buf))
        self._update_window()
        out = self._peek(self.window)
        self._last_out = out
        return out

    def advance(self):
        self.t += 1
