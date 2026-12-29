"""sim용 가짜 텔레옵 (실기 벤더 VR 텔레옵 노드 자리). ROS 무관.

실기 동작(12/4 측정, `docs/task2/s0_check_20261204.md`)을 흉내 낸다:
- Y 버튼 = toggle(): 누를 때만 onoff 이벤트 1회. status 10 Hz: off = 1, on 직후 3 s = 2, 이후 3.
- on 직후 3 s: 명령이 현재 측정 관절값에서 IK 목표까지 선형 램프 (`teleop_ready_time: 3`).
  jump=True 이면 램프 없이 바로 목표 (앞쪽 트림·점프 시험용).
- 명령 형식: Command(11) 19개(deg, 교차 순서, 꺼진 관절 NaN), Command(9) [l, r] (rad).
- off: 명령 즉시 중단 (실기 꼬리 0–6 ms).
- IK 목표(`ik_target`)는 on/off와 무관하게 늘 존재한다 (실기 filtered_joint_angle 처럼). 녹화 action의 팔 열 출처.
- 목표는 lo/hi 로 자른다 (실기 IK가 낼 수 있는 범위; `teleop_target_limits_1127.json` = 데모 IK 출력 범위 ∩ joint_limit.yaml).
  실기 IK는 r_sh_r 을 −17.9°에서 막는다 — 자르지 않으면 sim 라벨이 실기에서 나올 수 없는 값이 된다(12/4 병합 점검).
"""
from __future__ import annotations

import json
from pathlib import Path

from dataclasses import dataclass, field

import numpy as np

from . import joint_map as jm


@dataclass
class Msg:
    kind: str            # onoff | status | cmd11 | cmd9
    value: object
    human: bool | None = None


@dataclass
class FakeTeleop:
    ramp_s: float = 3.0
    jump: bool = False
    status_hz: float = 10.0
    grip: jm.GripperConvention = field(default_factory=lambda: jm.GRIP_1204)
    target: np.ndarray = field(default_factory=lambda: np.zeros(9))   # 사람 손이 가리키는 정책 9차원 (rad)
    on: bool = False
    t_on: float | None = None
    q_on: np.ndarray | None = None
    lo: np.ndarray | None = None   # 목표 하한 (정책 9차원, rad). None = 자르지 않음
    hi: np.ndarray | None = None
    # 계속 천천히 따라가기 (12/16, Quest 시뮬): 켜져 있는 동안 명령이 목표를 관절당 follow_vmax(rad/s) 이하,
    # 시정수 follow_tau(s) 로 따라간다(켤 때 3 s 램프 대신). 그리퍼는 즉시. None = 예전 3 s 램프
    follow_vmax: float | None = None
    follow_tau: float = 0.3
    _cmd: np.ndarray | None = None
    _t_cmd: float | None = None
    _t_status: float = -1e9
    _pending: list = field(default_factory=list)

    def __post_init__(self):
        self.set_target(self.target)

    # ---- 사람 조작
    def toggle(self, now: float, q_meas, human_signal: bool = True):
        """Y 버튼. human_signal=False 는 '저절로 꺼짐'(Data Studio 멈춤) 흉내."""
        self.on = not self.on
        if self.on:
            self.t_on, self.q_on = now, np.asarray(q_meas, dtype=float).copy()
            self._cmd, self._t_cmd = None, None
        self._pending.append(Msg("onoff", self.on, human=human_signal if not self.on else None))
        self._t_status = -1e9   # 상태 바뀌면 status 바로 한 번

    def set_target(self, a9):
        t = np.asarray(a9, dtype=float).copy()
        if self.lo is not None:
            t = np.clip(t, self.lo, self.hi)
        t[jm.GRIP_IDX] = float(np.clip(t[jm.GRIP_IDX], self.grip.lo, self.grip.hi))
        self.target = t

    def nudge(self, idx: int, delta: float):
        t = self.target.copy(); t[idx] += delta
        self.set_target(t)

    # ---- 상태
    def status(self, now: float) -> int:
        if not self.on:
            return 1
        return 2 if now - self.t_on < self.ramp_s else 3

    def ik_target(self) -> np.ndarray:
        return self.target.copy()

    def command9(self, now: float) -> np.ndarray | None:
        """지금 나갈 정책 9차원 명령 (off면 None)."""
        if not self.on:
            return None
        if self.jump or self.q_on is None:
            return self.target.copy()
        if self.follow_vmax:
            if self._cmd is None:
                self._cmd, self._t_cmd = self.q_on.copy(), now
            dt = max(0.0, now - self._t_cmd); self._t_cmd = now
            err = self.target - self._cmd
            step = err * min(1.0, dt / self.follow_tau) if self.follow_tau > 0 else err
            lim = self.follow_vmax * dt
            self._cmd = self._cmd + np.clip(step, -lim, lim)
            out = self._cmd.copy(); out[jm.GRIP_IDX] = self.target[jm.GRIP_IDX]
            return out
        s = min(1.0, (now - self.t_on) / self.ramp_s) if self.ramp_s > 0 else 1.0
        return (1 - s) * self.q_on + s * self.target

    def tick(self, now: float) -> list[Msg]:
        out, self._pending = self._pending, []
        if now - self._t_status >= 1.0 / self.status_hz - 1e-9:
            out.append(Msg("status", self.status(now))); self._t_status = now
        a = self.command9(now)
        if a is not None:
            out.append(Msg("cmd11", jm.policy_to_cmd11(a)))
            out.append(Msg("cmd9", jm.policy_to_cmd9(a, self.grip)))
        return out


class ScriptedOperator:
    """자동 리허설용 조작자. script = [(t, action, arg)], action: on | off | autooff | offset.

    - on: Y 누름. 직전 offset 으로 목표를 '현재 측정 + offset' 에 둔다(손이 로봇과 어긋난 상태).
    - 켜진 동안 목표는 sweep(rad, 정책 9차원) 방향으로 천천히 움직인다(사람 교정 동작 흉내).
    - off: 사람이 Y로 끔 (human 신호 동반). autooff: 신호 없이 꺼짐.
    """

    def __init__(self, teleop: FakeTeleop, script, sweep=None, sweep_period=4.0):
        self.tp, self.script = teleop, sorted(script, key=lambda x: x[0])
        self.i = 0
        self.offset = np.zeros(9)
        self.base = None
        self.sweep = np.zeros(9) if sweep is None else np.asarray(sweep, float)
        self.period = sweep_period

    def tick(self, now: float, q_meas):
        while self.i < len(self.script) and self.script[self.i][0] <= now + 1e-9:
            _, act, arg = self.script[self.i]; self.i += 1
            if act == "offset":
                self.offset = np.asarray(arg, float)
            elif act == "on" and not self.tp.on:
                self.base = np.asarray(q_meas, float) + self.offset
                self.tp.set_target(self.base)
                self.tp.toggle(now, q_meas)
            elif act in ("off", "autooff") and self.tp.on:
                self.tp.toggle(now, q_meas, human_signal=(act == "off"))
        if self.tp.on and self.base is not None:
            ph = (now - self.tp.t_on) / self.period
            self.tp.set_target(self.base + self.sweep * np.sin(2 * np.pi * ph))


LIMITS_1127 = Path(__file__).with_name("teleop_target_limits_1127.json")


def load_target_limits(path=LIMITS_1127, grip: jm.GripperConvention | None = None):
    """(lo, hi) 정책 9차원. grip 을 주면 그리퍼 범위는 그 단위의 lo/hi 로 바꾼다(1204 데이터용)."""
    j = json.loads(Path(path).read_text())["joints"]
    lo = np.array([j[n]["lo"] for n in jm.POLICY_JOINTS]); hi = np.array([j[n]["hi"] for n in jm.POLICY_JOINTS])
    if grip is not None:
        lo[jm.GRIP_IDX], hi[jm.GRIP_IDX] = grip.lo, grip.hi
    return lo, hi
