"""실행 전 단계 (12/11): s 세 번 — ① 베이스 자세로 이동 → ② 정책 점검(발행 없음) → ③ 새로 켠 것처럼 시작.

    IDLE --s--> HOMING --(도달)--> HOMED --s--> CHECKING --(통과)--> READY --s--> RUN (Arbiter AUTO/HUMAN)
      ^            |x·실패·텔레옵 on    |            |실패·x·텔레옵 on       |x·만료·자세 벗어남  |STOP(x·튐·끊김)
      +------------+-------------------+------------+--------------------+------------------+
    r (IDLE, 한 번이라도 RUN 한 뒤) = 이동·점검 없이 바로 새 시작 (예전 s; 캔을 든 채 교정 뒤 재개할 때)

- HOMING: 현재 측정 자세 → 베이스 자세(`base_pose_1211.json`)로 코사인 보간, 관절당 speed_deg_s 이하, 최소 min_duration.
  Command(11) = 정책 8관절 + (home_torso 면) 머리·허리 pitch, 왼팔 NaN. Command(9) = [0.7, r]. 발행 직전 관절 한계 자르기.
  측정값이 명령에서 track_abort_deg 넘게 벌어지면 중단. 보간 끝난 뒤 settle_timeout 안에 도달해야 HOMED.
  dry-run 은 발행하지 않으므로 보간 시간만 지나면 HOMED(도달 검사 생략).
- CHECKING: check_s 동안 매 주기 추론만(앙상블·Arbiter 안 씀). 비유한값·관절 한계·30° 튐·|a0−q|·a0 흔들림 검사.
- RUN 시작: HGDaggerLoop(Arbiter·앙상블 버퍼·last_cmd)를 새로 만들고 최근 관측만 넘긴 뒤 시작 요청 (= 노드를 새로 켠 것과 같음).
"""
from __future__ import annotations

import enum
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import joint_map as jm

BASE_POSE = Path(__file__).with_name("base_pose_1211.json")
TORSO_CMD = ("head_p", "head_y", "waist_upper_pitch", "waist_lower_pitch")   # waist_y 는 정책 관절


class Phase(str, enum.Enum):
    IDLE = "IDLE"
    HOMING = "HOMING"
    HOMED = "HOMED"
    CHECKING = "CHECK"
    READY = "READY"
    RUN = "RUN"
    PUSH = "PUSH"          # 12/11: 녹화 모션(상자 밀기) 재생


@dataclass
class BasePose:
    q9: np.ndarray            # rad (그리퍼 rad)
    torso: dict               # 이름 → rad
    source: str = ""

    @classmethod
    def load(cls, path=BASE_POSE):
        d = json.loads(Path(path).read_text())
        p = d["policy_deg"]
        q = [math.radians(p[j]) for j in jm.POLICY_JOINTS[:7]] + [float(d["r_gripper_rad"]), math.radians(p["waist_y"])]
        return cls(np.asarray(q, float), {k: math.radians(v) for k, v in d["torso_deg"].items()}, str(path))


@dataclass
class PrestartConfig:
    speed_deg_s: float = 10.0       # 이동 속도 상한 (벤더 텔레옵 램프보다 느리게)
    min_duration: float = 3.0       # 벤더 텔레옵 켤 때 램프와 같은 3 s
    settle_timeout: float = 3.0
    reach_tol_deg: float = 2.0      # 정책 팔·허리
    reach_tol_grip: float = 0.05
    torso_tol_deg: float = 3.0      # 머리·허리 pitch (못 미치면 경고만)
    track_abort_deg: float = 20.0
    home_torso: bool = True
    check_s: float = 2.0
    check_min_ratio: float = 0.75   # 점검 시간 중 추론한 주기 비율 하한 (영상 끊김)
    check_max_dev_deg: float = 10.0  # |a0 − q| 팔·허리 (12/4 베이스 자세 2.3–4.6°)
    check_max_dev_grip: float = 0.3
    check_a0_ptp_deg: float = 6.0   # 점검 중 a0 흔들림(최대−최소) 팔·허리. 12/4 85.8k 베이스 자세 2 s 창 477개: p95 1.8°, 최대 4.7°
    # (같은 자료 |a0−q| p95 3.7°, 최대 5.4° → check_max_dev_deg 10° 여유)
    ready_timeout: float = 60.0     # 점검 통과 후 이 시간 안에 s
    ready_pose_tol_deg: float = 3.0  # 시작 직전 자세가 베이스에서 이만큼 넘게 벗어나면 다시 점검 (live)
    key_gap: float = 0.7            # s·r 는 직전 s·r 와 이만큼 떨어져야 받음 (꾹 누름 = 키 반복 ~30 Hz → 계속 무시, 떼었다 눌러야 함)
    key_after_phase: float = 1.0    # 단계가 바뀐 뒤 이 시간 동안 s·r 무시
    hz: float = 30.0
    # 12/11 자동 상자 밀기: SAM 모델 실행 중 캔을 다 넣고(놓은 뒤 마스크 안 켜짐) 베이스 근처에서 auto_push_idle_s 동안
    # 가만히 있으면 → 정책 정지 → 베이스 자세로 → 모션 auto_push 재생. 0 = 끔
    auto_push: int = 0
    auto_push_idle_s: float = 2.0
    auto_push_still_deg: float = 1.5     # 그 시간 동안 팔·허리 각 관절 움직임(최대−최소) 한도
    auto_push_base_d: float = 1.0        # 마스커 d (팔이 시작 자세 근처, 마스커 base_arm 과 같음)
    # 12/11 자동 시작: 노드 켜면 ① 베이스 자세 → ② 점검 → ③ 실행을 s 없이. 단계가 예정과 다르게 바뀌면(실패) 그 자리에서 멈춤
    auto_start: bool = False
    auto_start_delay_s: float = 1.5      # 관절·영상 들어온 뒤 ① 시작까지 (x 로 취소할 여유)
    auto_step_gap_s: float = 1.0         # ①→②, ②→③ 사이


def _deg(x):
    return np.degrees(np.asarray(x, float))


def _dev9(a, b):
    """9차원 차이: 팔·허리 deg, 그리퍼 rad."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    out = np.degrees(d)
    out[jm.GRIP_IDX] = d[jm.GRIP_IDX]
    return out


def _fmt9(v):
    return " ".join(f"{(j[2:] if j.startswith('r_') else j)}={x:.3f}" if j == "r_gripper" else
                    f"{(j[2:] if j.startswith('r_') else j)}={x:.1f}" for j, x in zip(jm.POLICY_JOINTS, v))


_S19 = tuple(f"l_{j}" for j in jm.ARM) + ("l_gripper",) + tuple(f"r_{j}" for j in jm.ARM) + \
    ("r_gripper", "waist_y", "waist_upper_pitch", "waist_lower_pitch")       # observation.state 순서 (sam_input.STATE19 와 같음)


def _cmd_from_s19(s19, core):
    """데이터셋 순서 19개(rad) → Command(11) 19개(deg, 양팔·waist_y·허리 pitch, 머리 NaN) + Command(9) [l, r].
    오른팔·waist_y 는 발행 직전 관절 한계로 자른다(SafetyLimits)."""
    v = dict(zip(_S19, np.asarray(s19, float)))
    a9 = np.asarray([v[n] for n in jm.POLICY_JOINTS], float)
    a9c, _ = core.limits.clip(a9)
    v.update(zip(jm.POLICY_JOINTS, np.asarray(a9c, float)))
    c11 = [math.degrees(v[n]) if n in v else float("nan") for n in jm.CMD11_ORDER]
    c9 = [float(min(max(v["l_gripper"], 0.0), 0.7)), float(min(max(v["r_gripper"], 0.0), 0.7))]
    return c11, c9


class Prestart:
    """AdapterCore 가 들고 있는 실행 전 단계. 메시지는 self.msgs 에 쌓이고 노드가 출력한다."""

    def __init__(self, core, base: BasePose | None = None, cfg: PrestartConfig | None = None):
        self.core, self.base, self.cfg = core, base or BasePose.load(), cfg or PrestartConfig()
        self.phase = Phase.IDLE
        self.msgs: list[str] = []
        self.ran = False                 # 한 번이라도 RUN 했는지 (r 허용)
        self._home = None
        self._check = None
        self.t_ready = None
        self._run_auto_seen = False
        self.n_home_published = 0
        self.last_check = None           # 마지막 점검 요약 (format_summary 형식)
        self._t_key = None               # 마지막 s·r 입력 시각 (무시된 것 포함)
        self._t_phase = None             # 마지막 단계 전환 시각
        self._n_key_ignored = 0
        from collections import deque
        self._still = deque()            # 자동 상자 밀기: (t, 팔·허리 deg)
        self._chain = bool(self.cfg.auto_start)   # 자동 시작 진행 중
        self._chain_t0 = None                     # 관절·영상 준비된 시각
        self._chain_said = False

    # ------------------------------------------------------------------ 입력
    def _key_ok(self, now, k):
        """꾹 누름·연타로 단계가 연달아 넘어가지 않게. 무시된 입력도 시각을 갱신한다(누르고 있는 동안 계속 무시)."""
        last, self._t_key = self._t_key, now
        c = self.cfg
        if last is not None and now - last < c.key_gap:
            self._n_key_ignored += 1
            if self._n_key_ignored == 1:
                self._say(f"{k} 무시: 꾹 누름/연타 (키를 떼고 {c.key_gap:.1f} s 뒤 다시)")
            return False
        if self._t_phase is not None and now - self._t_phase < c.key_after_phase:
            self._say(f"{k} 무시: 단계 바뀐 직후 {c.key_after_phase:.0f} s (화면 확인 후 다시)")
            return False
        self._n_key_ignored = 0
        return True

    def on_s(self, now):
        if not self._key_ok(now, "s"):
            return
        if self._auto_pending is not None:
            self._auto_pending = None
            self._say("s: 자동 상자 밀기 취소 (손으로 진행)")
        if self._chain:
            self._chain = False
            self._say("s: 자동 시작 끔 → 이제부터 손으로 (s)")
        p = self.phase
        if p is Phase.IDLE:
            self._start_homing(now)
        elif p is Phase.HOMED:
            self._start_check(now)
        elif p is Phase.READY:
            self._start_run(now, why="s")
        elif p in (Phase.HOMING, Phase.CHECKING):
            self._say(f"{p.value} 진행 중 — 기다리거나 x 로 중단")
        elif p is Phase.RUN:
            if self._run_wait_mask is not None:
                self.on_x(now, "s")
            elif self.cfg.auto_push:                # 12/11: --auto-push 면 정책 중 s = 캔 집기 그만 → 베이스 자세 → 상자 밀기 (자동과 같은 길)
                self._auto_pending = int(self.cfg.auto_push)
                self._still.clear()
                self.core.arb.request_stop(now, "s: 캔 집기 끝 → 상자 밀기")
                self._say(f"s: 정책 정지 → 베이스 자세 → 모션 {self.cfg.auto_push} (상자 밀기)  (취소: x)")
                self.core.log and self.core.log.write(now, "auto_push", motion=int(self.cfg.auto_push), by="s")
            else:                                   # 12/11: 정책 실행 중 s = 작업 끝, 정지 (팔은 그 자리). 다음 s = 베이스 자세로
                self.core.arb.request_stop(now, "s: 작업 끝")
                self._say("s: 정책 정지 → 다음 s = 베이스 자세로, 그다음 1~4 = 상자 밀기 모션 (s = 정책 점검)")
        elif p is Phase.PUSH:
            self._say("모션 재생 중 — 멈추려면 x")

    def on_r(self, now):
        if not self._key_ok(now, "r"):
            return
        if self.phase is not Phase.IDLE:
            self._say(f"r 은 IDLE 에서만 (지금 {self.phase.value})")
        elif not self.ran:
            self._say("r(바로 재개)은 한 번 RUN 한 뒤에만 — 처음에는 s 로 이동·점검부터")
        else:
            self._start_run(now, why="r (이동·점검 생략)")

    def on_x(self, now, reason="manual"):
        if self._chain:
            self._chain = False
            self._say(f"{reason}: 자동 시작 취소 → 손으로 (s)")
        if self._auto_pending is not None:
            self._auto_pending = None
            self._say(f"{reason}: 자동 상자 밀기 취소")
        if self.phase is Phase.RUN and self._run_wait_mask is not None:    # 첫 마스크 기다리는 중 정지 = 시작 취소
            self._run_wait_mask = None
            self._to(now, Phase.IDLE, f"{reason}: 시작 취소 (AUTO 전)")
            return
        if self.phase in (Phase.HOMING, Phase.HOMED, Phase.CHECKING, Phase.READY, Phase.PUSH):
            self._to(now, Phase.IDLE, f"{reason}: 중단 (팔은 마지막 명령 자리)")

    # ------------------------------------------------------------------ 모션 재생 (상자 밀기, 12/11)
    motions = None              # {키 숫자: dict(name, traj (N,19) rad 데이터셋 순서, fps)}  — 노드가 넣음
    push_ramp_speed_deg_s = 10.0
    push_ramp_min_s = 2.0
    push_track_abort_deg = 25.0
    push_lag_window_s = 0.8      # 12/11: 로봇은 명령을 ~0.4 s 늦게 따라감 → 최근 0.8 s 명령 중 가장 가까운 값과 비교
                                 # (ep0 r_sh_y 87°/s 구간에서 지금 명령과는 25.6° 벌어져 정상 동작이 중단됐음)

    def on_push(self, k, now):
        if not self._key_ok(now, str(k)):
            return
        self._auto_pending = None
        self._start_push(k, now)

    def _start_push(self, k, now):
        if self.phase is not Phase.HOMED:
            self._say(f"{k}: 모션은 베이스 자세(HOMED)에서만 — 지금 {self.phase.value} (s 로 베이스 자세부터)")
            return
        if not self.motions or k not in self.motions:
            self._say(f"{k}: 모션 없음 (있는 것: {sorted(self.motions or {})})")
            return
        core = self.core
        if core.state19 is None or core.t_js is None or now - core.t_js > core.arb.cfg.js_timeout:
            self._say(f"{k}: 거부 — joint_states 없음")
            return
        if self._teleop_on(now):
            self._say(f"{k}: 거부 — 텔레옵 켜짐")
            return
        m = self.motions[k]
        traj = np.asarray(m["traj"], float)
        q0 = np.asarray(core.state19, float).copy()
        body = [i for i, n in enumerate(_S19) if "gripper" not in n]
        d = np.degrees(np.abs(traj[0, body] - q0[body])).max()
        dur = max(self.push_ramp_min_s, d / self.push_ramp_speed_deg_s)
        self._push = dict(k=k, traj=traj, fps=float(m["fps"]), q0=q0, t0=now, ramp=dur, t_play=None, last=q0.copy(), hist=[])
        self._to(now, Phase.PUSH, f"모션 {k} ({m['name']}, {len(traj) / m['fps']:.1f} s) — 시작 자세로 {dur:.1f} s 이동 후 재생"
                 + ("" if core.live else "  [DRY: 발행 안 함]"))

    def _tick_push(self, now):
        core, P = self.core, self._push
        if core.t_js is None or now - core.t_js > core.arb.cfg.js_timeout:
            self._to(now, Phase.IDLE, "모션 중단: joint_states 끊김"); return None
        if self._teleop_on(now):
            self._to(now, Phase.IDLE, "모션 중단: 텔레옵 켜짐"); return None
        traj = P["traj"]
        if now - P["t0"] < P["ramp"]:
            w = 0.5 - 0.5 * math.cos(math.pi * (now - P["t0"]) / P["ramp"])
            cmd = P["q0"] + w * (traj[0] - P["q0"])
        else:
            if P["t_play"] is None:
                P["t_play"] = now
                self._say(f"   모션 {P['k']} 재생 시작")
            i = int((now - P["t_play"]) * P["fps"])
            if i >= len(traj):
                self._to(now, Phase.IDLE, f"모션 {P['k']} 끝 ({len(traj) / P['fps']:.1f} s) → s = 베이스 자세로")
                return None
            cmd = traj[i].copy()
        # 주기당 변화량 제한 (팔·허리 4°, 정책 실행과 같은 한도). 그리퍼는 녹화값 그대로(열림)
        step = np.full(19, math.radians(4.0))
        for g in ("l_gripper", "r_gripper"):
            step[_S19.index(g)] = 0.2
        cmd = P["last"] + np.clip(cmd - P["last"], -step, step)
        if core.live and core.q9 is not None:     # 오른팔·waist_y 추종 확인 (측정이 명령에서 너무 벌어지면 중단)
            q = np.asarray(core.q9, float)
            c9 = np.asarray([cmd[_S19.index(n)] for n in jm.POLICY_JOINTS], float)
            H = P.setdefault("hist", [])
            H.append((now, c9))
            while H and now - H[0][0] > self.push_lag_window_s:
                H.pop(0)
            C = np.asarray([c for _, c in H])                          # 최근 명령들 (관절별로 가장 가까운 값)
            lag = np.delete(np.degrees(np.abs(C - q[None]).min(0)), jm.GRIP_IDX)
            if lag.max() > self.push_track_abort_deg:
                j = [n for n in jm.POLICY_JOINTS if n != "r_gripper"][int(lag.argmax())]
                self._to(now, Phase.IDLE, f"모션 중단: {j} 측정값이 최근 {self.push_lag_window_s:.1f} s 명령에서 {lag.max():.1f}° 벌어짐"); return None
        P["last"] = cmd
        return _cmd_from_s19(cmd, core)

    # ------------------------------------------------------------------ 주기
    def tick(self, now):
        """발행할 (c11, c9) 또는 None. RUN 은 AdapterCore 가 Arbiter 로 처리."""
        if self._chain:
            self._tick_chain(now)
        if self._auto_pending is not None:
            if self.phase is Phase.IDLE:
                self._start_homing(now)
                if self.phase is not Phase.HOMING:
                    self._auto_pending = None
                    self._say("!! 자동 상자 밀기 취소: 베이스 자세 이동 거부 (위 참고)")
            elif self.phase is Phase.HOMED:
                k, self._auto_pending = self._auto_pending, None
                self._say(f"자동: 모션 {k} 시작")
                self._start_push(k, now)
            elif self.phase not in (Phase.HOMING, Phase.RUN):
                self._auto_pending = None
        if self.phase is Phase.HOMING:
            return self._tick_homing(now)
        if self.phase is Phase.PUSH:
            return self._tick_push(now)
        if self.phase is Phase.CHECKING:
            self._tick_check(now)
        elif self.phase is Phase.READY:
            if now - self.t_ready > self.cfg.ready_timeout:
                self._to(now, Phase.HOMED, f"점검 통과 후 {self.cfg.ready_timeout:.0f} s 지남 → s 로 다시 점검")
        elif self.phase is Phase.RUN:
            arb = self.core.arb
            if self._run_wait_mask is not None:
                sam = self.core.sam
                if sam is not None and sam.last.get("masked"):
                    self._run_wait_mask = None
                    arb.request_start(now)
                    self._run_started_t = now
                    self._say(f"   SAM 첫 마스크 ({sam.last_base or '-'}) → AUTO 시작 요청")
                elif now - self._run_wait_mask > 3.0:
                    self._run_wait_mask = None
                    self._to(now, Phase.READY, f"SAM 마스크가 3 s 안에 안 나옴 ({(sam.last_base if sam else None) or '베이스 검출 없음'})"
                                               " → 화면 확인 후 s (다시 대기) / x")
                    self.t_ready = now
                return None
            if arb.mode.value != "STOP":
                self._run_auto_seen = True
                self._check_auto_push(now)
            elif self._run_auto_seen:
                self._to(now, Phase.IDLE, f"실행 끝 ({arb.stop_reason}) → s = 베이스 자세로, r = 그 자리에서 바로 재개")
            elif self._run_started_t is not None and now - self._run_started_t > 0.2:
                self._to(now, Phase.READY, "시작 거부 (위 start_rejected 참고) → 고친 뒤 s")
                self.t_ready = now
        if self.phase in (Phase.HOMED, Phase.CHECKING, Phase.READY) and self._teleop_on(now):
            self._to(now, Phase.IDLE, "텔레옵 켜짐 → 처음부터 (s)")
        return None

    # ------------------------------------------------------------------ HOMING
    def _teleop_on(self, now):
        arb = self.core.arb
        return arb.cfg.require_teleop and arb.teleop_on(now) or (not arb.cfg.require_teleop and bool(arb.last_onoff))

    def _start_homing(self, now):
        core, c, arb = self.core, self.cfg, self.core.arb
        fail = []
        if core.q9 is None or core.t_js is None or now - core.t_js > arb.cfg.js_timeout:
            fail.append("joint_states 없음")
        if arb.cfg.require_teleop:
            if arb.teleop_on(now) or arb.last_status not in (0, 1):
                fail.append(f"텔레옵 off 아님 (status={arb.last_status})")
            if not arb._fresh(arb.t_status, now, arb.cfg.status_timeout):
                fail.append("텔레옵 status 없음")
        elif arb.last_onoff:
            fail.append("텔레옵 켜짐")
        torso0 = {}
        if c.home_torso:
            missing = [n for n in TORSO_CMD if n not in core.torso]
            if missing:
                fail.append(f"joint_states 에 {missing} 없음")
            torso0 = {n: core.torso.get(n, 0.0) for n in TORSO_CMD}
        if fail:
            self._say("이동 거부: " + "; ".join(fail))
            return
        q0 = np.asarray(core.q9, float).copy()
        tgt = self.base.q9.copy()
        tgt_c, _ = core.limits.clip(tgt)
        tgt = np.asarray(tgt_c, float)
        d_body = np.abs(np.delete(_deg(tgt - q0), jm.GRIP_IDX))
        d_torso = np.abs([math.degrees(self.base.torso[n] - torso0[n]) for n in torso0]) if torso0 else np.zeros(1)
        dur = max(c.min_duration, float(max(d_body.max(), d_torso.max())) / c.speed_deg_s)
        self._home = dict(t0=now, dur=dur, q0=q0, tgt=tgt, torso0=torso0, cmd=q0.copy(), t_end=None)
        self._to(now, Phase.HOMING, f"베이스 자세로 이동 {dur:.1f} s (최대 차 팔·허리 {d_body.max():.1f}°"
                 + (f", 머리·허리 pitch {d_torso.max():.1f}°" if torso0 else "") + ")"
                 + ("" if core.live else "  [DRY: 발행 안 함, 로봇 그대로]"))
        self._say("   현재 " + _fmt9(np.r_[_deg(q0[:7]), q0[7], _deg(q0[8:])]))
        self._say("   목표 " + _fmt9(np.r_[_deg(tgt[:7]), tgt[7], _deg(tgt[8:])]))

    def _tick_homing(self, now):
        h, c, core = self._home, self.cfg, self.core
        if core.t_js is None or now - core.t_js > core.arb.cfg.js_timeout:
            self._to(now, Phase.IDLE, "이동 중단: joint_states 끊김")
            return None
        if self._teleop_on(now):
            self._to(now, Phase.IDLE, "이동 중단: 텔레옵 켜짐")
            return None
        s = min(1.0, (now - h["t0"]) / h["dur"])
        w = 0.5 - 0.5 * math.cos(math.pi * s)
        cmd = h["q0"] + w * (h["tgt"] - h["q0"])
        torso = {n: v0 + w * (self.base.torso[n] - v0) for n, v0 in h["torso0"].items()}
        q = np.asarray(core.q9, float)
        if core.live:
            lag = np.delete(_deg(np.abs(q - h["cmd"])), jm.GRIP_IDX)
            if lag.max() > c.track_abort_deg:
                j = [n for n in jm.POLICY_JOINTS if n != "r_gripper"][int(lag.argmax())]
                self._to(now, Phase.IDLE, f"이동 중단: {j} 측정값이 명령에서 {lag.max():.1f}° 벌어짐 (한도 {c.track_abort_deg:.0f}°)")
                return None
        h["cmd"] = cmd
        if s >= 1.0:
            h["t_end"] = h["t_end"] or now
            if not core.live:
                self._to(now, Phase.HOMED, "DRY: 이동 시간 끝 (실제 이동 없음) → s = 정책 점검"
                         + (" | 1~4 = 상자 밀기 모션" if self.motions else ""))
                return None
            dev = _dev9(q, h["tgt"])
            body_ok = np.delete(dev, jm.GRIP_IDX).max() <= c.reach_tol_deg and dev[jm.GRIP_IDX] <= c.reach_tol_grip
            torso_dev = {n: abs(math.degrees(core.torso.get(n, np.nan) - self.base.torso[n])) for n in h["torso0"]}
            if body_ok:
                bad = {n: round(v, 1) for n, v in torso_dev.items() if not v <= c.torso_tol_deg}
                self._to(now, Phase.HOMED, "베이스 자세 도달 → s = 정책 점검 (발행 없음)"
                         + (" | 1~4 = 상자 밀기 모션" if self.motions else "")
                         + (f"  !! 머리·허리 pitch 목표와 차이 {bad}°" if bad else ""))
                return None
            if now - h["t_end"] > c.settle_timeout:
                self._to(now, Phase.IDLE, f"이동 실패: {c.settle_timeout:.0f} s 안에 도달 못함, 차이 " + _fmt9(dev))
                return None
        cmd_c, _ = core.limits.clip(cmd)
        c11 = jm.policy_to_cmd11(cmd_c, nan_others=True)
        for n, v in torso.items():
            c11[jm.CMD11_ORDER.index(n)] = math.degrees(v)
        c9 = jm.policy_to_cmd9(cmd_c, core.meta.grip)
        self.n_home_published += int(core.live)
        return c11, c9

    # ------------------------------------------------------------------ CHECKING
    def _start_check(self, now):
        self._check = dict(t0=now, ticks=0, rows=[], t_mask=None)
        core = self.core
        if core.sam is not None:
            core.sam_restart(now, "check")       # 마스커 초기화 + 첫 프레임을 베이스로 → 점검도 마스크 영상으로
        self._to(now, Phase.CHECKING, f"정책 점검 {self.cfg.check_s:.0f} s (추론만, 발행 없음"
                 + (", SAM 마스크 입력 — 첫 프레임부터 베이스로 검출" if core.sam is not None else "") + ")")

    def _tick_check(self, now):
        core, c, ck = self.core, self.cfg, self._check
        ck["ticks"] += 1
        sam = core.sam is not None
        masked = sam and bool(core.sam.last.get("masked"))
        if masked and ck["t_mask"] is None:
            ck["t_mask"], ck["ticks_mask0"] = now, ck["ticks"]
        age = math.inf if core.rgb_t is None else now - core.rgb_t
        js_ok = core.t_js is not None and now - core.t_js <= core.arb.cfg.js_timeout
        if core.rgb is not None and age <= core.arb.cfg.img_stale and js_ok and (not sam or masked):
            import time as _time
            q_in = core.q_img if (sam and core.q_img is not None) else core.q9      # 마스크 영상을 찍은 순간의 관절
            s = _time.perf_counter()
            chunk = np.asarray(core.policy_fn(core.rgb, np.asarray(q_in, np.float32)), np.float64)
            ms = (_time.perf_counter() - s) * 1e3
            ck["rows"].append(dict(q=np.asarray(q_in, float), chunk=chunk, ms=ms, age=age, **core.limits.check(chunk, q_in)))
        # SAM: 마스크가 나온 뒤 check_s 동안 본다 (첫 검출·SAM2 시작 ~0.3 s 는 빼고). 마스크가 끝내 안 나오면 check_s + 3 s 에 실패
        t_ref = ck["t_mask"] if (sam and ck["t_mask"] is not None) else ck["t0"]
        if now - t_ref < c.check_s and not (sam and ck["t_mask"] is None and now - ck["t0"] >= c.check_s + 3.0):
            return
        if sam and ck["t_mask"] is not None:
            ck["ticks"] -= ck["ticks_mask0"] - 1                 # 추론 비율은 마스크가 나온 뒤 주기로
        ok, why, summ = self._judge(ck)
        probe = None
        if sam:
            info = core.sam.last or {}
            base = core.sam.last_base or "베이스 검출 없음"
            n_mask = core.sam.n_masked
            self._say(f"   SAM: {base} | 마스크 {n_mask}장, 지금 {info.get('phase', '-')}"
                      + (f" {info.get('ms', '-')} ms" if info else ""))
            probe = dict(ok=ck["t_mask"] is not None, note=base, n_masked=n_mask, phase=info.get("phase"))
            if ck["t_mask"] is None:
                ok = False
                why = [f"SAM 마스크 안 나옴: {base}"]
            elif info.get("phase") not in ("tracking", "closed"):
                ok = False
                why = list(why) + [f"SAM 추적이 끝남({info.get('phase')})"]
        self.last_check = summ
        core.log and core.log.write(now, "prestart_check", ok=ok, why=why, n=len(ck["rows"]), ticks=ck["ticks"],
                                    sam_probe=None if probe is None else {k: v for k, v in probe.items() if k != "image"},
                                    dev_max=None if summ is None else summ["dev_max"].tolist(),
                                    a0_ptp=None if summ is None else summ["a0_ptp"].tolist())
        if ok:
            self.t_ready = now
            self._to(now, Phase.READY, f"점검 통과 → s = 실행 시작 (새 앙상블·상태 머신"
                     + (", SAM 마스커 초기화" if core.sam is not None else "") + f", {c.ready_timeout:.0f} s 안에)"
                     + ("" if core.live else "  [DRY: 발행 안 함]"))
        else:
            self._to(now, Phase.HOMED, "!! 점검 실패: " + "; ".join(why) + " → s = 다시 점검, x = 처음으로")

    def _judge(self, ck):
        c, rows = self.cfg, ck["rows"]
        need = max(1, int(c.check_min_ratio * ck["ticks"]))
        if len(rows) < need:
            return False, [f"추론 {len(rows)}/{ck['ticks']}주기 (영상·관절 끊김)"], None
        A = lambda k: np.asarray([r[k] for r in rows])
        a0 = np.asarray([r["chunk"][0] for r in rows])
        q = A("q")
        dev = np.max([_dev9(x, y) for x, y in zip(a0, q)], axis=0)
        ptp = _dev9(a0.max(0), a0.min(0))
        summ = dict(n=len(rows), infer_p50=float(np.median(A("ms"))), infer_max=float(A("ms").max()),
                    img_age_max=float(A("age").max()), q=q[-1], a0=a0[-1], dev_max=np.abs(a0 - q).max(0),
                    lo=np.min([r["chunk"].min(0) for r in rows], 0), hi=np.max([r["chunk"].max(0) for r in rows], 0),
                    hard=A("hard").any(0), clip=A("clip").any(0), train=A("train").any(0), jump=A("jump").any(0),
                    fast=A("fast").any(0), finite=bool(all(r["finite"] for r in rows)), a0_ptp=ptp)
        why = []
        if not summ["finite"]:
            why.append("비유한값")
        name = lambda m: [j for j, b in zip(jm.POLICY_JOINTS, m) if b]
        if summ["hard"].any():
            why.append(f"관절 한계 밖 {name(summ['hard'])}")
        if summ["jump"].any():
            why.append(f"30° 튐 {name(summ['jump'])}")
        body = np.ones(9, bool); body[jm.GRIP_IDX] = False
        big = (dev > c.check_max_dev_deg) & body
        if big.any() or dev[jm.GRIP_IDX] > c.check_max_dev_grip:
            why.append(f"|a0−q| 큼 {name(big | (~body & (dev > c.check_max_dev_grip)))} (최대 {np.delete(dev, jm.GRIP_IDX).max():.1f}°)")
        wob = (ptp > c.check_a0_ptp_deg) & body
        if wob.any():
            why.append(f"a0 흔들림 {name(wob)} (최대 {np.delete(ptp, jm.GRIP_IDX).max():.1f}°)")
        summ["ok"] = not why
        return not why, why, summ

    # ------------------------------------------------------------------ RUN
    def _start_run(self, now, why):
        core, c = self.core, self.cfg
        if why == "s" and core.live and core.q9 is not None:
            dev = np.delete(_dev9(core.q9, self.base.q9), jm.GRIP_IDX)
            if dev.max() > c.ready_pose_tol_deg:
                self._to(now, Phase.HOMED, f"자세가 베이스에서 {dev.max():.1f}° 벗어남 (한도 {c.ready_pose_tol_deg:.0f}°) → s = 다시 점검")
                return
        core.fresh_loop(now, force_base=(why == "s"))
        self._run_auto_seen = False
        self._still.clear()
        self.ran = True
        if core.sam is not None and why == "s":
            # SAM: 첫 마스크 영상이 나온 뒤 AUTO (첫 추론부터 마스크 입력). 3 s 안에 안 나오면 READY 로
            self._run_wait_mask = now
            self._run_started_t = None
            self._to(now, Phase.RUN, f"실행 시작 — {why}: SAM 초기화{' + 첫 프레임 베이스' if why == 's' else ''}, 첫 마스크 기다림")
            return
        self._run_wait_mask = None
        core.arb.request_start(now)
        self._run_started_t = now
        self._to(now, Phase.RUN, f"실행 시작 요청 — {why}")

    def _check_auto_push(self, now):
        """캔을 다 넣고 베이스에서 멈춤 = 놓은 뒤(마스크를 한 번이라도 본 뒤) 마스커가 wait_base, 마스크 없음,
        팔이 시작 자세 근처(d), auto_push_idle_s 동안 팔·허리가 auto_push_still_deg 안에서만 움직임."""
        c, core = self.cfg, self.core
        sam = core.sam
        if not c.auto_push or sam is None or core.q9 is None or self._auto_pending is not None:
            return
        last = sam.last or {}
        ok = (getattr(sam, "n_masked", 0) > 0 and last.get("phase") == "wait_base" and not last.get("masked")
              and last.get("d") is not None and last["d"] < c.auto_push_base_d)
        H = self._still
        if not ok:
            H.clear()
            return
        H.append((now, np.delete(_deg(core.q9), jm.GRIP_IDX)))
        while H and now - H[0][0] > c.auto_push_idle_s:
            H.popleft()
        if now - H[0][0] < c.auto_push_idle_s - 1.5 / c.hz:
            return
        Q = np.asarray([q for _, q in H])
        mv = float((Q.max(0) - Q.min(0)).max())
        if mv > c.auto_push_still_deg:
            return
        self._auto_pending = int(c.auto_push)
        H.clear()
        core.arb.request_stop(now, f"자동: 캔 다 넣음 (베이스 {c.auto_push_idle_s:.0f} s 정지, 마스크 없음)")
        self._say(f"자동: 캔 다 넣음 ({c.auto_push_idle_s:.1f} s 동안 움직임 {mv:.1f}°, 마스커 {last.get('event') or last.get('phase')}, "
                  f"d={last['d']:.2f}) → 정책 정지 → 베이스 자세 → 모션 {c.auto_push}  (취소: x / s)")
        core.log and core.log.write(now, "auto_push", motion=int(c.auto_push), move_deg=round(mv, 2), d=last["d"])

    # ------------------------------------------------------------------ 공통
    _run_started_t = None
    _run_wait_mask = None
    _auto_pending = None

    _CHAIN_OK = {("IDLE", "HOMING"), ("HOMING", "HOMED"), ("HOMED", "CHECK"), ("CHECK", "READY"), ("READY", "RUN")}

    def _tick_chain(self, now):
        """자동 시작: IDLE →(준비 후 delay) ① → HOMED →(gap) ② → READY →(gap) ③. 실패 전환은 _to 에서 끊는다."""
        c, core, p = self.cfg, self.core, self.phase
        if p is Phase.IDLE:
            ready = (core.q9 is not None and core.t_js is not None and now - core.t_js <= core.arb.cfg.js_timeout
                     and core.arb.img_age(now) <= core.arb.cfg.img_stale)
            if not ready:
                if self._chain_t0 is not None:
                    self._say("자동 시작: 관절/영상 끊김 → 다시 기다림")
                self._chain_t0 = None
                return
            if self._chain_t0 is None:
                self._chain_t0 = now
                self._say(f"자동 시작: 관절·영상 OK → {c.auto_start_delay_s:.1f} s 뒤 ① 베이스 자세로 (취소: x)")
            if now - self._chain_t0 >= c.auto_start_delay_s:
                self._start_homing(now)
                if self.phase is Phase.IDLE:
                    self._stop_chain(now, "① 이동 거부 (위 참고)")
        elif p is Phase.HOMED and now - self._t_phase >= c.auto_step_gap_s:
            self._say("자동: ② 점검 시작")
            self._start_check(now)
        elif p is Phase.READY and now - self._t_phase >= c.auto_step_gap_s:
            self._say("자동: ③ 실행 시작")
            self._start_run(now, why="s")
            if self.phase is not Phase.RUN:
                self._stop_chain(now, "③ 시작 안 됨 (위 참고)")
        elif p is Phase.RUN and self._run_wait_mask is None and self.core.arb.mode.value != "STOP":
            self._chain = False
            self._say("자동 시작 완료: 정책 실행 중 (멈춤: s / x)")
            self.core.log and self.core.log.write(now, "auto_start", ok=True)

    def _stop_chain(self, now, why):
        self._chain = False
        self._say(f"!! 자동 시작 멈춤 — {self.phase.value} 단계: {why} → 확인 후 s 로 이어서 (x = 처음으로)")
        self.core.log and self.core.log.write(now, "auto_start", ok=False, phase=self.phase.value, why=why)

    def _to(self, now, phase, msg):
        old = self.phase
        self.phase = phase
        self._t_phase = now
        self._say(f"[{old.value}->{phase.value}] {msg}")
        self.core.log and self.core.log.write(now, "prestart", frm=old.value, to=phase.value, msg=msg)
        if self._chain and (old.value, phase.value) not in self._CHAIN_OK:
            self._stop_chain(now, msg)

    def _say(self, s):
        self.msgs.append(s)

    def pop_msgs(self):
        m, self.msgs = self.msgs, []
        return m
