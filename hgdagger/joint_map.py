"""정책 9차원 ↔ Command(11) 19개 ↔ IK 토픽 19개 변환 (ROS 무관, numpy만).

순서는 2026-12-04 실기 로그로 확인했다(`runs/s0_20261204/s0_session.jsonl`, 램프가 끝난 뒤 c11 == fja).
- 정책 9차원 (rad): r_sh_p, r_sh_r, r_sh_y, r_el_p, r_wr_y, r_wr_p, r_wr_r, r_gripper, waist_y
- IK 토픽 `/aeirobot/teleop/filtered_joint_angle` 19개 (rad): 몸통 5 → 왼팔 7 → 오른팔 7
- `Command(11)` value 19개 (deg): 팔 좌우 교차 14개 (l_sh_p, r_sh_p, l_sh_r, …) → head_p, head_y, waist_y,
  waist_upper_pitch, waist_lower_pitch. 명령하지 않는 관절은 NaN (벤더 텔레옵이 토글 꺼진 관절을 이렇게 보냄).
- `Command(9)` value [l_gripper, r_gripper] (rad). 현재 설정(12/4, revert:false): 0 = 잡음, 0.7 = 벌림.
  11/27 데이터(revert:true)는 −0.7 = 벌림, −0.08 = 잡음이라 단위가 다르다 → `GripperConvention`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ARM = ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")
TORSO = ("head_p", "head_y", "waist_y", "waist_upper_pitch", "waist_lower_pitch")
POLICY_JOINTS = tuple(f"r_{j}" for j in ARM) + ("r_gripper", "waist_y")
IK_ORDER = TORSO + tuple(f"l_{j}" for j in ARM) + tuple(f"r_{j}" for j in ARM)
CMD11_ORDER = tuple(n for j in ARM for n in (f"l_{j}", f"r_{j}")) + TORSO
POLICY_BODY = POLICY_JOINTS[:7] + ("waist_y",)  # 정책 중 Command(11)로 나가는 8개
GRIP_IDX = POLICY_JOINTS.index("r_gripper")

# 12/4 결정: 시작 자세 허리 pitch −55°, 머리 38° (`hg_dagger_brief_v2.md` 목표와 범위)
DEFAULT_HOLD_DEG = {"head_p": 38.0, "head_y": 0.0, "waist_upper_pitch": -55.0, "waist_lower_pitch": -55.0}


@dataclass(frozen=True)
class GripperConvention:
    """정책 r_gripper 값 ↔ Command(9) 값(rad). cmd = sign * policy + offset."""
    sign: float = 1.0
    offset: float = 0.0
    lo: float = 0.0      # Command(9) 허용 범위 (AAM joint_limits.yaml r_gripper)
    hi: float = 0.7

    def to_cmd(self, g: float) -> float:
        return float(min(max(self.sign * g + self.offset, self.lo), self.hi))

    def from_cmd(self, c: float) -> float:
        return float((c - self.offset) / self.sign)


GRIP_1204 = GripperConvention()                                   # 새 데모(pick&place1204): 그대로
GRIP_1127 = GripperConvention(sign=1.0, offset=0.0, lo=-0.7, hi=-0.08)  # 옛 _grip 데이터: 값은 그대로, 범위만 다름


def policy_to_cmd11(a9, hold_deg: dict | None = None, nan_others: bool = True) -> list[float]:
    """정책 9차원(rad) → Command(11) 19개(deg).

    nan_others=True: 정책 밖 관절은 NaN (벤더 텔레옵과 같은 방식, AAM이 마지막 값을 유지한다고 가정 — 실기 확인 전).
    nan_others=False: hold_deg(없으면 DEFAULT_HOLD_DEG; 왼팔은 hold_deg에 있어야 함) 값으로 채운다.
    """
    a9 = np.asarray(a9, dtype=float)
    assert a9.shape == (9,), a9.shape
    named = {n: math.degrees(v) for n, v in zip(POLICY_JOINTS, a9) if n != "r_gripper"}
    hold = dict(DEFAULT_HOLD_DEG, **(hold_deg or {}))
    out = []
    for n in CMD11_ORDER:
        if n in named:
            out.append(named[n])
        elif nan_others:
            out.append(float("nan"))
        else:
            if n not in hold:
                raise KeyError(f"hold value missing for {n}")
            out.append(float(hold[n]))
    return out


def cmd11_to_policy(v19, r_gripper: float = float("nan")) -> np.ndarray:
    """Command(11) 19개(deg) → 정책 9차원(rad). 그리퍼는 Command(9)에서 따로 받는다(없으면 NaN)."""
    v = dict(zip(CMD11_ORDER, v19))
    out = [math.radians(v[n]) for n in POLICY_JOINTS[:7]] + [r_gripper, math.radians(v["waist_y"])]
    return np.asarray(out, dtype=np.float32)


def ik_to_policy(v19, r_gripper: float = float("nan")) -> np.ndarray:
    """IK 토픽 19개(rad, 몸통→왼팔→오른팔) → 정책 9차원(rad). 녹화 action의 팔 열과 같은 출처."""
    v = dict(zip(IK_ORDER, v19))
    return np.asarray([v[n] for n in POLICY_JOINTS[:7]] + [r_gripper, v["waist_y"]], dtype=np.float32)


def policy_to_ik(a9, hold_rad: dict) -> list[float]:
    """정책 9차원 → IK 토픽 19개(rad). 정책 밖 관절은 hold_rad에서."""
    named = dict(zip(POLICY_JOINTS, np.asarray(a9, dtype=float)))
    return [float(named[n]) if n in named else float(hold_rad[n]) for n in IK_ORDER]


def policy_to_cmd9(a9, conv: GripperConvention = GRIP_1204, l_gripper: float = 0.7) -> list[float]:
    """정책 → Command(9) [l, r] (rad). 왼쪽은 고정값(실기 텔레옵 로그: 양쪽 0.7)."""
    return [float(l_gripper), conv.to_cmd(float(np.asarray(a9)[GRIP_IDX]))]


def cmd_to_policy(v19, v9, conv: GripperConvention = GRIP_1204) -> np.ndarray:
    """Command(11) + Command(9) → 정책 9차원 (사람 개입 라벨 확인·가짜 텔레옵 sim 적용용)."""
    return cmd11_to_policy(v19, conv.from_cmd(v9[1]))


def controlled_joints(v19) -> tuple[str, ...]:
    """Command(11)에서 NaN이 아닌(=명령된) 관절 이름."""
    return tuple(n for n, x in zip(CMD11_ORDER, v19) if x == x)
