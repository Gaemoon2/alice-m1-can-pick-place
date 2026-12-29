"""시뮬 쪽 Quest 입력 (vr_relay.py 와 TCP 로 연결). run_hgdagger_sim.py --vr 에서 쓴다.

손 → 오른팔: Y(=왼손 주먹) 로 켜는 순간의 손 pose 와 로봇 손끝 pose 를 기준점으로 잡고,
  손끝 목표 위치 = 기준 손끝 + gain × (손 위치 − 기준 손 위치)       (사람 root 좌표 = 로봇 base_footprint 축: x 앞 · y 왼쪽 · z 위)
  손끝 목표 방향 = (R_손 · R_기준손ᵀ) · R_기준손끝
  → RightArmIK.solve_position (위치 우선, 방향은 약하게). 벤더 실기 IK 와 다르다.
그리퍼: 오른손 검지(r_fing[2], 0 굽힘 ~ 1000 폄) → 닫힘 c = min(1, grip_gain·(1 − 검지/1000)), 명령 = 열림 + c·(닫힘 − 열림).
  grip_gain 2 = 벤더 joint_gripper_close_gain 기본값(반만 쥐어도 닫힘).
"""
from __future__ import annotations

from multiprocessing.connection import Client

import numpy as np


class VRLink:
    def __init__(self, addr: str):
        host, port = addr.rsplit(":", 1)
        self.conn = Client((host, int(port)), authkey=b"hgvr")
        self.last: dict = {}

    def tick(self, jpeg: bytes | None, status: int) -> dict:
        self.conn.send(("tick", jpeg, int(status)))
        self.last = self.conn.recv()
        return self.last

    def close(self):
        try:
            self.conn.send(("close",))
        except Exception:
            pass


class HandMapper:
    def __init__(self, gain: float = 1.0, grip_gain: float = 2.0, grip_open: float = 0.7, grip_closed: float = 0.0,
                 stale_s: float = 0.5):
        self.gain, self.grip_gain = gain, grip_gain
        self.grip_open, self.grip_closed = grip_open, grip_closed
        self.stale_s = stale_s
        self.anchor = None          # (p_hand0, R_hand0, T_tip0)

    @staticmethod
    def hand(st: dict):
        if st.get("p") is None:
            return None
        return np.asarray(st["p"], float), np.asarray(st["R"], float)

    def fresh(self, st: dict) -> bool:
        return st.get("p") is not None and st.get("pose_age", 1e9) < self.stale_s

    def set_anchor(self, st: dict, T_tip0: np.ndarray) -> bool:
        h = self.hand(st)
        if h is None:
            self.anchor = None
            return False
        self.anchor = (h[0], h[1], np.asarray(T_tip0, float).copy())
        return True

    def tip_goal(self, st: dict):
        """(p_goal 3, R_goal 3x3) base_footprint 좌표. 기준점 없으면 None."""
        if self.anchor is None or not self.fresh(st):
            return None
        p0, R0, T0 = self.anchor
        p, R = self.hand(st)
        return T0[:3, 3] + self.gain * (p - p0), (R @ R0.T) @ T0[:3, :3]

    def grip(self, st: dict) -> float | None:
        f = st.get("r_fing")
        if not f or len(f) < 3:
            return None
        c = min(1.0, max(0.0, self.grip_gain * (1.0 - float(f[2]) / 1000.0)))
        return self.grip_open + c * (self.grip_closed - self.grip_open)
