"""오른손 끝(r_new_tool0) 위치 IK — 시뮬 HG-DAgger 개입 팝업용 (C안, 2026-12-09).

- 시뮬과 같은 URDF(alice_m1_both_crgp_v1) 의 순기구학(tools/urdf_fk.py)으로 푼다. AeiRobot IK 아님.
- 푸는 관절 = 오른팔 7축. 허리(pitch 2·waist_y)·머리는 주어진 값 그대로(정책이 쓰는 허리 pitch 고정 규약).
- 좌표 = 로봇 base_footprint (x 앞, y 왼쪽, z 위), m.
- 손 방향은 움직이기 전 방향을 약하게 유지(가중 감쇠 최소제곱). 위치가 우선.
- 관절 범위 = 호출자가 주는 lo/hi (가짜 텔레옵 목표 한계와 같게).
나중에 AeiRobot IK(B안)로 바꾸려면 solve_position() 만 바꾸면 된다.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from urdf_fk import Robot  # noqa: E402

ARM = ["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r"]
TIP = "r_new_tool0"


def _rot_err(Ra, Rb):
    """Ra → Rb 회전 벡터 (base 좌표)."""
    R = Rb @ Ra.T
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return a / (2 * np.sin(a)) * v if a < np.pi - 1e-6 else a * np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))


class RightArmIK:
    def __init__(self, urdf=None, rot_weight=0.15, damping=0.01, iters=60, tol=5e-4):
        self.robot = Robot(urdf) if urdf else Robot()
        self.rot_weight, self.damping, self.iters, self.tol = rot_weight, damping, iters, tol

    def tip_pose(self, q: dict) -> np.ndarray:
        return self.robot.link_pose(TIP, q)

    def _jac(self, q, T0, eps=1e-5):
        J = np.zeros((6, 7))
        for i, n in enumerate(ARM):
            qq = dict(q); qq[n] = q[n] + eps
            T = self.tip_pose(qq)
            J[:3, i] = (T[:3, 3] - T0[:3, 3]) / eps
            J[3:, i] = _rot_err(T0[:3, :3], T[:3, :3]) / eps
        return J

    def solve_position(self, q: dict, p_goal, lo=None, hi=None, R_goal=None):
        """위치 우선: 손 방향 유지로 못 맞추면 방향 가중을 낮춰 다시 푼다 (0.15 → 0.03 → 0)."""
        best = None
        for w in (self.rot_weight, 0.03, 0.0):
            r = self._solve(q, p_goal, lo, hi, R_goal, w)
            if best is None or r[1] < best[1] - 1e-6:
                best = r
            if r[2]:
                return r
        return best

    def _solve(self, q: dict, p_goal, lo, hi, R_goal, rot_weight):
        """q: 전 관절 dict(rad). p_goal: (3,) m. → (새 q dict, 위치 오차 m, 성공 여부). 팔 7축만 바꾼다."""
        q = {k: float(v) for k, v in q.items()}
        lo = np.full(7, -np.pi) if lo is None else np.asarray(lo, float)
        hi = np.full(7, np.pi) if hi is None else np.asarray(hi, float)
        T = self.tip_pose(q)
        R_goal = T[:3, :3].copy() if R_goal is None else R_goal
        W = np.diag([1, 1, 1] + [rot_weight] * 3)
        best = (np.inf, dict(q))
        for _ in range(self.iters):
            e = np.r_[np.asarray(p_goal, float) - T[:3, 3], _rot_err(T[:3, :3], R_goal)]
            pe = float(np.linalg.norm(e[:3]))
            if pe < best[0]:
                best = (pe, dict(q))
            if pe < self.tol:
                break
            J = self._jac(q, T)
            x0 = np.array([q[n] for n in ARM])
            free = np.ones(7, bool)
            for _k in range(3):                               # 한계에 붙어 바깥으로 밀리는 관절은 빼고 다시 푼다
                JW = W @ (J * free)
                dq = JW.T @ np.linalg.solve(JW @ JW.T + self.damping ** 2 * np.eye(6), W @ e)
                out = ((x0 <= lo + 1e-6) & (dq < 0)) | ((x0 >= hi - 1e-6) & (dq > 0))
                if not (out & free).any():
                    break
                free &= ~out
            dq = np.clip(dq, -0.1, 0.1)                       # 한 반복 최대 5.7°
            x = np.clip(np.array([q[n] for n in ARM]) + dq, lo, hi)
            q.update(zip(ARM, x))
            T = self.tip_pose(q)
        pe = float(np.linalg.norm(np.asarray(p_goal, float) - T[:3, 3]))
        if pe < best[0]:
            best = (pe, dict(q))
        return best[1], best[0], best[0] < 2 * self.tol
