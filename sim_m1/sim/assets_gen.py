"""씬 메쉬 생성(순수 numpy): 노란 박스(테이퍼+립), 캔(정상/찌그러짐), 롤러 컨베이어 배치값.
단위 m. 반환: (verts (N,3), faces (M,3) int, uvs (N,2) 또는 None)
"""
from __future__ import annotations

import numpy as np


def loft_rect_loops(loops, cap_first=True, cap_last=True, corner_r=0.0, seg=4):
    """사각 루프 [(hx, hy, z), ...]를 순서대로 이어 붙인 관 모양 메쉬. corner_r>0이면 모서리를 둥글게."""
    def rect_pts(hx, hy):
        if corner_r <= 0:
            return np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        r = min(corner_r, hx * 0.9, hy * 0.9)
        cs = [(hx - r, -hy + r, -np.pi / 2), (hx - r, hy - r, 0), (-hx + r, hy - r, np.pi / 2), (-hx + r, -hy + r, np.pi)]
        pts = []
        for cx, cy, a0 in cs:
            for t in np.linspace(a0, a0 + np.pi / 2, seg + 1):
                pts.append((cx + r * np.cos(t), cy + r * np.sin(t)))
        return np.array(pts)
    rings = [np.c_[rect_pts(hx, hy), np.full(len(rect_pts(hx, hy)), z)] for hx, hy, z in loops]
    n = len(rings[0]); V = np.concatenate(rings); F = []
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            c, d = a + n, b + n
            F += [[a, b, d], [a, d, c]]
    for idx, cap in ((0, cap_first), (len(rings) - 1, cap_last)):
        if cap:
            ctr = len(V); V = np.vstack([V, [0, 0, rings[idx][0, 2]]])
            for i in range(n):
                F.append([ctr, idx * n + (i + 1) % n, idx * n + i] if idx == 0 else [ctr, idx * n + i, idx * n + (i + 1) % n])
    return V, np.array(F), None


def yellow_box(cfg):
    """박스 외곽(윗면) 0.38×0.238, 높이 0.105, 내부(윗면) 0.34×0.196.
    사진 기준 추정: 립 높이 0.015, 립 아래 몸통 외곽 0.36×0.218 → 바닥 외곽 0.34×0.200(테이퍼),
    내부 바닥 0.32×0.178, 바닥 두께 0.012."""
    b = cfg["box"]; H = b["height"]
    ox, oy = b["outer_x"] / 2, b["outer_y"] / 2; ix, iy = b["inner_x"] / 2, b["inner_y"] / 2
    loops = [(ox - 0.02, oy - 0.019, 0.0),      # 바닥 외곽
             (ox - 0.01, oy - 0.010, H - 0.015),  # 립 아래 몸통
             (ox, oy, H - 0.015),                # 립 아래면 외곽
             (ox, oy, H),                        # 립 윗면 외곽
             (ix, iy, H),                        # 내부 윗면
             (ix - 0.01, iy - 0.009, 0.012)]     # 내부 바닥
    return loft_rect_loops(loops, cap_first=True, cap_last=True, corner_r=0.012)


def can_profile(cfg):
    c = cfg["can"]; R = c["body_d"] / 2; Rt = c["top_d"] / 2; Hc = c["height"]
    # (r, z): 바닥 돔 → 몸통 → 넥(사진/영상 기준 0.148부터 테이퍼) → 립 → 뚜껑(약간 오목)
    return np.array([[0.0, 0.004], [0.022, 0.0], [0.0285, 0.0], [R, 0.009], [R, 0.148], [R - 0.0015, 0.152],
                     [Rt + 0.0015, 0.161], [Rt, 0.163], [Rt + 0.0008, 0.1645], [Rt + 0.0008, Hc], [Rt - 0.002, Hc],
                     [Rt - 0.003, Hc - 0.004], [0.0, Hc - 0.004]])


def revolve(profile, seg=48):
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V = []
    for r, z in profile:
        for t in th:
            V.append([r * np.cos(t), r * np.sin(t), z])
    V = np.array(V); F = []; n = seg
    for k in range(len(profile) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            c, d = a + n, b + n
            F += [[a, d, b], [a, c, d]]
    return V, np.array(F)


def can_mesh(cfg, crushed: int | None = None, seed=0):
    """crushed=None: 정상. 0: 몸통 전체가 잘게 구겨짐(사진 2 아래 줄 왼쪽 두 개). 1: 한쪽이 눌려 납작 + 비스듬한 찌그러짐.
    변형 0은 2026-12-03 수정: 이전에는 가운데 18% 전체 잘록 + 큰 접힘 14개로 아령 모양이었다.
    지금은 작은 접힘 60개(안쪽 위주, 일부 바깥 볼록)를 몸통 전체에 흩뿌리고, 전체 폭 감소는 5% 정도다."""
    prof = can_profile(cfg)
    if crushed is not None:  # 몸통 구간을 촘촘하게
        nb = 56 if crushed == 0 else 24
        body = np.c_[np.full(nb, prof[4, 0]), np.linspace(0.012, 0.146, nb)]
        prof = np.vstack([prof[:4], body, prof[5:]])
    V, F = revolve(prof, 128 if crushed == 0 else 64)
    if crushed is None:
        return V, F, None
    rng = np.random.default_rng(seed + 11 * crushed)
    R = cfg["can"]["body_d"] / 2; z = V[:, 2]; th = np.arctan2(V[:, 1], V[:, 0]); r = np.hypot(V[:, 0], V[:, 1])
    body = np.clip(np.sin(np.pi * np.clip((z - 0.01) / 0.14, 0, 1)), 0, 1)  # 끝단 고정, 가운데 최대
    if crushed == 0:
        body = np.clip((z - 0.008) / 0.02, 0, 1) * np.clip((0.15 - z) / 0.02, 0, 1)  # 몸통 전체, 끝단만 고정
        k = np.zeros_like(r)
        for i in range(60):  # 작은 무작위 접힘. 1/4은 바깥으로 볼록
            a, zc = rng.uniform(0, 2 * np.pi), rng.uniform(0.02, 0.14)
            w, aw = rng.uniform(0.004, 0.012), rng.uniform(0.25, 0.6)  # 높이 폭, 각도 폭(rad)
            amp = rng.uniform(0.04, 0.12) * (-0.5 if i % 4 == 0 else 1.0)
            dth = np.angle(np.exp(1j * (th - a)))
            k += amp * np.exp(-((z - zc) / w) ** 2 - (dth / aw) ** 2)
        scale = 1 - np.clip(k, -0.05, 0.22) * body
        scale *= 1 - 0.05 * body
        bend = 0.003 * body
    else:
        flat = 1 - 0.30 * body * np.abs(np.cos(th)) ** 1.5  # x 방향으로 눌림
        dent = 1 - 0.25 * body * np.exp(-((z - 0.06 - 0.05 * np.sin(th)) / 0.012) ** 2)
        noise = 1 - 0.04 * body * rng.standard_normal(len(z))
        scale = flat * dent * noise
        bend = 0.004 * body
    s = np.where(r > 1e-6, scale, 1.0)
    V = np.c_[V[:, 0] * s + bend, V[:, 1] * s, z]
    return V, F, None


def conveyor_rollers(n=30, pitch=0.068, x_start=-0.06, curve_deg_total=35.0, length=0.58, y_center=0.30, z_top=-0.015, r=0.029):
    """정적 롤러 배치. 테이블 왼쪽(x<0)에서 -x 방향으로 이어지며 서서히 휘어진다(사진 1·3, 영상 기준).
    반환: [(center xyz, yaw_rad(롤러 축이 +y에서 돌아간 각), length, radius), ...]"""
    out = []; x, y, yaw = x_start, y_center, 0.0
    dyaw = np.radians(curve_deg_total) / max(n - 12, 1)
    for i in range(n):
        out.append(((x, y, z_top - r), yaw, length, r))
        if i >= 12:  # 앞쪽 12개는 직선, 이후 휘어짐
            yaw += dyaw
        x -= pitch * np.cos(yaw); y += pitch * np.sin(yaw) * 1.5
    return out
