"""캔 랜덤 배치 (Isaac 없이 동작하는 순수 numpy).

캔 발자국(위에서 본 모양): 서 있는 캔 = 원(r=0.035), 누운 캔 = 캡슐(축 길이 0.167, 반지름 0.035).
두 발자국 사이 '표면 간 거리' ≥ min_clearance 를 강제한다.
배치 영역 = 시연 영역(region_xy, 캔 중심) ∩ 워크스페이스(config/workspace.json, waist_y ±45° 경우)
          ∩ 테이블(가장자리 여유) − 박스(여유).
시연 영역 기본값: 시연에서 캔을 집은 TCP 위치(tools/demo_can_positions.py, 48회, 2026-12-04 실측 베이스) x 0.727–1.036, y 0.051–0.343 m에
여유 3 cm를 더한 사각형. None이면 제한 없음(이전 동작).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/scene.json").read_text())

# 그리퍼: cococo 2026-12-02판 gap = 0.048 + 0.08 sin(q), q ≤ 0.9303 rad → 최대 0.1121 m
# (measurements.json fk_endpoint_width 112.15 mm; 옛 v2 는 q ≤ 0.998 → 0.1152 m). 손가락(et) 두께 0.021 m
GRIPPER_MAX_GAP = 0.0480077650261712 + 0.08 * np.sin(0.930260491313)
JAW_THICKNESS = 0.021


@dataclass
class PlacementParams:
    n_normal: int = 4                 # 정상 캔 (고정 4)
    n_crushed: int = 2                # 찌그러진 캔 (고정 2)
    n_standing: int = 4               # 서 있는 캔 수 (나머지는 누움). 0~6
    standing_normal_first: bool = True  # 서 있는 캔을 정상 캔부터 배정 (False면 무작위)
    min_clearance: float = round((GRIPPER_MAX_GAP - CFG["can"]["body_d"]) / 2 + JAW_THICKNESS + 0.01, 4)
    table_margin: float = 0.03        # 테이블 가장자리와의 최소 거리(발자국 기준)
    box_margin: float = 0.05          # 박스 외곽과의 최소 거리(발자국 기준)
    workspace_case: str = "waist_y_pm45"
    region_xy: tuple | None = (0.697, 1.066, 0.021, 0.373)  # (x0, x1, y0, y1) m, 캔 중심 기준 (2026-12-04 실측 베이스로 재계산)
    lying_yaw_range_deg: tuple = (70.0, 110.0)  # 누운 캔 yaw 균일 랜덤. 2026-12-11: 학습 데이터처럼 화면 위아래(로봇 앞뒤, +y 축)로 길게 ±20° (이전 0~180)
    lying_min_y: float = 0.20         # 누운 캔 중심 y 최소 [m] (로봇에서 먼 쪽 = +y). 2026-12-11: 누운 캔이 로봇에 너무 가까우면 안 됨 (0.114 는 너무 가까움, 실측 L 은 0.27)
    max_tries: int = 2000             # 한 번 배치 시도에서 캔 위치 샘플 최대 횟수
    restarts: int = 50                # 막히면 처음부터 다시 배치하는 최대 횟수
    seed: int | None = None


@dataclass
class CanPose:
    kind: str          # normal | crushed
    variant: int       # crushed 메쉬 변형 번호 (normal은 0)
    standing: bool
    x: float
    y: float
    yaw: float         # rad. 누운 캔: 캔 축 방향
    extra: dict = field(default_factory=dict)


def _seg(p):
    """발자국 → (선분 끝점 a, b, 반지름)."""
    r = CFG["can"]["body_d"] / 2
    c = np.array([p.x, p.y])
    if p.standing:
        return c, c, r
    half = (CFG["can"]["height"] - 2 * r) / 2
    d = np.array([np.cos(p.yaw), np.sin(p.yaw)]) * half
    return c - d, c + d, r


def _seg_dist(a, b, c, d):
    def pt_seg(p, s0, s1):
        v = s1 - s0; L = v @ v
        t = 0.0 if L < 1e-12 else np.clip((p - s0) @ v / L, 0, 1)
        return np.linalg.norm(p - (s0 + t * v))
    # 교차 검사
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    if (ccw(a, c, d) * ccw(b, c, d) < 0) and (ccw(a, b, c) * ccw(a, b, d) < 0):
        return 0.0
    return min(pt_seg(a, c, d), pt_seg(b, c, d), pt_seg(c, a, b), pt_seg(d, a, b))


def clearance(p, q):
    a, b, r1 = _seg(p); c, d, r2 = _seg(q)
    return _seg_dist(a, b, c, d) - r1 - r2


class Region:
    def __init__(self, params: PlacementParams):
        ws = json.loads((ROOT / "config/workspace.json").read_text())[params.workspace_case]
        self.occ = np.array(ws["occupancy"], bool)  # [iy, ix]
        self.res = ws["grid_res_m"]
        self.p = params
        t = CFG["table"]; b = CFG["box"]
        self.tx, self.ty = t["size_x"], t["size_y"]
        self.box = (b["corner_xy"][0], b["corner_xy"][1], b["corner_xy"][0] + b["outer_x"], b["corner_xy"][1] + b["outer_y"])

    def reachable(self, x, y):
        ix, iy = int(x // self.res), int(y // self.res)
        return 0 <= iy < self.occ.shape[0] and 0 <= ix < self.occ.shape[1] and self.occ[iy, ix]

    def ok(self, pose: CanPose):
        a, b, r = _seg(pose)
        m = self.p.table_margin + r
        for e in (a, b):
            if not (m <= e[0] <= self.tx - m and m <= e[1] <= self.ty - m):
                return False
        # 박스(여유 포함)와 캡슐 거리
        x0, y0, x1, y1 = self.box
        for t in np.linspace(0, 1, 9):
            e = a + (b - a) * t
            dx = max(x0 - e[0], 0, e[0] - x1); dy = max(y0 - e[1], 0, e[1] - y1)
            if np.hypot(dx, dy) < r + self.p.box_margin:
                return False
        if self.p.region_xy is not None:
            rx0, rx1, ry0, ry1 = self.p.region_xy
            if not (rx0 <= pose.x <= rx1 and ry0 <= pose.y <= ry1):
                return False
        return self.reachable(pose.x, pose.y)


def sample(params: PlacementParams) -> list[CanPose]:
    n = params.n_normal + params.n_crushed  # 2026-12-11: 6개 고정 → 1~6개 (예: 서 있는 정상 캔 4개만)
    assert 1 <= n <= 6 and 0 <= params.n_standing <= n
    rng = np.random.default_rng(params.seed)
    region = Region(params)
    for _ in range(params.restarts):
        try:
            return _sample_once(params, rng, region)
        except RuntimeError:
            continue
    raise RuntimeError(f"배치 실패: {params.restarts}회 재시작 모두 실패 (min_clearance={params.min_clearance}, region_xy={params.region_xy})")


def _sample_once(params: PlacementParams, rng, region) -> list[CanPose]:
    kinds = [("normal", 0)] * params.n_normal + [("crushed", i % 2) for i in range(params.n_crushed)]
    if params.standing_normal_first:
        order = list(range(params.n_normal + params.n_crushed))
    else:
        order = list(rng.permutation(params.n_normal + params.n_crushed))
    standing = set(order[:params.n_standing])
    poses: list[CanPose] = []
    tries = 0
    for i, (kind, var) in enumerate(kinds):
        while True:
            tries += 1
            if tries > params.max_tries:
                raise RuntimeError(f"배치 실패: {params.max_tries}회 시도 초과 (min_clearance={params.min_clearance})")
            st = i in standing
            yaw = rng.uniform(0, 2 * np.pi) if st else np.radians(rng.uniform(*params.lying_yaw_range_deg))
            xr = params.region_xy or (0, region.tx, 0, region.ty)
            y0 = xr[2] if st else max(xr[2], params.lying_min_y)
            p = CanPose(kind, var, st, rng.uniform(xr[0], xr[1]), rng.uniform(y0, xr[3]), float(yaw))
            if region.ok(p) and all(clearance(p, q) >= params.min_clearance for q in poses):
                poses.append(p); break
    return poses


def params_table() -> dict:
    p = PlacementParams()
    d = asdict(p)
    d["_derived"] = dict(gripper_max_gap_m=round(float(GRIPPER_MAX_GAP), 4), jaw_thickness_m=JAW_THICKNESS,
                         min_clearance_formula="(gripper_max_gap - can_d)/2 + jaw_thickness + 0.01",
                         standing_can_center_distance_min_m=round(CFG["can"]["body_d"] + p.min_clearance, 4))
    return d


if __name__ == "__main__":
    print(json.dumps(params_table(), indent=1, ensure_ascii=False))
    for s in range(3):
        print([(c.kind, c.standing, round(c.x, 3), round(c.y, 3), round(np.degrees(c.yaw))) for c in sample(PlacementParams(seed=s, n_standing=3))])
