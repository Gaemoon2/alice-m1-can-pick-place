"""오른팔 도달 가능 영역 (몬테카를로). 베이스 = 현장 실측 (scene.json robot.corner_xy, 2026-12-04), 허리 pitch·머리 = 초기 자세 고정.

- 관절 범위: joint_limit.yaml (±inf 는 ±180°)
- TCP: r_new_tool0 (그리퍼 기준 0.1966 m 앞, 손가락 끝 부근)
- 캔 그립 높이 대역: TCP z ∈ [0.055, 0.192] m = 시연 48회 실제 집기 높이 범위 (results/demo_can_positions.json pick_z_range, 2026-12-04. 이전 [0.02, 0.14])
- 테이블 충돌 근사: 손목(right_arm_link_7)·팔꿈치(right_arm_link_4) z > TCP z, 팔꿈치 z > 0.05
- 두 경우: waist_y = 초기값 고정 / waist_y ∈ ±45°
출력: config/workspace.json, workspace.png (위에서 본 x-y 산점 + 테이블·박스)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from project_overlay import CFG, base_pose  # noqa: E402
from urdf_fk import Robot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIM = {"r_sh_p": (-180, 180), "r_sh_r": (-180, 15), "r_sh_y": (-80, 80), "r_el_p": (-120, 0),
       "r_wr_y": (-80, 80), "r_wr_p": (-40, 40), "r_wr_r": (-20, 90)}
Z_BAND = (0.055, 0.192)  # 시연 집기 높이 범위 (demo_can_positions.json pick_z_range)


def sample(robot, Tb, q0, n, waist_free, rng):
    q = dict(q0)
    for k, (lo, hi) in LIM.items():
        q[k] = np.radians(rng.uniform(lo, hi, n))
    if waist_free:
        q["waist_y"] = np.radians(rng.uniform(-45, 45, n))
    tcp = robot.link_pose_batch("r_new_tool0", q, Tb)[:, :3, 3]
    wr = robot.link_pose_batch("right_arm_link_7", q, Tb)[:, :3, 3]
    el = robot.link_pose_batch("right_arm_link_4", q, Tb)[:, :3, 3]
    ok = (tcp[:, 2] >= Z_BAND[0]) & (tcp[:, 2] <= Z_BAND[1]) & (wr[:, 2] > tcp[:, 2]) & (el[:, 2] > tcp[:, 2]) & (el[:, 2] > 0.05)
    return tcp[ok]


def summarize(P, cfg):
    t = cfg["table"]
    on = P[(P[:, 0] >= 0) & (P[:, 0] <= t["size_x"]) & (P[:, 1] >= 0) & (P[:, 1] <= t["size_y"])]
    res = 0.02
    xs = np.arange(0, t["size_x"] + 1e-9, res); ys = np.arange(0, t["size_y"] + 1e-9, res)
    H, _, _ = np.histogram2d(on[:, 0], on[:, 1], bins=[xs, ys])
    occ = H > 0
    rows = []
    for j in range(occ.shape[1]):
        cols = np.where(occ[:, j])[0]
        if len(cols):
            rows.append(dict(y=[round(ys[j], 3), round(ys[j + 1], 3)], x=[round(xs[cols.min()], 3), round(xs[cols.max() + 1], 3)]))
    return dict(points_on_table=int(len(on)),
                x_range=[round(float(on[:, 0].min()), 3), round(float(on[:, 0].max()), 3)] if len(on) else None,
                y_range=[round(float(on[:, 1].min()), 3), round(float(on[:, 1].max()), 3)] if len(on) else None,
                per_y_band_x_range=rows, grid_res_m=res, occupancy=occ.astype(int).T.tolist())


def main():
    rng = np.random.default_rng(0)
    robot = Robot()
    Tb = base_pose(CFG)  # 실측 베이스
    corner = CFG["robot"]["corner_xy"]
    q0 = dict(CFG["robot"]["initial_pose_rad"])
    out = dict(base=f"measured (scene.json robot.corner_xy={corner}, yaw {CFG['robot']['yaw_deg']})", initial_pose=CFG["robot"].get("initial_pose_source"), z_band_m=Z_BAND, tcp="r_new_tool0", joint_limits_deg=LIM)
    pts = {}
    for name, free in [("waist_y_fixed", False), ("waist_y_pm45", True)]:
        P = np.concatenate([sample(robot, Tb, q0, 400_000, free, rng) for _ in range(10)])
        pts[name] = P
        out[name] = summarize(P, CFG)
        print(name, out[name]["points_on_table"], out[name]["x_range"], out[name]["y_range"])
    (ROOT / "config/workspace.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / "config/workspace_points.npz", **{k: v[::5] for k, v in pts.items()})

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    b = CFG["box"]; t = CFG["table"]
    for ax, (name, P) in zip(axs, pts.items()):
        S = P[::3]
        ax.scatter(S[:, 0] * 100, S[:, 1] * 100, s=0.3, c=S[:, 2] * 100, cmap="viridis", alpha=0.4, rasterized=True)
        ax.add_patch(Rectangle((0, 0), t["size_x"] * 100, t["size_y"] * 100, fill=False, ec="saddlebrown", lw=2, label="table"))
        ax.add_patch(Rectangle(np.array(b["corner_xy"]) * 100, b["outer_x"] * 100, b["outer_y"] * 100, fill=False, ec="orange", lw=2, label="box"))
        ax.plot(corner[0] * 100, corner[1] * 100, "k+", ms=10, label="base corner (measured)")
        ax.set_title(f"right arm TCP reach, z∈[{Z_BAND[0]*100:.0f},{Z_BAND[1]*100:.0f}] cm — {name}")
        ax.set_xlim(-20, 140); ax.set_ylim(-40, 80); ax.set_aspect("equal"); ax.set_xlabel("x (cm)"); ax.grid(alpha=.3)
    axs[0].set_ylabel("y (cm)"); axs[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "config/workspace.png", dpi=130)


if __name__ == "__main__":
    main()
