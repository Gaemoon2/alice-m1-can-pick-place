"""여러 에피소드 첫 프레임에서 로봇 베이스 배치(dx, dy, yaw)를 자동 피팅해 실측 (40, -4) cm와 비교.

방법: 노란 박스 실루엣(노란색 마스크 → 가장 큰 윤곽 채움)과, 박스(가정 위치 corner_xy 고정)를
각 에피소드 첫 프레임 관절값으로 FK한 head 카메라에 투영한 실루엣의 IoU를 최대화한다.
박스를 기준으로 로봇을 맞추므로 결과는 "박스 대비 로봇 위치"다. 박스가 실제로 옮겨졌다면 그만큼 섞인다.
ep6은 수동 랜드마크 피팅(camera_fit.json)과 비교해 방법을 검증한다.

Usage: .venv/bin/python sim_m1/tools/fit_base_multi.py [--episodes 6 10 11 ...]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from project_overlay import CFG, base_pose, camera, project  # noqa: E402
from urdf_fk import Robot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DS = Path.home() / "gyeongmun/data/lerobot_can_box_waist_head_20261127"
NAMES = json.loads((DS / "meta/info.json").read_text())["features"]["observation.state"]["names"][0]
W, H = 640, 360


def box_corners():
    b = CFG["box"]; x0, y0 = b["corner_xy"]; L, Wd, Hh = b["outer_x"], b["outer_y"], b["height"]
    bl, bw = 0.34, 0.20  # 바닥 외곽 (assets_gen 추정값과 동일)
    cx, cy = x0 + L / 2, y0 + Wd / 2
    top = [(x0, y0, Hh), (x0 + L, y0, Hh), (x0 + L, y0 + Wd, Hh), (x0, y0 + Wd, Hh)]
    bot = [(cx + sx * bl / 2, cy + sy * bw / 2, 0.0) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    return np.array(top + bot)


def yellow_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (18, 120, 120), (35, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    out = np.zeros_like(m); cv2.drawContours(out, [cv2.convexHull(c)], -1, 255, -1)
    return out > 0


def frame0(ep):
    cap = cv2.VideoCapture(str(DS / f"videos/chunk-000/observation.images.left_view/episode_{ep:06d}.mp4"))
    ok, f = cap.read(); cap.release(); assert ok
    s = pd.read_parquet(DS / f"data/chunk-000/episode_{ep:06d}.parquet")["observation.state"].iloc[0]
    q = dict(zip(NAMES, map(float, s)))
    q["r_new_input_bevel_joint"] = -q["r_gripper"]
    return f, q


def silhouette(p, robot, q, K, P):
    Tb = base_pose(CFG, CFG["robot"]["yaw_deg"] + p[2], p[0], p[1], 0.0)
    Tc = robot.link_pose(CFG["camera"]["link"], q, Tb)
    uv, ok = project(K, Tc, P)
    m = np.zeros((H * 2, W * 2), np.uint8)  # 화면 밖으로 일부 나가도 되게 여유
    if ok.all():
        cv2.fillConvexPoly(m, cv2.convexHull(((uv + [W / 2, H / 2]) * 4).round().astype(np.int32)), 1, shift=2)
    return m[H // 2:H // 2 + H, W // 2:W // 2 + W] > 0


def fit(ep, robot, K, P):
    img, q = frame0(ep)
    obs = yellow_mask(img)

    def loss(p):
        s = silhouette(p, robot, q, K, P)
        return 1 - (s & obs).sum() / max((s | obs).sum(), 1)

    best = None
    for x0 in [(-0.2, 0.08, 1.4), (0, 0, 0), (-0.1, 0.04, 0), (-0.3, 0.1, 2)]:
        r = minimize(loss, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=np.array(x0) + np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0, 0, 2]]),
                                  xatol=1e-4, fatol=1e-5, maxiter=600))
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    r = CFG["robot"]; yaw = r["yaw_deg"] + p[2]
    Tb = base_pose(CFG, yaw, p[0], p[1])
    corner = (Tb @ np.r_[r["base_front_x"], r["base_half_y"], r["base_joint_z"], 1])[:2]
    Tc = robot.link_pose(CFG["camera"]["link"], q, Tb)
    # 시각화
    vis = img.copy(); vis[obs] = (0.5 * vis[obs] + [0, 0, 127]).astype(np.uint8)
    s = silhouette(p, robot, q, K, P).astype(np.uint8)
    cs, _ = cv2.findContours(s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (255, 0, 255), 2)
    s0 = silhouette([0, 0, 0], robot, q, K, P).astype(np.uint8)
    cs0, _ = cv2.findContours(s0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs0, -1, (255, 255, 0), 1)
    cv2.putText(vis, f"ep{ep} corner=({corner[0]*100:.1f},{corner[1]*100:.1f})cm yaw={yaw:.1f} IoU={1-best.fun:.3f}",
                (8, 22), 0, 0.55, (0, 0, 255), 2)
    return dict(episode=ep, corner_cm=np.round(corner * 100, 1).tolist(), yaw_deg=round(float(yaw), 2),
                iou=round(float(1 - best.fun), 4), camera_world_m=np.round(Tc[:3, 3], 4).tolist(),
                waist_y_deg=round(np.degrees(q["waist_y"]), 1), head_p_deg=round(np.degrees(q["head_p"]), 1),
                waist_pitch_deg=round(np.degrees(q["waist_upper_pitch"]), 1)), vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, nargs="+", default=[6] + list(range(10, 26)))
    a = ap.parse_args()
    robot = Robot(); K = camera(CFG); P = box_corners()
    rows, tiles = [], []
    for ep in a.episodes:
        r, vis = fit(ep, robot, K, P); rows.append(r); tiles.append(cv2.resize(vis, (480, 270)))
        print(json.dumps(r, ensure_ascii=False), flush=True)
    ten = [r for r in rows if r["episode"] >= 10]
    C = np.array([r["corner_cm"] for r in ten]); Y = np.array([r["yaw_deg"] for r in ten])
    meas = np.array(CFG["robot"]["corner_xy"]) * 100
    summ = dict(episodes_ge10=len(ten), corner_mean_cm=C.mean(0).round(1).tolist(), corner_std_cm=C.std(0).round(1).tolist(),
                corner_min_cm=C.min(0).round(1).tolist(), corner_max_cm=C.max(0).round(1).tolist(),
                yaw_mean_deg=round(float(Y.mean()), 2), yaw_std_deg=round(float(Y.std()), 2),
                measured_corner_cm=meas.round(1).tolist(), diff_mean_minus_measured_cm=(C.mean(0) - meas).round(1).tolist())
    print(json.dumps(summ, ensure_ascii=False))
    # 시뮬 기본 배치: ep10–25 평균. corner = 실측 corner + (dx, dy) 이므로 dx, dy는 yaw와 무관
    d = (C.mean(0) - meas) / 100
    (ROOT / "config/base_placement.json").write_text(json.dumps(dict(
        source="fit_base_multi.py: ep10-25 첫 프레임 박스 실루엣 피팅 평균", corner_xy_m=np.round(C.mean(0) / 100, 4).tolist(),
        yaw_deg=round(float(Y.mean()), 3), base_dx_m=round(float(d[0]), 4), base_dy_m=round(float(d[1]), 4)), indent=1, ensure_ascii=False))
    (ROOT / "results/base_fit_multi.json").write_text(json.dumps(dict(summary=summ, episodes=rows), indent=1, ensure_ascii=False))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(ROOT / "results/base_fit_multi.jpg"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


if __name__ == "__main__":
    main()
