"""TraceVLA식 궤적 오버레이: 관절 state → URDF FK(r_new_tool0) → head 카메라 투영 → 최근 N프레임 궤적을 영상 위에 그림.

카메라와 그리퍼가 모두 로봇에 붙어 있어 베이스 배치와 무관하다(카메라 좌표계에서 직접 계산).

Usage:
  .venv/bin/python act/trace_overlay.py --data data/pickplace_1204_real_v2_invgrip --ep 3 \
      --out runs/trace_overlay/ep3 [--hist 45] [--stride 1]
출력: <out>_side.mp4 (원본 | 궤적), <out>_sheet.jpg (일정 간격 프레임 모음)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim_m1/tools"))
from urdf_fk import Robot  # noqa: E402

CAM = json.loads((ROOT / "sim_m1/config/scene.json").read_text())["camera"]
K = np.array([[CAM["fx"], 0, CAM["cx"]], [0, CAM["fy"], CAM["cy"]], [0, 0, 1.0]])


def load(data, ep):
    info = json.loads((data / "meta/info.json").read_text())
    names = info["features"]["observation.full_state"]["names"][0]
    df = pd.read_parquet(data / f"data/chunk-000/episode_{ep:06d}.parquet")
    fs = np.stack(df["observation.full_state"].to_numpy())
    vid = data / f"videos/chunk-000/observation.images.left_view/episode_{ep:06d}.mp4"
    return names, fs, vid


def tool_in_cam(names, fs, link="r_new_tool0"):
    robot = Robot()
    q = {n: fs[:, i] for i, n in enumerate(names) if n in robot.joints}
    Tt = robot.link_pose_batch(link, q)
    Tc = robot.link_pose_batch(CAM["link"], q)
    p = np.einsum("nij,nj->ni", np.linalg.inv(Tc), Tt[:, :, 3])[:, :3]  # (N,3) 카메라 좌표
    uv = (K @ p.T).T
    return uv[:, :2] / uv[:, 2:3], p[:, 2]


def draw_trace(img, uv, z, t, hist, grip=None):
    out = img.copy()
    s = max(0, t - hist)
    pts = uv[s:t + 1]
    n = len(pts)
    for i in range(n - 1):
        if z[s + i] <= 0.02 or z[s + i + 1] <= 0.02:
            continue
        a = (i + 1) / n  # 0(오래됨)→1(현재)
        color = (int(255 * (1 - a)), int(255 * a), 255)  # 파랑빛 → 노랑
        cv2.line(out, tuple(np.round(pts[i]).astype(int)), tuple(np.round(pts[i + 1]).astype(int)),
                 color, max(1, int(1 + 3 * a)), cv2.LINE_AA)
    if z[t] > 0.02:
        c = tuple(np.round(uv[t]).astype(int))
        col = (0, 0, 255) if (grip is not None and grip[t] < 0.2) else (0, 255, 0)  # 빨강=닫힘, 초록=열림
        cv2.circle(out, c, 5, col, 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/pickplace_1204_real_v2_invgrip")
    ap.add_argument("--ep", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hist", type=int, default=45, help="궤적 길이(프레임, 30fps)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--sheet-n", type=int, default=8)
    a = ap.parse_args()

    names, fs, vid = load(a.data, a.ep)
    uv, z = tool_in_cam(names, fs)
    grip = fs[:, names.index("r_gripper")]
    cap = cv2.VideoCapture(str(vid))
    N = len(fs) if not a.max_frames else min(len(fs), a.max_frames)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    W, H = CAM["width"], CAM["height"]
    vw = cv2.VideoWriter(str(a.out) + "_side.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W * 2, H))
    sheet_idx = set(np.linspace(a.hist, N - 1, a.sheet_n).astype(int))
    sheet = []
    for t in range(N):
        ok, frame = cap.read()
        if not ok:
            print("영상 프레임 부족", t); break
        tr = draw_trace(frame, uv, z, t, a.hist, grip)
        side = np.hstack([frame, tr])
        cv2.putText(side, f"ep{a.ep} t={t}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        vw.write(side)
        if t in sheet_idx:
            cv2.putText(tr, f"t={t}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            sheet.append(tr)
    vw.release()
    rows = [np.hstack(sheet[i:i + 2]) for i in range(0, len(sheet) - 1, 2)]
    cv2.imwrite(str(a.out) + "_sheet.jpg", np.vstack(rows))
    inside = ((uv[:N, 0] >= 0) & (uv[:N, 0] < W) & (uv[:N, 1] >= 0) & (uv[:N, 1] < H) & (z[:N] > 0)).mean()
    print(f"frames {N}, 화면 안 비율 {inside:.2f}, 출력 {a.out}_side.mp4 / _sheet.jpg")


if __name__ == "__main__":
    main()
