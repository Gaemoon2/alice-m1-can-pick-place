"""실물 시연 영상 vs 시뮬 ACT 실행 영상(머리 카메라) 비교.
~/isaacsim/python.sh sim_m1/tools/compare_video.py <sim_run_dir> [--real-eps 4,7] [--sim-eps 0,1]
출력 (sim_run_dir 안):
  compare_phases.jpg : 행 = 동작 단계(시작 / 첫 닫힘 직전 / 닫힘 1 s 후 / 첫 열림 1 s 후), 열 = 실물 | 시뮬 ...
  compare_stats.json : 화면 밝기·대비·채도·선명도·채널 평균 (실물 전체 vs 시뮬 전체, 2 fps 샘플)
단계는 그리퍼 명령(action r_gripper)이 -0.4 를 넘는 첫 프레임 기준. 시뮬에서 한 번도 안 닫으면 해당 칸은 시간 비율로 대체.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT.parent / "data/lerobot_can_box_waist_head_20261127_grip"
ap = argparse.ArgumentParser(); ap.add_argument("run")
ap.add_argument("--real-eps", default="4,7"); ap.add_argument("--sim-eps", default="0,1")
args = ap.parse_args()
RUN = Path(args.run)
REAL = json.loads((ROOT / "results/arm_sysid/real_arm.json").read_text())
GI = REAL["names"].index("r_gripper")
FILE2EP = {v["file"]: k for k, v in REAL["eps"].items()}


def frames(path):
    c = cv2.VideoCapture(str(path)); out = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        out.append(f)
    return out


def phase_idx(cmd, n):
    c = np.asarray(cmd) > -0.4
    up = np.where(np.diff(c.astype(int)) == 1)[0] + 1
    dn = np.where(np.diff(c.astype(int)) == -1)[0] + 1
    k1 = int(up[0]) if len(up) else None
    k2 = int(dn[dn > k1][0]) if (k1 is not None and len(dn[dn > (k1 or 0)])) else None
    idx = [0, (k1 - 5) if k1 else n // 4, (k1 + 30) if k1 else n // 2, (k2 + 30) if k2 else 3 * n // 4]
    lab = ["start", "before close" if k1 else "25% (no close)", "close+1s" if k1 else "50%", "open+1s" if k2 else "75%"]
    return [min(max(i, 0), n - 1) for i in idx], lab


def stats(fr):
    s = fr[::15]
    hsv = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in s]; g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in s]
    return {"n": len(s), "brightness": float(np.mean([x.mean() for x in g])), "contrast": float(np.mean([x.std() for x in g])),
            "saturation": float(np.mean([h[..., 1].mean() for h in hsv])),
            "sharpness_lapvar": float(np.mean([cv2.Laplacian(x, cv2.CV_64F).var() for x in g])),
            "mean_bgr": np.mean([f.reshape(-1, 3).mean(0) for f in s], 0).round(1).tolist()}


cols, st = [], {"real": [], "sim": []}
for e in args.real_eps.split(","):
    fn = f"episode_{int(e):06d}.parquet"; ep = FILE2EP.get(fn)
    fr = frames(DS / f"videos/chunk-000/observation.images.left_view/episode_{int(e):06d}.mp4")
    cmd = np.asarray(REAL["eps"][ep]["cmd"])[:, GI] if ep else np.full(len(fr), -0.7)
    idx, lab = phase_idx(cmd, len(fr)); cols.append((f"REAL {ep or e}", [fr[i] for i in idx], [f"{l} t={i/30:.1f}s" for l, i in zip(lab, idx)]))
    st["real"].append(stats(fr))
for e in args.sim_eps.split(","):
    fr = frames(RUN / f"ep{e}_head.mp4")
    tr = np.load(RUN / f"ep{e}_trace.npy")  # (T, 18) = state9 + action9
    cmd = tr[:, 9 + 7] if len(tr) else np.full(len(fr), -0.7)
    if len(cmd) < len(fr):  # 이미지 없는 초기 스텝은 trace 에 없음 → 앞을 열림으로 채움
        cmd = np.concatenate([np.full(len(fr) - len(cmd), -0.7), cmd])
    idx, lab = phase_idx(cmd[:len(fr)], len(fr)); cols.append((f"SIM ep{e}", [fr[i] for i in idx], [f"{l} t={i/30:.1f}s" for l, i in zip(lab, idx)]))
    st["sim"].append(stats(fr))

W, H = 480, 270
rows = []
for r in range(4):
    cells = []
    for name, imgs, labs in cols:
        im = cv2.resize(imgs[r], (W, H))
        cv2.putText(im, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(im, labs[r], (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cells.append(im)
    rows.append(np.hstack(cells))
cv2.imwrite(str(RUN / "compare_phases.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
agg = {k: {m: float(np.mean([x[m] for x in v])) for m in ("brightness", "contrast", "saturation", "sharpness_lapvar")} for k, v in st.items()}
for k, v in st.items():
    agg[k]["mean_bgr"] = np.mean([x["mean_bgr"] for x in v], 0).round(1).tolist()
(RUN / "compare_stats.json").write_text(json.dumps({"per_video": st, "mean": agg}, indent=1))
print(json.dumps(agg, indent=1)); print("sheet:", RUN / "compare_phases.jpg")
