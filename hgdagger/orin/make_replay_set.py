"""재생 점검 자료: 학습 캐시의 검증 에피소드 연속 프레임 → 실기 left_image 와 비슷한 크기의 JPEG + state + action.

.venv/bin/python hgdagger/orin/make_replay_set.py <cache_dir> <out.npz> --episodes 9 19 --frames 900 --target-kb 30.6
"""
import argparse
import ast
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cache", type=Path); ap.add_argument("out")
ap.add_argument("--episodes", type=int, nargs="+", default=[9, 19])
ap.add_argument("--frames", type=int, default=900)
ap.add_argument("--target-kb", type=float, default=30.6, help="실기 left_image JPEG 중간값 (12/4 S0 로그)")
a = ap.parse_args()
meta = json.loads((a.cache / "meta.json").read_text())
eps = meta["episodes"]; eps = ast.literal_eval(eps) if isinstance(eps, str) else eps
H, W = meta["image_hw"]
frames = np.load(a.cache / "frames.npy", mmap_mode="r")
state, action = np.load(a.cache / "state.npy"), np.load(a.cache / "action.npy")


def enc(rgb, q):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


e0 = next(e for e in eps if e["episode"] == a.episodes[0])
probe = [frames[e0["start"] + i] for i in range(0, a.frames, max(1, a.frames // 20))]
q = min(range(50, 100), key=lambda q: abs(np.median([len(enc(f, q)) for f in probe]) / 1024 - a.target_kb))
jpgs, ep_id, idx = [], [], []
for ep in a.episodes:
    e = next(x for x in eps if x["episode"] == ep)
    n = min(a.frames, e["length"])
    for i in range(n):
        jpgs.append(enc(frames[e["start"] + i], q)); ep_id.append(ep); idx.append(e["start"] + i)
idx = np.asarray(idx)
sizes = np.array([len(j) for j in jpgs])
offs = np.concatenate([[0], np.cumsum(sizes)])
np.savez(a.out, jpeg=np.frombuffer(b"".join(jpgs), np.uint8), offs=offs, episode=np.asarray(ep_id), cache_index=idx,
         state=state[idx].astype(np.float32), action=action[idx].astype(np.float32), quality=q, image_hw=np.asarray([H, W]),
         joints=np.asarray(meta["joints"]))
print(f"quality {q}, {len(jpgs)} frames, jpeg median {np.median(sizes) / 1024:.1f} KB, total {offs[-1] / 2**20:.1f} MB -> {a.out}")
