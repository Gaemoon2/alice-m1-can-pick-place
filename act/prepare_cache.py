"""LeRobot(_grip) 데이터셋 → ACT 학습용 numpy 캐시.

호스트 .venv(pandas, pyarrow, opencv)에서 실행한다. 학습 컨테이너에는 pyarrow가 없다.
출력:
  frames.u8    (N, H, W, 3) uint8 RGB memmap (영상 원본 해상도 그대로, 리사이즈 없음)
  state.npy    (N, 9) float32 rad
  action.npy   (N, 9) float32 rad
  episode.npy  (N,) int32   새 에피소드 번호
  frame.npy    (N,) int32   에피소드 내 프레임 번호
  meta.json    관절 이름·원래 인덱스·에피소드 범위·원래 에피소드 번호
Usage: .venv/bin/python act/prepare_cache.py <dataset_root> <out_dir> [--segments seg.json]
  --segments: HG-DAgger 교정 구간만 캐시에 넣는다(`hgdagger/segment.py` 출력).
              구간 하나 = 캐시 에피소드 하나 → chunk 가 구간 밖(ACT 조종 프레임)으로 넘어가지 않는다(패딩·mask).
              meta.episodes[*] 에 출처(원본 에피소드, 시작 프레임, 라운드, ckpt)를 남긴다.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# 정책이 다루는 관절: 오른팔 7 + r_gripper + waist_y
JOINTS = ["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper", "waist_y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--segments", type=Path, default=None)
    ap.add_argument("--episodes", type=int, nargs="*", default=None,
                    help="이 데이터셋 에피소드 번호만 캐시에 넣는다 (예: --episodes $(seq 2 23))")
    args = ap.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=False)
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"][0]
    assert names == info["features"]["action"]["names"][0]
    idx = [names.index(j) for j in JOINTS]
    episodes = [json.loads(l) for l in (root / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    ep_map = json.loads((root / "meta/episode_map.json").read_text())["new_to_orig"]
    if args.episodes is not None:
        assert not args.segments, "--episodes 와 --segments 는 같이 쓰지 않는다"
        have = {e["episode_index"] for e in episodes}
        assert set(args.episodes) <= have, sorted(set(args.episodes) - have)
        episodes = [e for e in episodes if e["episode_index"] in set(args.episodes)]
    if args.segments:   # 교정 구간: (원본 에피소드, start, end) 를 새 에피소드로
        seg = json.loads(args.segments.read_text())
        episodes = [dict(episode_index=s["episode"], length=s["end"] - s["start"], start_frame=s["start"],
                         segment=dict(round=s.get("round"), ckpt=s.get("ckpt"), raw=s.get("raw"), t_on=s.get("t_on")))
                    for s in seg["segments"]]
        assert episodes, "no segments"
    total = sum(e["length"] for e in episodes)
    vkey = "observation.images.left_view"
    h, w = info["features"][vkey]["shape"][1:] if info["features"][vkey]["shape"][0] == 3 else info["features"][vkey]["shape"][:2]
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(total, h, w, 3))
    states, actions, eps, fidx, ranges = [], [], [], [], []
    cursor = 0
    for new_i, e in enumerate(episodes):
        i = e["episode_index"]; f0 = e.get("start_frame", 0)
        df = pd.read_parquet(root / f"data/chunk-000/episode_{i:06d}.parquet")
        if "start_frame" in e:
            df = df.iloc[f0:f0 + e["length"]]
        s = np.stack(df["observation.state"].values)[:, idx].astype(np.float32)
        a = np.stack(df["action"].values)[:, idx].astype(np.float32)
        n = len(df)
        assert n == e["length"], (i, n, e["length"])
        assert np.isfinite(s).all() and np.isfinite(a).all()
        cap = cv2.VideoCapture(str(root / f"videos/chunk-000/{vkey}/episode_{i:06d}.mp4"))
        for _ in range(f0):   # 순차로 건너뜀 (seek 은 코덱에 따라 키프레임 오차가 있음)
            if not cap.grab():
                raise RuntimeError(f"episode {i}: video shorter than start {f0}")
        k = 0
        while k < n:
            ok, bgr = cap.read()
            if not ok:
                break
            frames[cursor + k] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            k += 1
        extra = cap.read()[0]
        cap.release()
        if k != n:
            raise RuntimeError(f"episode {i}: video {k} frames < parquet {n}")
        states.append(s); actions.append(a)
        ep_id = new_i if "start_frame" in e else i
        eps.append(np.full(n, ep_id, np.int32)); fidx.append(np.arange(f0, f0 + n, dtype=np.int32))
        r = dict(episode=ep_id, orig_episode=int(ep_map[str(i)]), start=cursor, length=n, video_has_extra_frames=bool(extra))
        if "start_frame" in e:
            r.update(source_episode=i, source_start_frame=f0, **e["segment"])
        ranges.append(r)
        cursor += n
        print(f"ep {ep_id} (src {i}, orig {ep_map[str(i)]}, from frame {f0}): {n} frames", flush=True)
    frames.flush()
    np.save(out / "state.npy", np.concatenate(states))
    np.save(out / "action.npy", np.concatenate(actions))
    np.save(out / "episode.npy", np.concatenate(eps))
    np.save(out / "frame.npy", np.concatenate(fidx))
    meta = dict(source=str(root), joints=JOINTS, source_indices=idx, units="rad", fps=info["fps"],
                image_hw=[int(h), int(w)], color="RGB", total_frames=total, episodes=ranges,
                gripper_convention=json.loads((root / "meta/gripper_convention.json").read_text()),
                segments=str(args.segments) if args.segments else None)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("done", total)


if __name__ == "__main__":
    main()
