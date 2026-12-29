"""sim HG-DAgger 녹화(ep*_frames.npz + ep*_head.mp4) → LeRobot v2.0 데이터셋 (실기 `_grip` 데이터셋과 같은 키·순서).

Data Studio 녹화와 같은 의미로 채운다 (`docs/task2/data_flow.md`):
  observation.state = 측정 관절 (정책 9개는 sim 측정값, 나머지는 고정 자세)
  action 팔·waist_y = 텔레옵 IK 목표 (실기 filtered_joint_angle: on/off 와 무관하게 늘 존재)
  action r_gripper  = 실제로 나간 그리퍼 명령 (실기 AAM q_d)
  observation.full_state = state 21 + EEF 12 (실기처럼 0)
영상: mp4v (cv2로 읽힘). 실기는 libx264 — 캐시 단계는 cv2만 쓰므로 차이 없음.

.venv/bin/python hgdagger/sim_to_lerobot.py <run_dir> <out_dataset>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgdagger import joint_map as jm  # noqa: E402

NAMES21 = ["l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r", "l_gripper",
           "r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper",
           "head_y", "head_p", "waist_y", "waist_upper_pitch", "waist_lower_pitch"]
EEF = [f"{s}_eef_{a}" for s in ("left", "right") for a in ("x", "y", "z", "roll", "pitch", "yaw")]
REF = Path(__file__).resolve().parents[1] / "data/lerobot_can_box_waist_head_20261127_grip/meta"
GRIP_CONV = {"1127": dict(joint="r_gripper", unit="rad", range_rad=[-0.7, -0.08], revert=True, open=-0.7, close=-0.08),
             "1204": dict(joint="r_gripper", unit="rad", range_rad=[0.0, 0.7], revert=False, open=0.7, close=0.0)}


def to21(p9, hold):
    named = dict(hold); named.update(dict(zip(jm.POLICY_JOINTS, p9)))
    named.setdefault("l_gripper", 0.0)
    return [float(named.get(n, 0.0)) for n in NAMES21]


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    (out / "meta").mkdir(); (out / "data/chunk-000").mkdir(parents=True)
    vdir = out / "videos/chunk-000/observation.images.left_view"; vdir.mkdir(parents=True)
    eps, total, grip = [], 0, None
    for i, npz in enumerate(sorted(run.glob("ep*_frames.npz"), key=lambda p: int(p.stem[2:].split("_")[0]))):
        d = np.load(npz, allow_pickle=False)
        hold = {k: v for k, v in json.loads(str(d["hold"])).items() if k in NAMES21}
        grip = str(d["grip"])
        n = len(d["t"])
        state = np.stack([to21(s, hold) for s in d["state"]]).astype(np.float32)
        act9 = d["ik"].copy(); act9[:, jm.GRIP_IDX] = d["grip_cmd"]
        action = np.stack([to21(a, hold) for a in act9]).astype(np.float32)
        assert np.isfinite(state).all() and np.isfinite(action).all()
        full = np.concatenate([state, np.zeros((n, 12), np.float32)], 1)
        df = pd.DataFrame({"observation.state": list(state), "action": list(action), "observation.full_state": list(full),
                           "timestamp": (np.arange(n) / float(d["fps"])).astype(np.float32),
                           "frame_index": np.arange(n, dtype=np.int64), "episode_index": np.full(n, i, np.int64),
                           "index": np.arange(total, total + n, dtype=np.int64), "task_index": np.zeros(n, np.int64)})
        df.to_parquet(out / f"data/chunk-000/episode_{i:06d}.parquet")
        src = npz.with_name(npz.name.replace("_frames.npz", "_head.mp4"))
        shutil.copy(src, vdir / f"episode_{i:06d}.mp4")
        side = npz.with_name(npz.name.replace("_frames.npz", "_side.jsonl"))
        eps.append(dict(episode_index=i, tasks=["Pick & Place"], length=n, source=str(npz.name), side_log=str(side)))
        total += n
        print(f"ep {i}: {n} frames from {npz.name}")
    feat = lambda names: {"dtype": "float32", "shape": [len(names)], "names": [names]}
    info = dict(codebase_version="v2.0", robot_type="Alice M1 (sim)", total_episodes=len(eps), total_frames=total,
                total_tasks=1, total_videos=len(eps), total_chunks=1, chunks_size=100, fps=30.0,
                splits={"train": f"0:{len(eps)}"},
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                features={"observation.state": feat(NAMES21), "action": feat(NAMES21),
                          "timestamp": {"dtype": "float32", "shape": [1], "names": None},
                          "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                          "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                          "index": {"dtype": "int64", "shape": [1], "names": None},
                          "task_index": {"dtype": "int64", "shape": [1], "names": None},
                          "observation.images.left_view": {"dtype": "video", "shape": [3, 360, 640],
                                                           "names": ["channels", "height", "width"],
                                                           "info": {"video.fps": 30.0, "video.codec": "mp4v"}},
                          "observation.full_state": feat(NAMES21 + EEF)})
    (out / "meta/info.json").write_text(json.dumps(info, indent=1))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    (out / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Pick & Place"}) + "\n")
    (out / "meta/episode_map.json").write_text(json.dumps({"new_to_orig": {str(e["episode_index"]): e["episode_index"] for e in eps},
                                                           "source": str(run)}, indent=1))
    (out / "meta/gripper_convention.json").write_text(json.dumps(GRIP_CONV[grip], indent=1))
    if (REF / "modality.json").exists():
        shutil.copy(REF / "modality.json", out / "meta/modality.json")
    print("done", total, out)


if __name__ == "__main__":
    main()
