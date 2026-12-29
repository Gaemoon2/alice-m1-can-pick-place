"""ACT 정책 서버 (학습 컨테이너 안에서 실행, 유닉스 소켓).

학습과 동일한 전처리: RGB uint8 (360,640,3) → /255 → ImageNet mean/std, 리사이즈 없음.
state(9, rad) → stats 정규화. 출력: action chunk (chunk, 9) rad (역정규화 완료).

docker exec act-train python3 -W ignore act/policy_server.py \
    --ckpt runs/act/train_c50_s50k/policy_last.ckpt --socket runs/act/policy.sock
요청: ("infer", rgb_uint8, state_f32) → ("ok", chunk_f32) | ("meta",) → dict | ("close",)
"""
import argparse
import os
import sys
import time
import types
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

sys.modules.setdefault("IPython", types.SimpleNamespace(embed=lambda *a, **k: None))
MEAN = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
STD = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]


def load(ckpt_path, act_dir):
    sys.path[:0] = [str(act_dir), str(act_dir / "detr")]
    from detr.models.detr_vae import build
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = dict(ck["config"])
    keys = ["state_dim", "num_queries", "camera_names", "backbone", "lr_backbone", "masks", "dilation", "position_embedding",
            "hidden_dim", "dropout", "nheads", "dim_feedforward", "enc_layers", "dec_layers", "pre_norm"]
    model = build(argparse.Namespace(**{k: cfg[k] for k in keys})).cuda()
    model.load_state_dict(ck["model"]); model.eval()
    stats = {k: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda") for k, v in ck["stats"].items()}
    # 그리퍼 단위: 학습 데이터 action 평균의 부호로 판별 (1127 = −0.7~−0.08, 1204 = 0~0.7). 서버는 값을 바꾸지 않는다
    gi = list(ck["joint_names"]).index("r_gripper")
    grip = "1204" if float(np.asarray(ck["stats"]["action_mean"])[gi]) > 0 else "1127"
    meta = dict(joint_names=ck["joint_names"], fps=ck["fps"], image_hw=ck["image_hw"], color=ck["color"],
                chunk=cfg["num_queries"], step=ck["step"], ckpt=str(ckpt_path), grip_convention=grip)
    return model, stats, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--act", type=Path, default=Path("/workspace/act"))
    a = ap.parse_args()
    model, stats, meta = load(a.ckpt, a.act)
    print("loaded", meta, flush=True)
    if os.path.exists(a.socket):
        os.remove(a.socket)
    with Listener(a.socket, family="AF_UNIX") as lis:
        os.chmod(a.socket, 0o666)
        print("listening", a.socket, flush=True)
        while True:
            conn = lis.accept(); print("client connected", flush=True)
            try:
                while True:
                    msg = conn.recv()
                    if msg[0] == "meta":
                        conn.send(meta)
                    elif msg[0] == "infer":
                        rgb, state = msg[1], msg[2]
                        assert rgb.shape == (meta["image_hw"][0], meta["image_hw"][1], 3) and rgb.dtype == np.uint8, rgb.shape
                        t0 = time.perf_counter()
                        with torch.inference_mode():
                            img = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255.
                            img = ((img - MEAN) / STD)[None, None]
                            q = (torch.from_numpy(np.asarray(state, np.float32)).cuda() - stats["qpos_mean"]) / stats["qpos_std"]
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                pred, _, _ = model(q[None], img, None)
                            act = pred[0].float() * stats["action_std"] + stats["action_mean"]
                        conn.send(("ok", act.cpu().numpy().astype(np.float32), time.perf_counter() - t0))
                    elif msg[0] == "close":
                        conn.close(); break
            except EOFError:
                print("client gone", flush=True)


if __name__ == "__main__":
    main()
