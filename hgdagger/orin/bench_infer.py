"""Orin ACT 1회 추론 시간 측정 (ROS 없음, 명령 발행 없음).

~/hgdagger/venv/bin/python bench_infer.py --ckpt <slim.pt> --act <act 코드 폴더> [--n 200]
측정: JPEG 디코드(640×360) / 전처리+GPU 추론+역정규화(fp32, bf16, fp16) 각각의 p50·p95·max.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

sys.modules.setdefault("IPython", types.SimpleNamespace(embed=lambda *a, **k: None))


def load(ckpt_path, act_dir):
    sys.path[:0] = [str(act_dir), str(act_dir / "detr")]
    import detr.models.backbone as bb
    bb.is_main_process = lambda: False      # 사전학습 가중치 다운로드 막기 (ckpt 가중치로 덮어씀)
    from detr.models.detr_vae import build
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    keys = ["state_dim", "num_queries", "camera_names", "backbone", "lr_backbone", "masks", "dilation", "position_embedding",
            "hidden_dim", "dropout", "nheads", "dim_feedforward", "enc_layers", "dec_layers", "pre_norm"]
    model = build(argparse.Namespace(**{k: cfg[k] for k in keys}))
    model.load_state_dict(ck["model"]); model.cuda().eval()
    stats = {k: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda") for k, v in ck["stats"].items()}
    return model, stats, ck


def pct(x):
    x = np.asarray(x) * 1e3
    return dict(p50=round(float(np.percentile(x, 50)), 2), p95=round(float(np.percentile(x, 95)), 2), max=round(float(x.max()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--act", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    t0 = time.perf_counter()
    model, stats, ck = load(a.ckpt, a.act)
    res = dict(load_s=round(time.perf_counter() - t0, 2), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    H, W = ck["image_hw"]
    rng = np.random.default_rng(0)
    rgb = (rng.random((H, W, 3)) * 255).astype(np.uint8)
    rgb = cv2.GaussianBlur(rgb, (31, 31), 0)                 # 실제 영상 비슷한 압축률
    jpg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]
    q = np.zeros(len(ck["joint_names"]), np.float32)

    dec = []
    for _ in range(a.n):
        s = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
        dec.append(time.perf_counter() - s)
    res["jpeg_decode"] = pct(dec)

    def infer(dtype):
        with torch.inference_mode():
            x = torch.from_numpy(img).cuda().permute(2, 0, 1).float() / 255.
            x = ((x - mean) / std)[None, None]
            s = (torch.from_numpy(q).cuda() - stats["qpos_mean"]) / stats["qpos_std"]
            if dtype is None:
                pred, _, _ = model(s[None], x, None)
            else:
                with torch.autocast("cuda", dtype=dtype):
                    pred, _, _ = model(s[None], x, None)
            act = pred[0].float() * stats["action_std"] + stats["action_mean"]
            return act.cpu().numpy()

    outs = {}
    for name, dt in (("fp32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        for _ in range(10):
            infer(dt)
        torch.cuda.synchronize()
        ts = []
        for _ in range(a.n):
            s = time.perf_counter(); o = infer(dt); ts.append(time.perf_counter() - s)
        outs[name] = o
        res[name] = pct(ts)
    res["chunk_shape"] = list(outs["fp32"].shape)
    res["bf16_vs_fp32_max_abs_rad"] = round(float(np.abs(outs["bf16"] - outs["fp32"]).max()), 5)
    res["fp16_vs_fp32_max_abs_rad"] = round(float(np.abs(outs["fp16"] - outs["fp32"]).max()), 5)
    res["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
