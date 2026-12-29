"""TensorRT 엔진 추론 시간·정확도 (참조 = PyTorch 출력 *_ref.npz). ROS·로봇 없음.

~/hgdagger/venv/bin/python bench_trt.py <engine> <ref.npz> [--n 200]
"""
import argparse
import json
import time

import numpy as np
import tensorrt as trt
import torch

ap = argparse.ArgumentParser()
ap.add_argument("engine"); ap.add_argument("ref"); ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
ref = np.load(a.ref)
rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
eng = rt.deserialize_cuda_engine(open(a.engine, "rb").read())
ctx = eng.create_execution_context()
DT = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16}
buf = {}
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i)
    buf[n] = torch.empty(tuple(eng.get_tensor_shape(n)), dtype=DT[eng.get_tensor_dtype(n)], device="cuda")
    ctx.set_tensor_address(n, buf[n].data_ptr())
stream = torch.cuda.Stream()


def infer(img, q):
    buf["image"].copy_(torch.from_numpy(img)); buf["qpos"].copy_(torch.from_numpy(q))
    ctx.execute_async_v3(stream.cuda_stream); stream.synchronize()
    return buf["action"].float().cpu().numpy()


out = infer(ref["image"], ref["qpos"])
for _ in range(10):
    infer(ref["image"], ref["qpos"])
ts = []
for _ in range(a.n):
    s = time.perf_counter(); infer(ref["image"], ref["qpos"]); ts.append(time.perf_counter() - s)
x = np.asarray(ts) * 1e3
print(json.dumps(dict(engine=a.engine.split("/")[-1], p50=round(float(np.percentile(x, 50)), 2), p95=round(float(np.percentile(x, 95)), 2),
                      max=round(float(x.max()), 2), max_abs_rad_vs_torch=round(float(np.abs(out - ref["action"]).max()), 5),
                      max_abs_deg_vs_torch=round(float(np.degrees(np.abs(out - ref["action"]).max())), 3))))
