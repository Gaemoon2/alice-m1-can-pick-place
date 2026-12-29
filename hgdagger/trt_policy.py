"""TensorRT 엔진 ACT 정책 (Orin). 엔진 = `orin/export_onnx.py` ONNX 를 Orin `trtexec` 로 빌드한 것.

입력 image uint8 (H,W,3) RGB, qpos float32 (9,) rad → 출력 action (chunk, 9) rad (전처리·역정규화는 그래프 안).
torch 는 GPU 버퍼용으로만 쓴다 (torch 2.8.0 + TensorRT 10.3).
"""
from __future__ import annotations

import numpy as np


class TRTPolicy:
    def __init__(self, engine_path: str):
        import tensorrt as trt
        import torch
        self.torch = torch
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(engine_path, "rb") as f:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"engine load failed: {engine_path}")
        self.ctx = self.engine.create_execution_context()
        dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16}
        self.buf = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            self.buf[n] = torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt[self.engine.get_tensor_dtype(n)],
                                      device="cuda")
            self.ctx.set_tensor_address(n, self.buf[n].data_ptr())
        assert {"image", "qpos", "action"} <= set(self.buf), list(self.buf)
        self.image_hw = tuple(self.buf["image"].shape[:2])
        self.chunk = self.buf["action"].shape[0]
        self.stream = torch.cuda.Stream()
        self.path = engine_path

    def __call__(self, rgb, q9):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        assert rgb.shape == self.buf["image"].shape, (rgb.shape, tuple(self.buf["image"].shape))
        self.buf["image"].copy_(self.torch.from_numpy(rgb))
        self.buf["qpos"].copy_(self.torch.from_numpy(np.asarray(q9, dtype=np.float32)))
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.buf["action"].float().cpu().numpy()
