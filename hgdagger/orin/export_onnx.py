"""배포용 ckpt → ONNX (전처리·역정규화 포함).

입력: image uint8 (H,W,3) RGB, qpos float32 (9,) rad.  출력: action float32 (chunk, 9) rad.
docker exec act-train python3 hgdagger/orin/export_onnx.py <slim.pt> <out.onnx>
"""
import argparse
import sys
import types

import numpy as np
import torch

sys.modules.setdefault("IPython", types.SimpleNamespace(embed=lambda *a, **k: None))
ACT = "/workspace/act"


class Wrapped(torch.nn.Module):
    def __init__(self, model, stats):
        super().__init__()
        self.model = model
        for k in ("qpos_mean", "qpos_std", "action_mean", "action_std"):
            self.register_buffer(k, torch.tensor(np.asarray(stats[k]), dtype=torch.float32))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[:, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[:, None, None])

    def forward(self, image, qpos):
        x = image.float().permute(2, 0, 1) / 255.   # uint8 는 입력에서 바로 cast (TRT 제약)
        x = ((x - self.mean) / self.std)[None, None]
        q = ((qpos - self.qpos_mean) / self.qpos_std)[None]
        pred, _, _ = self.model(q, x, None)
        return pred[0] * self.action_std + self.action_mean


def load(path):
    sys.path[:0] = [ACT, ACT + "/detr"]
    import detr.models.backbone as bb
    bb.is_main_process = lambda: False
    from detr.models.detr_vae import build
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    keys = ["state_dim", "num_queries", "camera_names", "backbone", "lr_backbone", "masks", "dilation", "position_embedding",
            "hidden_dim", "dropout", "nheads", "dim_feedforward", "enc_layers", "dec_layers", "pre_norm"]
    m = build(argparse.Namespace(**{k: cfg[k] for k in keys}))
    m.load_state_dict(ck["model"]); m.eval()
    return Wrapped(m, ck["stats"]).eval(), ck


def main():
    src, dst = sys.argv[1], sys.argv[2]
    w, ck = load(src)
    H, W = ck["image_hw"]
    rng = np.random.default_rng(0)
    img = torch.from_numpy((rng.random((H, W, 3)) * 255).astype(np.uint8))
    q = torch.from_numpy(np.asarray(ck["stats"]["qpos_mean"], np.float32))
    with torch.no_grad():
        ref = w(img, q).numpy()
        torch.onnx.export(w, (img, q), dst, input_names=["image", "qpos"], output_names=["action"],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    np.savez(dst.replace(".onnx", "_ref.npz"), image=img.numpy(), qpos=q.numpy(), action=ref)
    try:
        import onnxruntime as ort
        out = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"image": img.numpy(), "qpos": q.numpy()})[0]
        print("onnxruntime max abs diff", float(np.abs(out - ref).max()))
    except ImportError:
        print("onnxruntime 없음, 참조 출력만 저장")
    print("saved", dst, "action", ref.shape)


if __name__ == "__main__":
    main()
