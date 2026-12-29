"""학습 ckpt → Orin 배포용 파일 (optimizer 제외: model + config + stats + meta) + `<out>.meta.json`.

docker exec act-train python3 hgdagger/orin/export_ckpt.py <in.ckpt> <out.pt>
meta.json 은 Orin 노드(`ros_node.py --meta`)가 읽는다: joint_names, chunk, image_hw, fps, grip_convention, step.
"""
import json
import sys
import types

import numpy as np
import torch

sys.modules.setdefault("IPython", types.SimpleNamespace(embed=lambda *a, **k: None))
KEEP = ("model", "config", "stats", "joint_names", "fps", "image_hw", "color", "step")


def meta_of(ck, src):
    names = list(ck["joint_names"])
    # 그리퍼 단위: action 평균 부호 (1127 = −0.7~−0.08, 1204 = 0~0.7). policy_server.py 와 같은 판별
    grip = "1204" if float(np.asarray(ck["stats"]["action_mean"])[names.index("r_gripper")]) > 0 else "1127"
    return dict(joint_names=names, chunk=int(ck["config"]["num_queries"]), image_hw=list(ck["image_hw"]), fps=ck["fps"],
                color=ck.get("color"), grip_convention=grip, step=ck.get("step"), source_ckpt=src)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {k: ck[k] for k in KEEP if k in ck}
    out["source_ckpt"] = ck.get("source_ckpt", src)
    if not dst.endswith(".meta.json"):
        torch.save(out, dst)
    meta_path = dst[:-3] + ".meta.json" if dst.endswith(".pt") else dst
    with open(meta_path, "w") as f:
        json.dump(meta_of(out, out["source_ckpt"]), f, indent=1, default=str)
    print("kept", list(out), "dropped", [k for k in ck if k not in out], "meta", meta_path)
