"""라운드 0 데모 캐시 + 교정 캐시 병합 점검 (학습 없이). 학습 컨테이너에서 실행 (torch 필요).

stats 는 라운드 0 체크포인트 값 고정, 교정 데이터 열별 min/max/평균을 데모와 비교
(특히 r_gripper 가 데모 범위 밖이면 단위 버그). train_act_real.py 와 같은 Dataset·Sampler 로 배치 몇 개를 실제로 뽑는다.

docker exec act-train python3 hgdagger/check_merge.py \
  --cache runs/act/cache --ckpt runs/act/train_c50_s50k/policy_last.ckpt \
  --correction-cache runs/hgdagger/corr_cache_r1 --weight 2.5 --out runs/hgdagger/merge_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
from train_act_real import RealDemos  # noqa: E402


def colstats(x):
    return dict(min=x.min(0).round(4).tolist(), max=x.max(0).round(4).tolist(), mean=x.mean(0).round(4).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--correction-cache", type=Path, nargs="+", required=True)
    ap.add_argument("--weight", type=float, default=2.5)
    ap.add_argument("--val-episodes", type=int, nargs="*", default=[])
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    stats = {k: np.asarray(v, np.float32) for k, v in ck["stats"].items()}
    meta = json.loads((a.cache / "meta.json").read_text())
    joints = meta["joints"]
    report = dict(ckpt=str(a.ckpt), stats_source="checkpoint (frozen)", joints=joints, checks={}, warnings=[])
    assert list(ck["joint_names"]) == joints
    base = RealDemos(a.cache, stats, a.chunk)
    ep = np.load(a.cache / "episode.npy")
    tr = np.flatnonzero(~np.isin(ep, a.val_episodes))
    demo_s, demo_a = np.load(a.cache / "state.npy")[tr], np.load(a.cache / "action.npy")[tr]
    report["demo"] = dict(frames=len(tr), episodes=int(len(np.unique(ep[tr]))), state=colstats(demo_s), action=colstats(demo_a))
    parts, w = [Subset(base, tr)], [np.ones(len(tr))]
    report["corrections"] = []
    for c in a.correction_cache:
        cm = json.loads((c / "meta.json").read_text())
        ok = dict(joints=cm["joints"] == joints, fps=cm["fps"] == meta["fps"], image_hw=cm["image_hw"] == meta["image_hw"],
                  gripper_range=cm["gripper_convention"].get("range_rad") == meta["gripper_convention"].get("range_rad"))
        cs, ca = np.load(c / "state.npy"), np.load(c / "action.npy")
        # 데모 범위 밖 값 (관절별, 데모 min/max 대비 여유 5 %)
        span = demo_a.max(0) - demo_a.min(0)
        lo, hi = demo_a.min(0) - 0.05 * span, demo_a.max(0) + 0.05 * span
        out_of = {joints[j]: float(((ca[:, j] < lo[j]) | (ca[:, j] > hi[j])).mean()) for j in range(len(joints))}
        zs = (ca - stats["action_mean"]) / stats["action_std"]
        seg_len = [e["length"] for e in cm["episodes"]]
        entry = dict(cache=str(c), segments=len(seg_len), frames=int(sum(seg_len)), mean_len=float(np.mean(seg_len)),
                     compat=ok, state=colstats(cs), action=colstats(ca), action_out_of_demo_range_frac=out_of,
                     action_abs_z_max=np.abs(zs).max(0).round(2).tolist())
        if not all(ok.values()):
            report["warnings"].append(f"{c}: incompatible {ok}")
        g = joints.index("r_gripper")
        if out_of["r_gripper"] > 0:
            report["warnings"].append(f"{c}: r_gripper outside demo range ({out_of['r_gripper']:.2%}) — unit bug?")
        report["corrections"].append(entry)
        d = RealDemos(c, stats, a.chunk)
        parts.append(d); w.append(np.full(len(d), a.weight))
    data = ConcatDataset(parts); w = np.concatenate(w)
    n_demo = len(tr); n_corr = len(w) - n_demo
    report["sampling"] = dict(weight=a.weight, demo_frames=n_demo, correction_frames=int(n_corr),
                              expected_correction_share=float(w[n_demo:].sum() / w.sum()))
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=4000, replacement=True,
                                    generator=torch.Generator().manual_seed(0))
    idx = np.fromiter(iter(sampler), dtype=np.int64)
    report["sampling"]["observed_correction_share_4000"] = float((idx >= n_demo).mean())
    # 실제 배치: 교정 샘플의 chunk 패딩(구간 끝을 넘지 않는지)
    loader = DataLoader(data, batch_size=8, sampler=sampler, num_workers=2)
    img, q, tgt, pad = next(iter(loader))
    report["batch_shapes"] = dict(img=list(img.shape), q=list(q.shape), target=list(tgt.shape), pad=list(pad.shape))
    c0 = parts[1]; last = len(c0) - 1
    _, _, _, pad_last = c0[last]
    first_seg_end = c0.ep_end[0]
    _, _, _, pad_mid = c0[first_seg_end - 10]
    report["checks"] = dict(
        last_frame_valid_steps=int((~pad_last).sum()),           # 구간 마지막 프레임: 유효 1스텝만
        ten_before_seg_end_valid_steps=int((~pad_mid).sum()),     # 구간 끝 10프레임 전: 유효 10스텝
        finite=bool(torch.isfinite(img).all() and torch.isfinite(q).all() and torch.isfinite(tgt).all()))
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(dict(sampling=report["sampling"], checks=report["checks"], batch=report["batch_shapes"],
                          warnings=report["warnings"],
                          corr=[{k: e[k] for k in ("segments", "frames", "mean_len", "compat", "action_out_of_demo_range_frac",
                                                    "action_abs_z_max")} for e in report["corrections"]]), indent=1))


if __name__ == "__main__":
    main()
