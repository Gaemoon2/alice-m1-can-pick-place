"""실물 데이터(_grip) ACT 학습. 컨테이너 real-act-train-20261202 안에서 실행.

입력: head(ZED left) RGB 640x360 원본 해상도 + 9차원 state(rad)
출력: 9차원 action chunk(rad). 관절: r_sh_p..r_wr_r, r_gripper, waist_y
모델: 공식 ACT DETRVAE (state_dim 패치), ResNet18, hidden 512, enc 4 / dec 7, KL 10, AdamW 1e-5, bf16.
검증 분할 없음. 학습 세트 고정 부분집합으로 오차를 기록하고 last + 주기 스냅샷을 저장한다.

docker exec act-train python3 act/train_act_real.py \
    --cache runs/act/cache --output runs/act/train_c50 --steps 30000

HG-DAgger 교정 라운드:
    --resume <ckpt>              가중치와 stats 를 불러오고 stats 는 고정(재계산 안 함). optimizer 는 새로 시작
    --correction-cache <dir...>  교정 구간 캐시(prepare_cache.py --segments). 라운드 누적분 모두
    --correction-weight 2.5      교정 프레임 샘플링 가중치(데모 프레임 = 1). WeightedRandomSampler
    --lr                         기본 1e-5. 교정 라운드는 1/2–1/5 (2e-6–5e-6)
    --val-episodes 3 11          기본 캐시의 이 에피소드는 학습에서 빼고 손실만 기록
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler, Subset, WeightedRandomSampler

IMAGENET_MEAN = torch.tensor([.485, .456, .406])[:, None, None]
IMAGENET_STD = torch.tensor([.229, .224, .225])[:, None, None]


class RealDemos(Dataset):
    def __init__(self, cache, stats, chunk):
        self.frames = np.load(cache / "frames.npy", mmap_mode="r")
        self.state = np.load(cache / "state.npy")
        self.action = np.load(cache / "action.npy")
        meta = json.loads((cache / "meta.json").read_text())
        self.ep_end = np.zeros(len(self.state), np.int64)
        for e in meta["episodes"]:
            self.ep_end[e["start"]:e["start"] + e["length"]] = e["start"] + e["length"]
        self.stats, self.chunk, self.dim = stats, chunk, self.state.shape[1]

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        end = min(i + self.chunk, self.ep_end[i])
        a = self.action[i:end]
        padded = np.zeros((self.chunk, self.dim), np.float32)
        padded[:len(a)] = (a - self.stats["action_mean"]) / self.stats["action_std"]
        img = torch.from_numpy(np.ascontiguousarray(self.frames[i])).permute(2, 0, 1).float() / 255.
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        q = (self.state[i] - self.stats["qpos_mean"]) / self.stats["qpos_std"]
        return img.unsqueeze(0), torch.from_numpy(q.astype("f4")), torch.from_numpy(padded), torch.arange(self.chunk) >= len(a)


def build_model(act_dir, chunk, state_dim, hidden=512):
    sys.path[:0] = [str(act_dir), str(act_dir / "detr")]
    if "IPython" not in sys.modules:  # 공식 ACT가 디버그용으로만 import함
        import types
        sys.modules["IPython"] = types.SimpleNamespace(embed=lambda *a, **k: None)
    from detr.models.detr_vae import build
    config = dict(state_dim=state_dim, num_queries=chunk, camera_names=["head_rgb"], backbone="resnet18",
                  lr_backbone=1e-5, masks=False, dilation=False, position_embedding="sine", hidden_dim=hidden,
                  dropout=.1, nheads=8, dim_feedforward=3200, enc_layers=4, dec_layers=7, pre_norm=False)
    return build(argparse.Namespace(**config)).cuda(), config


def masked_l1(pred, target, pad):
    valid = (~pad).unsqueeze(-1)
    return (torch.abs(pred.float() - target) * valid).sum() / (valid.sum() * target.shape[-1])


def evaluate(model, loader, std):
    model.eval(); total = first = 0.; n = 0
    with torch.inference_mode():
        for batch in loader:
            img, q, target, pad = [v.cuda(non_blocking=True) for v in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _, _ = model(q, img, None)
            total += float(masked_l1(pred, target, pad)) * len(q)
            first += float(((pred[:, 0].float() - target[:, 0]) * std).abs().mean()) * len(q); n += len(q)
    model.train()
    return dict(normalized_l1=total / n, first_action_mae_deg=float(np.degrees(first / n)))


def save(path, model, optimizer, stats, config, step, score, meta):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    stats={k: np.asarray(v) for k, v in stats.items()}, config=config, step=step,
                    train_eval=score, joint_names=meta["joints"], units="rad", fps=meta["fps"],
                    image_hw=meta["image_hw"], color=meta["color"], camera_names=["head_rgb"]), tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--act", type=Path, default=Path("/workspace/act"))
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--snapshot-every", type=int, default=10000)
    p.add_argument("--snapshot-start", type=int, default=0,
                   help="이 step 이상에서만 주기 스냅샷 저장 (예: 50000 → 50k, 60k, …). policy_last 는 항상 저장")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--correction-cache", type=Path, nargs="*", default=[])
    p.add_argument("--correction-weight", type=float, default=2.5)
    p.add_argument("--val-episodes", type=int, nargs="*", default=[])
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    meta = json.loads((args.cache / "meta.json").read_text())
    ep_of = np.load(args.cache / "episode.npy")
    resume = None
    if args.resume:   # stats 고정: 라운드 0 체크포인트에 저장된 값을 그대로
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        assert list(resume["joint_names"]) == meta["joints"], (resume["joint_names"], meta["joints"])
        assert resume["config"]["num_queries"] == args.chunk_size
        stats = {k: np.asarray(v, np.float32) for k, v in resume["stats"].items()}
    else:
        train_mask = ~np.isin(ep_of, args.val_episodes)
        s = np.load(args.cache / "state.npy")[train_mask]; a = np.load(args.cache / "action.npy")[train_mask]
        stats = dict(qpos_mean=s.mean(0), qpos_std=np.maximum(s.std(0), .01),
                     action_mean=a.mean(0), action_std=np.maximum(a.std(0), .01))
    base = RealDemos(args.cache, stats, args.chunk_size)
    train_idx = np.flatnonzero(~np.isin(ep_of, args.val_episodes))
    val_idx = np.flatnonzero(np.isin(ep_of, args.val_episodes))
    parts, weights, corr_info = [Subset(base, train_idx)], [np.ones(len(train_idx))], []
    for cdir in args.correction_cache:
        cm = json.loads((cdir / "meta.json").read_text())
        assert cm["joints"] == meta["joints"] and cm["fps"] == meta["fps"] and cm["image_hw"] == meta["image_hw"], cdir
        assert cm["gripper_convention"].get("range_rad") == meta["gripper_convention"].get("range_rad"), \
            ("gripper convention mismatch", cdir, cm["gripper_convention"], meta["gripper_convention"])
        cd = RealDemos(cdir, stats, args.chunk_size)
        parts.append(cd); weights.append(np.full(len(cd), args.correction_weight))
        ca = np.load(cdir / "action.npy")
        corr_info.append(dict(cache=str(cdir), segments=len(cm["episodes"]), frames=len(cd),
                              action_min=ca.min(0).round(3).tolist(), action_max=ca.max(0).round(3).tolist()))
        print("correction cache", corr_info[-1], flush=True)
    data = ConcatDataset(parts); w = np.concatenate(weights)
    sampler = (WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=args.steps * args.batch_size,
                                     replacement=True, generator=torch.Generator().manual_seed(args.seed))
               if args.correction_cache else
               RandomSampler(data, replacement=True, num_samples=args.steps * args.batch_size,
                             generator=torch.Generator().manual_seed(args.seed)))
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=4, pin_memory=True, sampler=sampler)
    eval_idx = np.linspace(0, len(train_idx) - 1, 256, dtype=int).tolist()
    eloader = DataLoader(Subset(parts[0], eval_idx), batch_size=args.batch_size, num_workers=2)
    vloader = (DataLoader(Subset(base, val_idx[np.linspace(0, len(val_idx) - 1, min(256, len(val_idx)), dtype=int)].tolist()),
                          batch_size=args.batch_size, num_workers=2) if len(val_idx) else None)
    cloader = (DataLoader(ConcatDataset(parts[1:]), batch_size=args.batch_size, num_workers=2) if args.correction_cache else None)
    model, config = build_model(args.act, args.chunk_size, len(meta["joints"]))
    if resume is not None:
        model.load_state_dict(resume["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    config.update(batch_size=args.batch_size, steps=args.steps, seed=args.seed, kl_weight=10, chunk_size=args.chunk_size,
                  snapshot_every=args.snapshot_every, snapshot_start=args.snapshot_start,
                  joints=meta["joints"], fps=meta["fps"], dataset=meta["source"], episodes=len(meta["episodes"]),
                  frames=meta["total_frames"], validation_holdout=bool(args.val_episodes), val_episodes=args.val_episodes,
                  lr=args.lr, resume=str(args.resume) if args.resume else None, stats_frozen_from_resume=bool(args.resume),
                  correction_caches=corr_info, correction_weight=args.correction_weight if args.correction_cache else None, image_preprocess="RGB 640x360 /255, ImageNet mean/std, no resize",
                  torch_version=torch.__version__, gpu=torch.cuda.get_device_name())
    (args.output / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False))
    np.savez(args.output / "stats.npz", **stats)
    std = torch.tensor(stats["action_std"], device="cuda")

    def scores():
        r = dict(train_eval=evaluate(model, eloader, std))
        if vloader is not None:
            r["val_eval"] = evaluate(model, vloader, std)
        if cloader is not None:
            r["correction_eval"] = evaluate(model, cloader, std)
        return r
    t0 = time.monotonic(); model.train()
    with (args.output / "metrics.jsonl").open("x") as log:
        row = dict(step=0, **scores()); log.write(json.dumps(row) + "\n"); print(row, flush=True)
        for step, batch in enumerate(loader, 1):
            img, q, target, pad = [v.cuda(non_blocking=True) for v in batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _, (mu, lv) = model(q, img, None, target, pad)
            l1 = masked_l1(pred, target, pad); mu, lv = mu.float(), lv.float()
            kl = (-.5 * (1 + lv - mu.square() - lv.exp())).sum(-1).mean(); loss = l1 + 10 * kl
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            if step % 200 == 0 or step == args.steps:
                sc = scores(); score = sc["train_eval"]
                row = dict(step=step, l1=float(l1), kl=float(kl), **sc, seconds=time.monotonic() - t0)
                log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
                save(args.output / "policy_last.ckpt", model, optimizer, stats, config, step, score, meta)
                (args.output / "progress.json").write_text(json.dumps(row, indent=1))
            if step >= args.snapshot_start and step % args.snapshot_every == 0:
                save(args.output / f"policy_step{step}.ckpt", model, optimizer, stats, config, step, None, meta)
    ck = torch.load(args.output / "policy_last.ckpt", map_location="cuda", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    img, q, _, _ = [v.cuda() for v in next(iter(eloader))]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _, _ = model(q, img, None)
    assert pred.shape[1:] == (args.chunk_size, len(meta["joints"])) and torch.isfinite(pred).all()
    (args.output / "summary.json").write_text(json.dumps(dict(completed=True, steps=args.steps, seconds=time.monotonic() - t0,
                                                              final=ck["train_eval"], reload_inference_pass=True), indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
