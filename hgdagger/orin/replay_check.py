"""재생 점검: 검증 에피소드 실제 프레임(JPEG)을 실기 노드와 같은 경로로 넣어 본다. ROS·로봇 없음, 발행 없음.

경로: JPEG → ros_adapter.decode_jpeg → (그리퍼 state 0~1 자름) → 정책 → AdapterCore(Arbiter·ensembling·변화량 제한)
① raw: 프레임마다 chunk (다른 백엔드 출력과 비교용으로 저장)
② loop: 에피소드마다 AdapterCore 를 30 Hz 시각으로 돌려 "보냈을" 명령(오프라인 목록)을 녹화 action 과 비교 (열린 루프)

Orin:   ~/hgdagger/venv/bin/python -m hgdagger.orin.replay_check replay_val.npz out_trt.npz --engine <fp32.engine> --meta <.meta.json>
데스크톱: docker exec act-train python3 hgdagger/orin/replay_check.py \
          replay_val.npz out_torch.npz --torch <slim.pt> --meta <.meta.json>
비교:    ... replay_check.py --compare out_trt.npz out_torch.npz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    from hgdagger import joint_map as jm
    from hgdagger.arbiter import Mode
    from hgdagger.ros_adapter import AdapterCore, PolicyMeta, STATE_GRIP_CLIP, decode_jpeg
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hgdagger import joint_map as jm
    from hgdagger.arbiter import Mode
    from hgdagger.ros_adapter import AdapterCore, PolicyMeta, STATE_GRIP_CLIP, decode_jpeg

DT = 1 / 30


def torch_policy(pt):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_onnx import load
    w, _ = load(pt)
    w = w.cuda().eval()

    def f(rgb, q):
        with torch.inference_mode():
            return w(torch.from_numpy(rgb).cuda(), torch.from_numpy(np.asarray(q, np.float32)).cuda()).float().cpu().numpy()
    return f


def frames(d):
    offs, buf = d["offs"], d["jpeg"]
    for i in range(len(offs) - 1):
        yield buf[offs[i]:offs[i + 1]].tobytes()


def pct(x):
    x = np.asarray(x) * 1e3
    return dict(p50=round(float(np.percentile(x, 50)), 2), p95=round(float(np.percentile(x, 95)), 2), max=round(float(x.max()), 2))


def run(a):
    d = np.load(a.data)
    meta = PolicyMeta.load(a.meta)
    assert tuple(d["joints"]) == jm.POLICY_JOINTS
    policy = torch_policy(a.torch) if a.torch else __import__("hgdagger.trt_policy", fromlist=["TRTPolicy"]).TRTPolicy(a.engine)
    jp = list(frames(d))
    state = d["state"].copy()
    state[:, jm.GRIP_IDX] = np.clip(state[:, jm.GRIP_IDX], *STATE_GRIP_CLIP)
    res = dict(backend="torch" if a.torch else "trt", n=len(jp), quality=int(d["quality"]))
    policy(decode_jpeg(jp[0], meta.image_hw), state[0])
    # ① raw
    chunks, t_dec, t_inf = [], [], []
    for b, q in zip(jp, state):
        s = time.perf_counter(); rgb = decode_jpeg(b, meta.image_hw); t_dec.append(time.perf_counter() - s)
        assert rgb is not None
        s = time.perf_counter(); chunks.append(policy(rgb, q)); t_inf.append(time.perf_counter() - s)
    chunks = np.asarray(chunks, np.float32)
    res["decode_ms"], res["infer_ms"] = pct(t_dec), pct(t_inf)
    act = d["action"]
    err0 = np.degrees(np.abs(chunks[:, 0] - act))
    res["raw_first_action_mae_deg"] = dict(zip(jm.POLICY_JOINTS, np.round(err0.mean(0), 3).tolist()))
    res["raw_first_action_mae_deg_mean_arm"] = round(float(err0[:, :7].mean()), 3)
    # ② loop (에피소드마다 새 AdapterCore, 오프라인 목록에만 '발행')
    loops = {}
    for ep in np.unique(d["episode"]):
        ii = np.flatnonzero(d["episode"] == ep)
        sent = []
        core = AdapterCore(policy, meta, None, live=True, publish=sent.append)
        t0 = 1000.0
        cmds, modes, tick_ms = [], [], []
        for k, i in enumerate(ii):
            t = t0 + k * DT
            core.on_status(1, t); core.on_recording_status({"available": True, "recording": True}, t)
            core.on_image(jp[i], t)
            names = list(jm.POLICY_JOINTS); core.on_joint_state(names, d["state"][i].tolist(), t)
            if k == 1:
                core.request_start(t)
            s = time.perf_counter(); out = core.tick(t); tick_ms.append(time.perf_counter() - s)
            modes.append(core.arb.mode.value)
            if out:
                cmds.append((i, jm.cmd11_to_policy(out[0].value, meta.grip.from_cmd(out[1].value[1]))))
        idx = np.asarray([c[0] for c in cmds]); a9 = np.asarray([c[1] for c in cmds])
        e = np.degrees(np.abs(a9 - act[idx])) if len(cmds) else np.zeros((0, 9))
        ev = [(round(x.t - t0, 3), x.kind, x.detail) for x in core.arb.events]
        loops[int(ep)] = dict(frames=len(ii), auto_ticks=int(sum(m == "AUTO" for m in modes)), sent=len(cmds),
                              stop_events=[x for x in ev if x[1].endswith("STOP")],
                              cmd_vs_action_mae_deg=dict(zip(jm.POLICY_JOINTS, np.round(e.mean(0), 3).tolist())) if len(e) else None,
                              cmd_vs_action_mae_deg_mean_arm=round(float(e[:, :7].mean()), 3) if len(e) else None,
                              tick_ms=pct(tick_ms))
    res["loop"] = loops
    np.savez(a.out, chunks=chunks)
    print(json.dumps(res, ensure_ascii=False))


def compare(p1, p2):
    c1, c2 = np.load(p1)["chunks"], np.load(p2)["chunks"]
    diff = np.degrees(np.abs(c1 - c2))
    print(json.dumps(dict(max_deg=round(float(diff.max()), 4), p99_deg=round(float(np.percentile(diff, 99)), 4),
                          first_step_max_deg=round(float(diff[:, 0].max()), 4))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--engine"); ap.add_argument("--torch"); ap.add_argument("--meta")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    compare(*a.compare) if a.compare else run(a)
