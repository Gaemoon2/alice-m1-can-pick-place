"""분할 정렬: Data Studio 녹화 프레임 k ↔ 사이드 로그 시계(Orin time.time()) 의 시각 t_k.

    .venv/bin/python hgdagger/align.py <dataset_root> <out_align.json> --side <side.jsonl> [<side2.jsonl> ...]

방법
  1) 사이드 로그의 `/record` 켜짐 구간(rise~fall)을 에피소드 후보로 본다(길이가 프레임 수/fps 근처인 것만).
  2) 녹화 observation.state(= /joint_states 측정값) 와 사이드 로그 측정 관절을 관절 이름으로 맞춰,
     t_k = rise + lag + k/fps 의 lag 를 격자(1/300 s)로 찾는다. 오차 = 프레임별 관절 평균 |차|(deg)의 중앙값.
  3) Data Studio 녹화는 프레임이 빠지거나 겹쳐 lag 가 1프레임씩 계단처럼 바뀐다(12/4 test ep1 실측) →
     2 s 창(0.5 s 간격)마다 lag 를 다시 찾고, 프레임마다 이웃 창의 lag 후보 중 (9프레임 평활) 오차가 작은 것을 고른다.
  4) 품질: 움직이는 프레임 잔차가 1프레임 어긋났을 때 잔차의 절반 미만이면 OK(= 프레임 단위로 맞음, 오차 < 1/60 s).

사이드 로그 형식: 실기 노드(`ros_node.py`, k=js: tj/name/pos 또는 k=tick: q 9차원) 와 S0 로거(k=js: q 이름 dict) 둘 다 읽는다.
녹화 형식: LeRobot parquet 폴더(meta/info.json + data/) 또는 fetch_ds_dataset.py 의 raw_api/traj_*.json.
출력 json: episodes[ep] = {side_log, frame_times[k], lag_steps, 품질...}  (segment.py --align 이 읽는다)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

JOINTS = ("r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "waist_y")   # 그리퍼는 녹화에서 잘려 제외
POLICY9 = ("r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper", "waist_y")


# ---------------------------------------------------------------------------------------------- 읽기
def load_side(path, joints=JOINTS):
    """→ dict(t, Q[n,J] rad, windows=[(rise, fall)], path). 측정 관절 시계열과 /record 켜짐 구간."""
    ts, qs, rec = [], [], []
    tick_t, tick_q = [], []
    with open(path) as f:
        for line in f:
            l = json.loads(line)
            k = l["k"]
            if k == "js":
                if "q" in l and isinstance(l["q"], dict):            # S0 로거
                    if all(j in l["q"] for j in joints):
                        ts.append(l["t"]); qs.append([l["q"][j] for j in joints])
                elif "name" in l:                                     # 실기 노드
                    idx = {n: i for i, n in enumerate(l["name"])}
                    if all(j in idx for j in joints):
                        ts.append(l.get("tj", l["t"])); qs.append([l["pos"][idx[j]] for j in joints])
            elif k == "tick" and l.get("q") is not None:
                tick_t.append(l["t"]); tick_q.append([l["q"][POLICY9.index(j)] for j in joints])
            elif k == "rec" and l.get("topic", "/record") == "/record":
                rec.append((l["t"], bool(l["d"])))
    if not ts:                                                        # js 가 없으면 tick 의 q
        ts, qs = tick_t, tick_q
    t = np.asarray(ts, float); Q = np.asarray(qs, float)
    o = np.argsort(t, kind="stable"); t, Q = t[o], Q[o]
    keep = np.concatenate([[True], np.diff(t) > 0])                   # 같은 시각 중복 제거 (interp 용)
    windows, on = [], None
    for tt, v in sorted(rec):
        if v and on is None:
            on = tt
        elif not v and on is not None:
            windows.append((on, tt)); on = None
    if on is not None:
        windows.append((on, float(t[-1]) if len(t) else on))
    return dict(t=t[keep], Q=Q[keep], windows=windows, path=str(path))


def load_dataset(root, joints=JOINTS):
    """→ [dict(episode, n, fps, S[n,J] rad)]."""
    root = Path(root)
    out = []
    raw = sorted((root / "raw_api").glob("traj_*.json"))
    if raw:
        info = json.loads((root / "raw_api/info.json").read_text())
        fps = float(info.get("info", {}).get("fps", 30.0))
        for p in raw:
            d = json.loads(p.read_text())
            st = d["observation.state"]
            idx = {n: i for i, n in enumerate(st["names"])}
            S = np.stack([np.asarray(st["series"][idx[j]], float) for j in joints], 1)
            out.append(dict(episode=int(d["episode_index"]), n=int(d["length"]), fps=fps, S=S))
        return out
    import pandas as pd
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    while isinstance(names, dict):
        names = list(names.values())[0]
    if names and isinstance(names[0], list):
        names = names[0]
    idx = {n: i for i, n in enumerate(names)}
    fps = float(info.get("fps", 30.0))
    for p in sorted((root / "data").glob("*/*.parquet")):
        d = pd.read_parquet(p)
        s = np.stack(d["observation.state"].to_numpy())
        out.append(dict(episode=int(d["episode_index"].iloc[0]), n=len(d), fps=fps, S=s[:, [idx[j] for j in joints]].astype(float)))
    return out


# ---------------------------------------------------------------------------------------------- 정렬
def _err(t, Q, S, tk):
    """프레임 시각 tk 에서 사이드 관절을 보간해 녹화 S 와 비교 → 프레임별 관절 평균 |차| (rad). 범위 밖은 nan."""
    E = np.empty(len(tk))
    inside = (tk >= t[0]) & (tk <= t[-1])
    P = np.stack([np.interp(tk, t, Q[:, j]) for j in range(Q.shape[1])], 1)
    E[:] = np.abs(P - S).mean(1)
    E[~inside] = np.nan
    return E


def _cost(t, Q, S, t0, fps, lag, b=None):
    k = np.arange(len(S))
    tk = t0 + lag + k * (b if b is not None else 1.0 / fps)
    E = _err(t, Q, S, tk)
    good = np.isfinite(E)
    if good.mean() < 0.9:
        return math.inf
    return float(np.median(E[good]))


def _search(t, Q, S, t0, fps, lo, hi, step):
    lags = np.arange(lo, hi + step / 2, step)
    c = np.asarray([_cost(t, Q, S, t0, fps, x) for x in lags])
    i = int(np.argmin(c))
    return float(lags[i]), float(c[i]), lags, c


def align_episode(side, ep, search=(-1.0, 3.0), step=1 / 300, win=60, hop=15, smooth=15, dur_tol=(-0.5, 3.0)):
    t, Q = side["t"], side["Q"]
    S, fps, n = ep["S"], ep["fps"], ep["n"]
    dur = n / fps
    cands = [w for w in side["windows"] if dur_tol[0] <= (w[1] - w[0]) - dur <= dur_tol[1]] or side["windows"]
    best = None
    for w in cands:
        if w[0] + search[1] + dur < t[0] or w[0] + search[0] > t[-1]:
            continue
        lag, c, lags, cs = _search(t, Q, S, w[0], fps, *search, step=1 / 30)          # 거친 격자
        lag, c, lags, cs = _search(t, Q, S, w[0], fps, lag - 1 / 30, lag + 1 / 30, step)  # 고운 격자
        if best is None or c < best["cost"]:
            best = dict(window=w, lag=lag, cost=c)
    if best is None:
        return None
    rise = best["window"][0]
    # 프레임 누락·중복으로 lag 가 1프레임(33 ms)씩 계단처럼 바뀐다(12/4 실측) → 짧은 창마다 lag, 프레임마다 고르기
    k = np.arange(n)
    lagk = _local_lags(t, Q, S, rise, fps, best["lag"], step, win, hop)
    lagk = _median_filter(lagk, smooth)                                    # 수신 시각 흔들림으로 생기는 잔떨림 제거
    tk = rise + lagk + k / fps
    tk = np.maximum.accumulate(tk)                                         # 시각은 줄지 않게
    E = _err(t, Q, S, tk)
    speed = np.r_[0, np.degrees(np.abs(np.diff(S, axis=0)).max(1))] * fps        # deg/s (가장 빠른 관절)
    mov = speed > 5.0
    motion = float(np.degrees(np.std(S, 0)).max())
    resid = float(np.degrees(np.nanmedian(E)))
    resid_mov = float(np.degrees(np.nanmedian(E[mov]))) if mov.any() else math.nan
    steps = np.flatnonzero(np.abs(np.diff(lagk)) > step / 2)
    # 확실성: 전체 lag 를 ±0.1 s 옮겼을 때 잔차 증가
    sharp = float(np.degrees(_cost(t, Q, S, rise, fps, best["lag"] + 0.1) - best["cost"]))
    # 1프레임(±33 ms) 옮겼을 때 움직이는 프레임 잔차가 얼마나 커지는지 = 프레임 단위로 구별되는지
    e_shift = min(float(np.degrees(np.nanmedian(_err(t, Q, S, tk + d)[mov]))) for d in (-1 / fps, 1 / fps)) if mov.any() else math.nan
    return dict(side_log=side["path"], record_rise=rise, record_fall=best["window"][1],
                record_len_s=round(best["window"][1] - rise, 3), n_frames=n, fps=fps,
                offset_from_record_s=round(float(np.median(lagk)), 4),
                lag_range_s=[round(float(lagk.min()), 4), round(float(lagk.max()), 4)],
                lag_steps=[dict(frame=int(i + 1), lag_from=round(float(lagk[i]), 4), lag_to=round(float(lagk[i + 1]), 4)) for i in steps],
                residual_deg=round(resid, 3), residual_moving_deg=round(resid_mov, 3),
                residual_moving_if_1frame_off_deg=round(e_shift, 3),
                residual_p95_deg=round(float(np.degrees(np.nanpercentile(E, 95))), 3),
                sharpness_deg_at_0p1s=round(sharp, 3), motion_std_max_deg=round(motion, 2), moving_frames=int(mov.sum()),
                ok=bool(resid_mov < 0.5 * e_shift and motion > 2.0 and sharp > 0.1),
                frame_times=[round(float(x), 6) for x in tk])


def _median_filter(x, w):
    if w <= 1:
        return x
    h = w // 2
    xp = np.pad(x, h, mode="edge")
    return np.asarray([np.median(xp[i:i + w]) for i in range(len(x))])


def _local_lags(t, Q, S, rise, fps, lag0, step, win, hop):
    """창(win 프레임)마다 lag0±0.15 s 안에서 lag → 프레임마다 이웃 창 후보 중 (9프레임 평활) 오차 작은 것."""
    n = len(S)
    k = np.arange(n)
    cands = np.arange(lag0 - 0.15, lag0 + 0.15 + step / 2, step)
    centers, lags = [], []
    for a in range(0, max(1, n - win + 1), hop):
        b = min(n, a + win)
        Ssub = S[a:b]
        if np.degrees(np.abs(np.diff(Ssub, axis=0)).sum(0).max()) < 3.0:     # 거의 정지 → 정보 없음
            continue
        cs = [float(np.nanmean(_err(t, Q, Ssub, rise + x + (a + np.arange(b - a)) / fps))) for x in cands]
        centers.append((a + b - 1) / 2); lags.append(float(cands[int(np.nanargmin(cs))]))
    if not lags:
        return np.full(n, lag0)
    centers, lags = np.asarray(centers), np.asarray(lags)
    uniq = np.unique(np.round(lags / step) * step)
    # 프레임별 각 후보 lag 의 오차 (평활)
    errs = np.stack([np.convolve(np.nan_to_num(_err(t, Q, S, rise + u + k / fps), nan=1e3), np.ones(9) / 9, "same") for u in uniq])
    near = np.abs(centers[None, :] - k[:, None]).argmin(1)          # 가장 가까운 창
    out = np.empty(n)
    for i in range(n):
        # 가까운 창 3개의 lag 만 후보 (먼 곳의 lag 로 튀지 않게)
        j = near[i]
        allowed = np.unique(np.round(lags[max(0, j - 1):j + 2] / step) * step)
        sel = [int(np.argmin(np.abs(uniq - x))) for x in allowed]
        out[i] = uniq[sel[int(np.argmin(errs[sel, i]))]]
    return out


def frame_times(al):
    return list(al["frame_times"])


def align(dataset_root, side_paths, **kw):
    sides = [load_side(p) for p in side_paths]
    eps = load_dataset(dataset_root)
    res, used = {}, set()
    for ep in eps:
        cands = [align_episode(s, ep, **kw) for s in sides]
        cands = [c for c in cands if c is not None and (c["side_log"], c["record_rise"]) not in used]
        if not cands:
            res[ep["episode"]] = None
            continue
        c = min(cands, key=lambda x: x["residual_deg"])
        used.add((c["side_log"], c["record_rise"]))
        res[ep["episode"]] = c
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("out")
    ap.add_argument("--side", nargs="+", required=True)
    a = ap.parse_args()
    res = align(a.dataset, a.side)
    Path(a.out).write_text(json.dumps(dict(dataset=str(a.dataset), joints=JOINTS,
                                           episodes={str(k): v for k, v in res.items()}), indent=1))
    for k, v in res.items():
        if v is None:
            print(f"ep {k}: 맞는 /record 구간 없음")
            continue
        print(f"ep {k}: {'OK ' if v['ok'] else 'CHECK'} offset {v['offset_from_record_s']:+.3f}s (record {v['record_len_s']}s, "
              f"frames {v['n_frames']}={v['n_frames'] / v['fps']:.2f}s) lag {v['lag_range_s'][0]:+.3f}~{v['lag_range_s'][1]:+.3f}s 계단 {len(v['lag_steps'])}회 "
              f"잔차(움직임) {v['residual_moving_deg']:.3f}° vs 1프레임 어긋나면 {v['residual_moving_if_1frame_off_deg']:.3f}° "
              f"p95 {v['residual_p95_deg']:.3f}° sharp {v['sharpness_deg_at_0p1s']:.2f}° motion {v['motion_std_max_deg']:.1f}°")



if __name__ == "__main__":
    main()
