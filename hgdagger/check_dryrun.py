"""실기 dry-run 사이드 로그 분석. 실기 노드(`ros_node.py`) 로그 전용.

python3 hgdagger/check_dryrun.py <r0_..._side.jsonl> [--val-mae 1.4]

dry-run 에서 HUMAN 을 보려면 먼저 `s`(start)로 AUTO(발행 없음)에 들어간 뒤 Y on/off 해야 한다
(STOP 중에는 텔레옵 on 이 상태를 바꾸지 않음).
항목
  perf      주기 처리 p50·max, 33 ms 초과 수, 깨진 영상 수
  image     tick 의 img_age 최대·0.3 s 초과 비율 (영상 끊김)
  switch    on → 같은 주기 HUMAN, (사람 신호 없는) off → 0.5 s 뒤 AUTO
  shadow    HUMAN 중 모델 첫 스텝 vs 가장 가까운 시각 텔레옵 명령(Command 11/9) 관절별 평균 차(°), 30° 넘는 튐
  dry       dry-run 인데 발행 기록(src=act 의 c11)이 실제 발행으로 남았는지 → meta.dry_run 확인
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from hgdagger import joint_map as jm
    from hgdagger import side_log
except ImportError:   # Orin: ~/hgdagger/hgdagger
    from hgdagger import joint_map as jm
    from hgdagger import side_log


def analyze(path, val_mae=1.4, period_ms=1000 / 30):
    L = side_log.read(path)
    meta = L[0]
    ticks = [l for l in L if l["k"] == "tick"]
    ev = [l for l in L if l["k"] == "event"]
    res = {"meta": {k: meta.get(k) for k in ("round", "engine", "ckpt_step", "grip", "dry_run", "hz")}}
    # perf
    perf = [l for l in L if l["k"] == "perf"]
    if perf:
        res["perf"] = dict(p50_ms_median=round(float(np.median([p["p50_ms"] for p in perf])), 2),
                           max_ms=round(max(p["max_ms"] for p in perf), 2),
                           over_period=sum(p["over_period"] for p in perf), ticks=sum(p["ticks"] for p in perf),
                           bad_images=perf[-1]["bad_images"],
                           ok=max(p["max_ms"] for p in perf) < period_ms and perf[-1]["bad_images"] == 0)
    # image
    ages = np.asarray([t["img_age"] for t in ticks], float)
    if len(ages):
        res["image"] = dict(max_age_s=round(float(ages.max()), 3), frac_over_0p3=round(float((ages > 0.3).mean()), 4),
                            ok=bool(ages.max() < 0.3))
    # switch
    on_ok, off_waits = [], []
    for o in (l for l in L if l["k"] == "onoff"):
        prev = [t for t in ticks if t["t"] < o["t"]]
        st = prev[-1]["loop_state"] if prev else None
        if o["d"] and st == "AUTO":
            nxt = next((t for t in ticks if t["t"] >= o["t"]), None)
            on_ok.append(nxt is not None and nxt["loop_state"] == "HUMAN")
        if not o["d"] and st == "HUMAN":
            e = next((e for e in ev if e["t"] >= o["t"] and "->" in e["kind"]), None)
            off_waits.append(round(e["t"] - o["t"], 3) if e and e["kind"] == "HUMAN->AUTO" else (e["kind"] if e else None))
    res["switch"] = dict(on_from_auto=f"{sum(on_ok)}/{len(on_ok)}", off_to_auto_wait_s=off_waits,
                         ok=(all(on_ok) and all(isinstance(w, float) and 0.45 <= w <= 0.6 for w in off_waits)) if (on_ok or off_waits) else None)
    res["transitions"] = [(round(e["t"] - L[1]["t"], 2) if len(L) > 1 else e["t"], e["kind"], e["detail"]) for e in ev]
    # shadow vs teleop
    c11 = [(l["t"], l["v"]) for l in L if l["k"] == "c11" and l.get("src") == "teleop"]
    c9 = [(l["t"], l["v"]) for l in L if l["k"] == "c9" and l.get("src") == "teleop"]
    sh = [t for t in ticks if t.get("shadow") and t.get("policy_action") is not None]
    if sh and c11:
        tc = np.asarray([x[0] for x in c11]); t9 = np.asarray([x[0] for x in c9]) if c9 else None
        diffs, dt = [], []
        for t in sh:
            j = int(np.argmin(np.abs(tc - t["t"])))
            v = [float("nan") if x is None else x for x in c11[j][1]]
            g = float("nan")
            if t9 is not None:
                k = int(np.argmin(np.abs(t9 - t["t"]))); g = jm.GRIP_1204.from_cmd(c9[k][1][1])
            human = jm.cmd11_to_policy(v, g)
            diffs.append(np.degrees(np.abs(np.asarray(t["policy_action"], float) - human))); dt.append(abs(tc[j] - t["t"]))
        D = np.asarray(diffs)
        mean = np.nanmean(D, 0)
        res["shadow"] = dict(n=len(sh), match_dt_max_s=round(float(max(dt)), 3),
                             mae_deg=dict(zip(jm.POLICY_JOINTS, np.round(mean, 2).tolist())),
                             mae_deg_mean=round(float(np.nanmean(mean)), 2), jumps_over_30deg=int(np.nansum(D[:, [0, 1, 2, 3, 4, 5, 6, 8]] > 30)),
                             note=f"학습 val 첫 행동 MAE {val_mae}° 는 녹화 action 기준. 사람 명령은 매 순간 다르게 움직이므로 val 의 몇 배까지는 정상 범위")
    elif sh:
        res["shadow"] = dict(n=len(sh), note="텔레옵 명령 기록 없음")
    # dry-run
    res["dry"] = dict(dry_run=meta.get("dry_run"), act_c11_logged=sum(1 for l in L if l["k"] == "c11" and l.get("src") == "act"),
                      note="dry-run 에서 src=act 기록은 '보냈을' 명령(발행 안 함)")
    res["mode_ticks"] = {m: sum(t["loop_state"] == m for t in ticks) for m in ("AUTO", "HUMAN", "STOP")}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("--val-mae", type=float, default=1.4)
    a = ap.parse_args()
    r = analyze(a.log, a.val_mae)
    for k, v in r.items():
        print(f"{k}: {json.dumps(v, ensure_ascii=False)}")
