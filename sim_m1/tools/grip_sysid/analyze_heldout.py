"""맞춤에 안 쓴 에피소드(held-out)로 시뮬 재현성 검증. 에피소드별 표.
~/isaacsim/python.sh sim_m1/tools/grip_sysid/analyze_heldout.py <out_arm_heldout.json> [<out_arm_fit.json>]
- 팔·허리: 관절별 시뮬-실물 MAE(rad), 명령-실물 MAE(=필터 없을 때 기준), 지연(실물/시뮬 프레임)
- 그리퍼: gripper_source == "ros" 인 에피소드만 (나머지는 영상 추정값이라 정답 아님)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REAL = json.loads((ROOT / "results/arm_sysid/real_arm_all.json").read_text())
N = REAL["names"]
ARM = ["r_sh_p", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "waist_y"]
GI = N.index("r_gripper")


def lag(c, s):
    e = [np.mean(np.abs(c[:len(c) - L] - s[L:])) for L in range(0, 41)]
    return int(np.argmin(e))


def grip_edges(cmd, state, sim):
    c = cmd > -0.4; out = []
    for k in np.where(np.diff(c.astype(int)) != 0)[0] + 1:
        if k < 15 or k + 60 > len(cmd):
            continue
        res = {}
        for nm, s in (("real", state), ("sim", sim)):
            pre, post = np.median(s[k - 15:k - 2]), np.median(s[k + 45:k + 60])
            if abs(post - pre) < 0.3:
                res = None; break
            n = (s[k - 5:k + 45] - pre) / (post - pre)
            res[nm] = (n, int(np.argmax(n[5:] >= 0.5)), int(np.argmax(n[5:] >= 0.9)), post)
        if res:
            out.append((bool(c[k]), res))
    return out


rows = []
fit = set()
files = sys.argv[1:]
for fi, f in enumerate(files):
    res = json.loads(Path(f).read_text())
    for ep, e in res["eps"].items():
        if fi == 1:
            fit.add(ep)
        sim = np.asarray(e["sim"]); T = len(sim)
        d = REAL["eps"][ep]; cmd = np.asarray(d["cmd"])[:T]; st = np.asarray(d["state"])[:T]
        r = {"ep": ep, "T": T, "fit": fi == 1, "gsrc": d["gripper_source"]}
        for j in ARM:
            k = N.index(j)
            if np.ptp(cmd[:, k]) < 0.05:
                continue
            r[j] = (float(np.mean(np.abs(sim[:, k] - st[:, k]))), float(np.mean(np.abs(cmd[:, k] - st[:, k]))),
                    lag(cmd[:, k], st[:, k]), lag(cmd[:, k], sim[:, k]))
        if d["gripper_source"] == "ros":
            ed = grip_edges(cmd[:, GI], st[:, GI], sim[:, GI])
            if ed:
                r["grip"] = {"nmae": float(np.mean([np.mean(np.abs(x["real"][0] - x["sim"][0])) for _, x in ed])),
                             "close_t50": [float(np.mean([x[w][1] for cl, x in ed if cl])) for w in ("real", "sim")],
                             "open_t50": [float(np.mean([x[w][1] for cl, x in ed if not cl])) for w in ("real", "sim")],
                             "close_post": [float(np.mean([x[w][3] for cl, x in ed if cl])) for w in ("real", "sim")]}
        rows.append(r)

print(f"{'ep':5s} {'set':7s} {'T':>5s} | " + " | ".join(f"{j:>13s}" for j in ARM) + " |  (sim-real MAE rad / 필터없음 기준)")
for r in sorted(rows, key=lambda x: int(x["ep"][2:])):
    cells = [(f"{r[j][0]:.3f}/{r[j][1]:.3f}" if j in r else "      -      ") for j in ARM]
    print(f"{r['ep']:5s} {'FIT' if r['fit'] else 'heldout':7s} {r['T']:5d} | " + " | ".join(f"{c:>13s}" for c in cells))
for tag, sel in (("held-out", [r for r in rows if not r["fit"]]), ("fit", [r for r in rows if r["fit"]])):
    if not sel:
        continue
    print(f"\n[{tag} 평균, {len(sel)} eps]  joint: sim-real MAE | 필터 없음(cmd-real) | 지연 실물/시뮬 (프레임)")
    for j in ARM:
        v = [r[j] for r in sel if j in r]
        if v:
            print(f"  {j:8s} {np.mean([x[0] for x in v]):.4f} | {np.mean([x[1] for x in v]):.4f} | {np.mean([x[2] for x in v]):4.1f} / {np.mean([x[3] for x in v]):4.1f}   (n={len(v)})")
print("\n[그리퍼, ROS 실측 에피소드만]")
for r in rows:
    if "grip" in r:
        g = r["grip"]
        print(f"  {r['ep']:5s} {'FIT' if r['fit'] else 'heldout':7s} nMAE {g['nmae']:.3f} | close t50 {g['close_t50'][0]:.1f}/{g['close_t50'][1]:.1f} | "
              f"open t50 {g['open_t50'][0]:.1f}/{g['open_t50'][1]:.1f} | close post {g['close_post'][0]:.3f}/{g['close_post'][1]:.3f}")
