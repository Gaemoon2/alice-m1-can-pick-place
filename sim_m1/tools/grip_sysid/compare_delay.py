"""지연 프레임 값별 시뮬 재생 결과 비교 (팔·허리 + ROS 그리퍼).
~/isaacsim/python.sh sim_m1/tools/grip_sysid/compare_delay.py 5=a.json,b.json 6=c.json 7=d.json
- 같은 에피소드가 여러 파일에 있으면 뒤 파일 값을 씀.
- ep9 는 1224 프레임까지만 (그 뒤는 실물이 명령을 안 따름, 데이터에서 잘라냄).
- shift: 시뮬 궤적을 L 프레임 늦췄을 때 실물과 MAE 최소가 되는 L (+ 면 시뮬이 실물보다 빠름). 움직임 큰 관절만.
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
CUT = {"ep9": 1224}
FIT = {"ep10", "ep11", "ep13"}


def shift(sim, real):
    e = {L: np.mean(np.abs(sim[:len(sim) - L] - real[L:])) if L >= 0 else np.mean(np.abs(sim[-L:] - real[:L]))
         for L in range(-10, 11)}
    return min(e, key=e.get)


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
            res[nm] = (n, int(np.argmax(n[5:] >= 0.5)))
        if res:
            out.append((bool(c[k]), res))
    return out


summary = {}
for arg in sys.argv[1:]:
    tag, files = arg.split("=", 1)
    eps = {}
    for f in files.split(","):
        eps.update(json.loads(Path(f).read_text())["eps"])
    rows = []
    for ep, e in eps.items():
        sim = np.asarray(e["sim"]); T = min(len(sim), CUT.get(ep, len(sim))); sim = sim[:T]
        d = REAL["eps"][ep]; cmd = np.asarray(d["cmd"])[:T]; st = np.asarray(d["state"])[:T]
        if not np.isfinite(sim).all():
            print(f"[{tag}] {ep}: NaN in sim, skipped"); continue
        r = {"ep": ep, "fit": ep in FIT, "mae": {}, "shift": []}
        for j in ARM:
            k = N.index(j)
            if np.ptp(cmd[:, k]) < 0.05:
                continue
            r["mae"][j] = float(np.mean(np.abs(sim[:, k] - st[:, k])))
            if np.ptp(cmd[:, k]) > 0.3:
                r["shift"].append(shift(sim[:, k], st[:, k]))
        if d["gripper_source"] == "ros":
            ed = grip_edges(cmd[:, GI], st[:, GI], sim[:, GI])
            if ed:
                r["g_nmae"] = float(np.mean([np.mean(np.abs(x["real"][0] - x["sim"][0])) for _, x in ed]))
                r["g_close"] = [float(np.mean([x[w][1] for cl, x in ed if cl])) for w in ("real", "sim")]
                r["g_open"] = [float(np.mean([x[w][1] for cl, x in ed if not cl] or [np.nan])) for w in ("real", "sim")]
        rows.append(r)
    summary[tag] = rows

tags = list(summary)
print(f"\n[팔·허리 관절별 sim-real MAE (rad), 전체 에피소드 평균]   " + "  ".join(f"delay{t:>2s}" for t in tags))
for j in ARM:
    print(f"  {j:8s}" + "".join(f"  {np.mean([r['mae'][j] for r in summary[t] if j in r['mae']]):.4f} " for t in tags))
print("  평균    " + "".join(f"  {np.mean([np.mean(list(r['mae'].values())) for r in summary[t]]):.4f} " for t in tags))
for sel, nm in ((lambda r: r["fit"], "맞춤 3개"), (lambda r: not r["fit"], "나머지 14개")):
    print(f"  ({nm})" + "".join(f"  {np.mean([np.mean(list(r['mae'].values())) for r in summary[t] if sel(r)]):.4f} " for t in tags))
print("\n[시뮬이 실물보다 몇 프레임 빠른가 (shift, 0 이 이상적)]")
for t in tags:
    s = [x for r in summary[t] for x in r["shift"]]
    print(f"  delay{t}: 평균 {np.mean(s):+.2f}, 중앙 {np.median(s):+.1f}, 분포 {dict(zip(*np.unique(s, return_counts=True)))}")
print("\n[에피소드별 팔 평균 MAE (rad)]")
eps = sorted({r["ep"] for t in tags for r in summary[t]}, key=lambda x: int(x[2:]))
print("  ep     " + "".join(f"  delay{t:>2s}" for t in tags))
for ep in eps:
    vals = []
    for t in tags:
        r = next((r for r in summary[t] if r["ep"] == ep), None)
        vals.append(f"  {np.mean(list(r['mae'].values())):.4f} " if r else "     -   ")
    print(f"  {ep:5s}{'*' if ep in FIT else ' '}" + "".join(vals))
print("\n[그리퍼 (ROS 실측 에피소드), nMAE | 닫힘 t50 실물/시뮬 | 열림 t50 실물/시뮬]")
for t in tags:
    for r in summary[t]:
        if "g_nmae" in r:
            print(f"  delay{t} {r['ep']:5s}{'*' if r['fit'] else ' '} {r['g_nmae']:.3f} | {r['g_close'][0]:.1f}/{r['g_close'][1]:.1f} | {r['g_open'][0]:.1f}/{r['g_open'][1]:.1f}")
