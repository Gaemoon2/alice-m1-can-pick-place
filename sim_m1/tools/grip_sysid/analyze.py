"""replay.py 결과 vs 실물 ROS 응답 비교.
python3 analyze.py <replay_out.json> [plot.png]
지표 (전환마다: cmd가 -0.4 를 넘는 프레임 k 기준, 창 k-5 .. k+45):
- t10/t50/t90: 전환 전후 안정값 사이 10/50/90% 도달 프레임 (k 기준, 30 fps)
- nMAE: 창 안에서 (s-s_pre)/(s_post-s_pre) 정규화 곡선의 실물 대비 MAE — 캔 유무로 생기는 닫힘 안정값 차이(실물 -0.10, 시뮬 -0.08)를 제거
- rawMAE: 전 구간 rad MAE (참고)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REAL = json.loads((ROOT / "results/grip_sysid/real_grip.json").read_text())
W0, W1 = 5, 45


def edges(cmd):
    c = np.asarray(cmd) > -0.4
    return [(int(k), bool(c[k])) for k in np.where(np.diff(c.astype(int)) != 0)[0] + 1]


def edge_metrics(s, k):
    s = np.asarray(s)
    if k - 15 < 0 or k + 60 > len(s):
        return None
    pre, post = np.median(s[k - 15:k - 2]), np.median(s[k + 45:k + 60])
    n = (s[k - W0:k + W1] - pre) / (post - pre + 1e-9)
    t = {}
    for p in (0.1, 0.5, 0.9):
        idx = np.where(n[W0:] >= p)[0]
        t[p] = int(idx[0]) if len(idx) else None
    return n, t, pre, post


def compare(sim_eps):
    rows, nmae, raw = [], [], []
    for ep, d in REAL.items():
        sim = np.asarray(sim_eps[ep]["sim"]); n = len(sim)
        real = np.asarray(d["state"])[:n]; d = dict(d, cmd=d["cmd"][:n])
        raw.append(np.mean(np.abs(sim - real)))
        for k, close in edges(d["cmd"]):
            mr, ms = edge_metrics(real, k), edge_metrics(sim, k)
            if mr is None or ms is None or abs(mr[3] - mr[2]) < 0.3:  # 짧은 깜빡임(완전 전환 아님) 제외
                continue
            nmae.append(np.mean(np.abs(mr[0] - ms[0])))
            mc = edge_metrics(np.asarray(d["cmd"]), k)
            rows.append((ep, k, close, mr[1], ms[1], mr[3], ms[3], mc[1] if mc else None))
    return rows, float(np.mean(nmae)), float(np.mean(raw))


def summarize(rows):
    out = {}
    for lab, cl in (("close", True), ("open", False)):
        rr = [r for r in rows if r[2] == cl]
        f = lambda i, p: np.mean([r[i][p] for r in rr if r[i][p] is not None])  # noqa: E731
        out[lab] = {"real_t50": f(3, .5), "sim_t50": f(4, .5), "real_t90": f(3, .9), "sim_t90": f(4, .9),
                    "real_post": np.mean([r[5] for r in rr]), "sim_post": np.mean([r[6] for r in rr]), "n": len(rr),
                    "cmd_t50": np.mean([r[7][.5] for r in rr if r[7]]), "cmd_t90": np.mean([r[7][.9] for r in rr if r[7]])}
    return out


if __name__ == "__main__":
    res = json.loads(Path(sys.argv[1]).read_text())
    table = []
    for r in res:
        rows, nm, rm = compare(r["eps"])
        s = summarize(rows)
        table.append((nm, r["cfg"], s, rm, max(v.get("link_err", 0) for v in r["eps"].values())))
    print(f"{'name':28s} {'kp':>7s} {'kd':>6s} {'maxF':>6s} {'maxV':>5s} | nMAE  rawMAE | close t50 r/s  t90 r/s | open t50 r/s  t90 r/s | post close r/s")
    c0 = table[0][2]
    print(f"cmd 자체: close t50 {c0['close']['cmd_t50']:.1f} t90 {c0['close']['cmd_t90']:.1f} | open t50 {c0['open']['cmd_t50']:.1f} t90 {c0['open']['cmd_t90']:.1f}  (프레임, 30fps)")
    for nm, c, s, rm, le in sorted(table, key=lambda x: x[0]):
        cl, op = s["close"], s["open"]
        print(f"{c['name']:28s} {c['kp']:7.1f} {c['kd']:6.2f} {c['max_f']:6.2f} {str(c.get('max_v')):>5s} | {nm:.3f} {rm:.3f}  |"
              f"  {cl['real_t50']:4.1f}/{cl['sim_t50']:4.1f}  {cl['real_t90']:4.1f}/{cl['sim_t90']:4.1f} |"
              f"  {op['real_t50']:4.1f}/{op['sim_t50']:4.1f}  {op['real_t90']:4.1f}/{op['sim_t90']:4.1f} |"
              f"  {cl['real_post']:.3f}/{cl['sim_post']:.3f} | open {op['real_post']:.3f}/{op['sim_post']:.3f} | link_err {le:.2f}")
    if len(sys.argv) > 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        best = min(table, key=lambda x: x[0])
        base = [t for t in table if t[1]["name"] == res[0]["cfg"]["name"]][0]
        ep = "ep10"; d = REAL[ep]
        fig, ax = plt.subplots(2, 1, figsize=(11, 6))
        x = np.arange(len(res[0]["eps"][ep]["sim"])) / 30
        for a, (lo, hi) in zip(ax, [(0, len(x)), (200, 290)]):
            a.plot(x[lo:hi], d["cmd"][lo:hi], "k--", lw=1, label="cmd (real)")
            a.plot(x[lo:hi], d["state"][lo:hi], "k", lw=2, label="state (real ROS)")
            for t, col in ((base, "tab:red"), (best, "tab:blue")):
                r = [rr for rr in res if rr["cfg"]["name"] == t[1]["name"]][0]
                a.plot(x[lo:hi], r["eps"][ep]["sim"][lo:hi], color=col, label=f"sim {t[1]['name']}")
            a.set_ylabel("r_gripper [rad]"); a.grid(alpha=.3)
        ax[0].legend(fontsize=8); ax[1].set_xlabel("time [s]  (ep10)")
        fig.tight_layout(); fig.savefig(sys.argv[2], dpi=110)
        print("plot:", sys.argv[2], "best:", best[1])
