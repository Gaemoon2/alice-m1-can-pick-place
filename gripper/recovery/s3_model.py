"""3-2/3-3: frame classifier P(closed cmd) from video + trajectory features, Viterbi decode, LOO validation.
Usage: python s3_model.py   (run from repo root)"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'gripper/recovery')
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier

VNAMES = None
def video_feats(ep):
    global VNAMES
    v = np.load(RUN / f'vfeat/vfeat_{ep:03d}.npz'); X = v['X'].astype(float); VNAMES = list(v['names'])
    vis = X[:, -1] > 0
    df = pd.DataFrame(X[:, :-1], columns=VNAMES[:-1])
    df.loc[~vis, ['d', 'r', 'tipmin', 'tipmax', 'tipmin_r', 'ang', 'bw', 'bh', 'hull_ratio', 'silver']] = np.nan
    df['visible'] = vis.astype(float)
    cols = {}
    key = ['r', 'tipmin_r', 'tipmin', 'd', 'hull_ratio', 'ang', 'silver', 'bw', 'bh', 'area_tot', 'cx', 'cy', 'len1', 'visible']
    for c in key:
        s = df[c]; cols[c] = s
        for w in (7, 21, 45):
            cols[f'{c}_med{w}'] = s.rolling(w, center=True, min_periods=1).median()
        cols[f'{c}_past30'] = s.rolling(30, min_periods=1).mean().shift(1)
        cols[f'{c}_fut30'] = s[::-1].rolling(30, min_periods=1).mean()[::-1].shift(-1)
    out = pd.DataFrame(cols)
    # cmd leads video (~7 fr to state mid-cross, ~25 fr to settle): add video features from the future
    for c in ['r', 'tipmin_r', 'd', 'hull_ratio', 'bw', 'silver']:
        for sh in (10, 20, 30):
            out[f'{c}_med21_f{sh}'] = out[f'{c}_med21'].shift(-sh)
    return out

def traj_feats(ep):
    df = load_pq(ep); a = np.stack(df['action'])[:, 8:15].astype(float); fs = np.stack(df['observation.full_state']).astype(float)
    eef = fs[:, 27:30].copy()
    # EEF updates slower than 30 fps: keep first sample of each repeated run, interpolate the rest
    keep = np.r_[True, np.abs(np.diff(eef, axis=0)).max(1) > 0]; idx = np.flatnonzero(keep)
    eef = np.stack([np.interp(np.arange(len(eef)), idx, eef[idx, j]) for j in range(3)], 1)
    base = pd.DataFrame(np.c_[a, eef], columns=[f'q{j}' for j in range(7)] + ['ex', 'ey', 'ez'])
    base = base.rolling(5, center=True, min_periods=1).mean()
    cols = dict(base)
    for c in base.columns:
        v = base[c].diff(4) * FPS / 4; cols[f'{c}_vel'] = v.rolling(5, center=True, min_periods=1).mean()
    for c in ['ex', 'ey', 'ez', 'q3', 'q0']:
        s = base[c]
        for w, nm in ((45, '45'), (90, '90')):
            past = s.rolling(w, min_periods=1); fut = s[::-1].rolling(w, min_periods=1)
            cols[f'{c}_pmean{nm}'] = past.mean(); cols[f'{c}_fmean{nm}'] = fut.mean()[::-1]
            cols[f'{c}_pmin{nm}'] = past.min(); cols[f'{c}_fmin{nm}'] = fut.min()[::-1]
            cols[f'{c}_pmax{nm}'] = past.max(); cols[f'{c}_fmax{nm}'] = fut.max()[::-1]
            cols[f'{c}_fslope{nm}'] = (s.shift(-w).ffill() - s) / w
            cols[f'{c}_pslope{nm}'] = (s - s.shift(w).bfill()) / w
    speed = np.linalg.norm(np.c_[cols['ex_vel'], cols['ey_vel'], cols['ez_vel']], axis=1)
    cols['speed'] = speed
    sp = pd.Series(speed)
    cols['speed_p30'] = sp.rolling(30, min_periods=1).mean(); cols['speed_f30'] = sp[::-1].rolling(30, min_periods=1).mean()[::-1]
    n = len(base); t = np.arange(n)
    cols['t_frac'] = t / n; cols['t_sec'] = t / FPS; cols['t_left'] = (n - t) / FPS
    # cumulative visits to the table (low z) and the box: helps keep the cycle order
    low = (base['ez'] < -0.38).astype(float); box = ((base['ex'] > 0.42) & (base['ez'] > -0.27)).astype(float)
    cols['low_cnt'] = low.cumsum() / FPS; cols['box_cnt'] = box.cumsum() / FPS
    cols['since_low'] = _since(low.values); cols['since_box'] = _since(box.values)
    return pd.DataFrame(cols)

def _since(b):
    out = np.zeros(len(b)); last = -10 ** 6
    for i, x in enumerate(b):
        if x: last = i
        out[i] = min(i - last, 900) / FPS
    return out

def features(ep, kind):
    if kind == 'video': return video_feats(ep)
    if kind == 'traj': return traj_feats(ep)
    return pd.concat([video_feats(ep), traj_feats(ep)], axis=1)

def viterbi(p, switch_cost, min_close=30, min_open=45):
    """2-state decode with log emission and a per-switch cost; then drop segments shorter than min."""
    p = np.clip(p, 1e-3, 1 - 1e-3); L = np.c_[np.log(1 - p), np.log(p)]
    n = len(p); dp = np.zeros((n, 2)); bp = np.zeros((n, 2), int)
    dp[0] = L[0] + np.array([0, -switch_cost * 3])      # prefer starting open
    for i in range(1, n):
        for s in (0, 1):
            stay, sw = dp[i - 1, s], dp[i - 1, 1 - s] - switch_cost
            bp[i, s] = s if stay >= sw else 1 - s; dp[i, s] = max(stay, sw) + L[i, s]
    st = np.zeros(n, int); st[-1] = 0 if dp[-1, 0] + switch_cost * 3 >= dp[-1, 1] else 1
    for i in range(n - 1, 0, -1): st[i - 1] = bp[i, st[i]]
    # remove too-short pieces (merge into neighbours), shortest first
    changed = True
    while changed:
        changed = False
        e = np.flatnonzero(np.diff(np.r_[-1, st, -1]))
        segs = [(e[k], e[k + 1], st[e[k]]) for k in range(len(e) - 1)]
        short = [(b - a, a, b, v) for a, b, v in segs if (b - a) < (min_close if v else min_open) and not (v == 0 and (a == 0 or b == n))]
        if short:
            _, a, b, v = min(short); st[a:b] = 1 - v; changed = True
    return st

def fit(X, y):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                       l2_regularization=1.0, random_state=0)
    return m.fit(X, y)

def loo(kind, switch_costs=(5, 10, 20, 40)):
    lab = labels(); F = {ep: features(ep, kind) for ep in GT_EPS}
    probs = {}
    for ho in GT_EPS:
        tr = [e for e in GT_EPS if e != ho]
        X = pd.concat([F[e][lab[e]['valid']] for e in tr]); y = np.concatenate([lab[e]['lab'][lab[e]['valid']] for e in tr])
        probs[ho] = fit(X, y).predict_proba(F[ho])[:, 1]
    res = {}
    for sc in switch_costs:
        res[sc] = {ep: evaluate(viterbi(probs[ep], sc), lab[ep]['lab'], lab[ep]['valid']) for ep in GT_EPS}
    return probs, res

def summarize(res):
    errs = [x for r in res.values() for x in r['errs']]
    return dict(acc_min=min(r['acc'] for r in res.values()), acc_mean=float(np.mean([r['acc'] for r in res.values()])),
                count_ok=all(r['n_true'] == r['n_pred'] for r in res.values()),
                err_med=float(np.median(errs)), err_max=int(max(errs)))

if __name__ == '__main__':
    report = {}
    for kind in ['video', 'traj', 'both']:
        probs, res = loo(kind)
        for sc, r in res.items():
            s = summarize(r); report[f'{kind}_sc{sc}'] = dict(summary=s, per_ep={str(k): v for k, v in r.items()})
            print(kind, sc, s, {k: (round(v['acc'], 3), v['n_true'], v['n_pred'], v['errs']) for k, v in r.items()})
        np.savez(RUN / f'loo_probs_{kind}.npz', **{str(k): v for k, v in probs.items()})
    json.dump(report, open(RUN / 'loo_report.json', 'w'), indent=1, default=int)
