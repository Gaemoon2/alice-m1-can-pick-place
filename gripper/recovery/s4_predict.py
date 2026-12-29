"""Fit video + traj models on all GT episodes, decode every episode, write edges + review sheets.
Usage: python s4_predict.py  (repo root)"""
import sys, json, numpy as np, pandas as pd, cv2
sys.path.insert(0, 'gripper/recovery')
from common import *
from s3_model import features, fit, viterbi
SWITCH, MIN_CLOSE, MIN_OPEN = 5, 30, 15
lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))

def combine(pv, pt): return 1 / (1 + np.exp(-(lg(pv) + lg(pt))))

def ambiguous_runs(p, lo=0.3, hi=0.7, min_len=FPS):
    m = (p > lo) & (p < hi); e = np.diff(np.r_[0, m.astype(int), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if b - a >= min_len]

def review_sheet(ep, edge_list, outdir):
    cap = cv2.VideoCapture(str(ROOT / f'videos/chunk-000/observation.images.left_view/episode_{ep:06d}.mp4'))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.resize(f, (320, 180)))
    rows = []
    for k, (fr, kind, conf) in enumerate(edge_list):
        idx = [min(max(fr + o, 0), len(frames) - 1) for o in (-30, -12, 0, 12, 24, 36)]   # video lags cmd -> look a bit later
        tiles = []
        for i in idx:
            t = frames[i].copy(); cv2.putText(t, f'{i}', (5, 20), 0, 0.6, (0, 0, 255), 2); tiles.append(t)
        bar = np.full((24, 320 * 6, 3), 255, np.uint8)
        cv2.putText(bar, f'ep{ep} edge#{k} frame {fr} -> {kind}  (min margin p={conf:.2f})', (5, 18), 0, 0.6, (0, 0, 0), 2)
        rows += [bar, np.hstack(tiles)]
    if rows: cv2.imwrite(str(outdir / f'ep{ep:02d}_edges.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])

if __name__ == '__main__':
    lab = labels(); out = {}
    models = {}
    for kind in ('video', 'traj'):
        F = {ep: features(ep, kind) for ep in GT_EPS}
        X = pd.concat([F[e][lab[e]['valid']] for e in GT_EPS]); y = np.concatenate([lab[e]['lab'][lab[e]['valid']] for e in GT_EPS])
        models[kind] = fit(X, y)
    rv = RUN / 'review'; rv.mkdir(exist_ok=True)
    probs = {}
    for ep in range(26):
        pv = models['video'].predict_proba(features(ep, 'video'))[:, 1]
        pt = models['traj'].predict_proba(features(ep, 'traj'))[:, 1]
        p = combine(pv, pt); st = viterbi(p, SWITCH, MIN_CLOSE, MIN_OPEN); probs[str(ep)] = p
        el = []
        for fr, kind in edges(st):
            w = p[max(fr - 15, 0):fr + 15]
            # confidence: how clean the probability flips around the edge
            conf = float(min(np.mean(w[:15] < 0.5) if kind == 'close' else np.mean(w[:15] > 0.5),
                             np.mean(w[15:] > 0.5) if kind == 'close' else np.mean(w[15:] < 0.5)))
            el.append((fr, kind, conf))
        segs = segments(st)
        out[ep] = dict(n=len(p), edges=[[a, b] for a, b, _ in el], edge_conf=[round(c, 2) for *_, c in el],
                       n_grasps=len(segs), close_len=[int(b - a) for a, b in segs],
                       ambiguous=ambiguous_runs(p), p_min_margin=float(np.min(np.abs(p - 0.5))),
                       visible_frac=float((np.load(RUN / f'vfeat/vfeat_{ep:03d}.npz')['X'][:, -1] > 0).mean()))
        if ep in EST_EPS: review_sheet(ep, el, rv)
        print(ep, out[ep]['n_grasps'], out[ep]['close_len'], 'amb', out[ep]['ambiguous'], 'lowconf', [e for e, c in zip(out[ep]['edges'], out[ep]['edge_conf']) if c < 0.8])
    np.savez(RUN / 'final_probs.npz', **probs)
    json.dump({str(k): v for k, v in out.items()}, open(RUN / 'pred_edges.json', 'w'), indent=1)
