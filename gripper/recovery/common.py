import json, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path('data/lerobot_can_box_waist_head_20261127')
RUN = pathlib.Path('runs/grip_recovery_20261201')
FPS = 30
GT_EPS = [10, 11, 12, 13, 14]
VALID_END = {12: 1601, 14: 1435}          # ROS cmd gap <= 0.5 s before this frame
EXCLUDED = {0: 'test recording, old 0~1.466 normalisation', 1: 'same', 2: 'same', 3: 'same',
            8: 'recording ended abnormally', 12: 'ROS cmd gap 33 s', 14: 'ROS cmd gap 55 s'}
ROS_EPS = [10, 11, 13]
EST_EPS = [4, 5, 6, 7, 9] + list(range(15, 26))
OPEN_CMD, CLOSE_CMD, OPEN_ST, CLOSE_ST = -0.700, -0.080, -0.689, -0.104
RAMP = 12

def load_pq(ep, root=ROOT):
    return pd.read_parquet(root / f'data/chunk-000/episode_{ep:06d}.parquet')

def labels():
    z = np.load(RUN / 'labels.npz'); out = {}
    for ep in GT_EPS:
        n = len(z[f'label_{ep}']); valid = np.ones(n, bool)
        if ep in VALID_END: valid[VALID_END[ep]:] = False
        out[ep] = dict(lab=z[f'label_{ep}'].astype(int), valid=valid, cmd=z[f'cmd_{ep}'], state=z[f'state_{ep}'])
    return out

def edges(lab):
    e = np.flatnonzero(np.diff(lab)) + 1
    return [(int(i), 'close' if lab[i] else 'open') for i in e]

def segments(lab):
    """close segments as (start, end_exclusive)"""
    e = np.diff(np.r_[0, lab, 0]); return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))

def evaluate(pred, lab, valid):
    """frame acc, grasp counts, edge errors (each true edge matched to nearest predicted edge of same kind)."""
    n = valid.sum(); pv, lv = pred[:n], lab[:n]           # valid is a prefix mask
    acc = float((pv == lv).mean())
    te, pe = edges(lv), edges(pv)
    errs = []
    for i, k in te:
        c = [abs(j - i) for j, kk in pe if kk == k]
        errs.append(min(c) if c else 9999)
    # if prefix cut mid-segment, count only fully-closed grasps that start before the cut
    ng_t = sum(1 for s, e in segments(lv)); ng_p = sum(1 for s, e in segments(pv))
    return dict(acc=acc, n_true=ng_t, n_pred=ng_p, errs=errs)
