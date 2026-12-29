"""3-2: per-frame green-finger features from head cam (observation.images.left_view).
Usage: python s2_video_feats.py <dataset_root> <out_dir>   -> <out_dir>/vfeat_XXX.npz per episode"""
import sys, pathlib, numpy as np, cv2
from multiprocessing import Pool
root, outd = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); outd.mkdir(parents=True, exist_ok=True)
HSV_LO, HSV_HI = (72, 70, 40), (102, 255, 255)   # from ep10 finger pixels (5-95 pct H 76-99, S>=75)
MIN_AREA = 40
K3, K5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
NAMES = ['area_tot', 'ncomp', 'a1', 'a2', 'len1', 'len2', 'wid1', 'wid2', 'd', 'r', 'tipmin', 'tipmax', 'tipmin_r',
         'ang', 'cx', 'cy', 'bw', 'bh', 'hull_ratio', 'silver', 'visible']

def comp_geom(lbl, k, st):
    ys, xs = np.nonzero(lbl == k)
    p = np.stack([xs, ys], 1).astype(np.float32); c = p.mean(0)
    cov = np.cov((p - c).T) if len(p) > 2 else np.eye(2)
    w, v = np.linalg.eigh(cov); ax = v[:, 1]
    proj = (p - c) @ ax
    e1, e2 = c + ax * proj.min(), c + ax * proj.max()
    return c, 4 * np.sqrt(max(w[1], 1e-6)), 4 * np.sqrt(max(w[0], 1e-6)), ax, (e1, e2), p

def feats(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, HSV_LO, HSV_HI)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K5)
    n, lbl, st, cen = cv2.connectedComponentsWithStats(m, 8)
    areas = st[1:, cv2.CC_STAT_AREA]; order = np.argsort(-areas); keep = [o + 1 for o in order if areas[o] >= MIN_AREA]
    out = np.full(len(NAMES), np.nan, np.float32)
    out[0] = float(areas[areas >= MIN_AREA].sum()) if len(areas) else 0.; out[1] = len(keep); out[-1] = 0
    if not keep: return out
    g1 = comp_geom(lbl, keep[0], st); out[2] = st[keep[0], 4]; out[4] = g1[1]; out[6] = g1[2]
    out[14], out[15] = g1[0]
    if len(keep) < 2: return out
    g2 = comp_geom(lbl, keep[1], st); out[3] = st[keep[1], 4]; out[5] = g2[1]; out[7] = g2[2]
    d = np.linalg.norm(g1[0] - g2[0]); L = max((g1[1] + g2[1]) / 2, 1.)
    out[8], out[9] = d, d / L
    tips = [np.linalg.norm(a - b) for a in g1[4] for b in g2[4]]
    out[10], out[11], out[12] = min(tips), max(tips), min(tips) / L
    out[13] = abs(float(g1[3] @ g2[3]))
    pts = np.vstack([g1[5], g2[5]]); out[14], out[15] = pts.mean(0)
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32)); out[16], out[17] = w, h
    hull = cv2.convexHull(pts.astype(np.int32)); ha = cv2.contourArea(hull)
    out[18] = ha / max(out[2] + out[3], 1)
    hm = np.zeros(m.shape, np.uint8); cv2.fillConvexPoly(hm, hull, 1); inside = (hm > 0) & (m == 0)
    sv = hsv[inside]; out[19] = float(((sv[:, 1] < 50) & (sv[:, 2] > 140)).mean()) if len(sv) else 0.
    out[20] = float(min(out[2], out[3]) >= 60)
    return out

def run(mp4):
    ep = int(mp4.stem.split('_')[-1]); cap = cv2.VideoCapture(str(mp4)); rows = []
    while True:
        ok, f = cap.read()
        if not ok: break
        rows.append(feats(f))
    np.savez(outd / f'vfeat_{ep:03d}.npz', X=np.stack(rows), names=np.array(NAMES))
    return ep, len(rows)

if __name__ == '__main__':
    mp4s = sorted((root / 'videos').rglob('episode_*.mp4'))
    with Pool(14) as p:
        for r in p.imap_unordered(run, mp4s): print(r, flush=True)
