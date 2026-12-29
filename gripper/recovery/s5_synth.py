"""3-4: synthesize r_gripper action/state from edge lists; self-check vs ROS (ep10/11/13).
Importable: synth(n, edges) -> (action, state)."""
import sys, json, numpy as np
sys.path.insert(0, 'gripper/recovery')
from common import *
K0, K1 = -10, 50   # template window relative to edge (edge = frame where cmd crosses -0.4)

def _templates():
    lab = labels(); tc = {'close': [], 'open': []}; ts = {'close': [], 'open': []}
    for ep in ROS_EPS:
        c, s = lab[ep]['cmd'], lab[ep]['state']
        for e, k in edges(lab[ep]['lab']):
            if e + K0 < 0 or e + K1 > len(c): continue
            seg_s = s[e + K0:e + K1]; seg_c = c[e + K0:e + K1]
            a, b = (OPEN_ST, CLOSE_ST) if k == 'close' else (CLOSE_ST, OPEN_ST)
            ts[k].append((seg_s - seg_s[0]) / (b - seg_s[0]))        # 0 -> 1 progress from start level
            a, b = (OPEN_CMD, CLOSE_CMD) if k == 'close' else (CLOSE_CMD, OPEN_CMD)
            tc[k].append((seg_c - a) / (b - a))
    f = lambda L: np.clip(np.median(np.stack(L), 0), 0, 1)
    return {k: f(v) for k, v in tc.items()}, {k: f(v) for k, v in ts.items()}

TC, TS = None, None
def synth(n, edge_list, cmd_mode='ramp'):
    global TC, TS
    if TC is None: TC, TS = _templates()
    act = np.full(n, OPEN_CMD); st = np.full(n, OPEN_ST)
    ev = sorted(edge_list)
    for j, (e, k) in enumerate(ev):
        nxt = ev[j + 1][0] + K0 if j + 1 < len(ev) else n
        a0 = max(e + K0, 0); idx = np.arange(a0, nxt); kk = np.clip(idx - (e + K0), 0, K1 - K0 - 1)
        tgt_c, tgt_s = (CLOSE_CMD, CLOSE_ST) if k == 'close' else (OPEN_CMD, OPEN_ST)
        v0c = act[a0 - 1] if a0 > 0 else act[0]; v0s = st[a0 - 1] if a0 > 0 else st[0]
        if cmd_mode == 'ramp':   # 12-frame linear ramp centred on the edge (edge = mid-crossing)
            pc = np.clip((idx - (e - RAMP / 2) + 1) / RAMP, 0, 1)
        else:
            pc = TC[k][kk]
        act[idx] = v0c + (tgt_c - v0c) * pc
        st[idx] = v0s + (tgt_s - v0s) * TS[k][kk]
    return act.astype(np.float32), st.astype(np.float32)

if __name__ == '__main__':
    lab = labels(); res = {}
    P = np.load(RUN / 'loo_probs_video.npz'); Q = np.load(RUN / 'loo_probs_traj.npz')
    from s3_model import viterbi
    from s4_predict import combine
    for ep in ROS_EPS:
        n = len(lab[ep]['lab']); c, s = lab[ep]['cmd'], lab[ep]['state']
        a1, s1 = synth(n, edges(lab[ep]['lab']))
        pred = viterbi(combine(P[str(ep)], Q[str(ep)]), 5, 30, 15)
        a2, s2 = synth(n, edges(pred))
        res[ep] = dict(true_edges=dict(action_mae=float(np.abs(a1 - c).mean()), state_mae=float(np.abs(s1 - s).mean())),
                       loo_pred_edges=dict(action_mae=float(np.abs(a2 - c).mean()), state_mae=float(np.abs(s2 - s).mean())))
        print(ep, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in res[ep].items()})
    json.dump(res, open(RUN / 'synth_mae.json', 'w'), indent=1)
