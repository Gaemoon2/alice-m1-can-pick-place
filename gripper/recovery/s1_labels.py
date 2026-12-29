"""3-1: ground-truth labels from ROS side log (ep10-14). Adds per-frame cmd gap.
Usage: python s1_labels.py <dataset_root> <grip_recovered_w03a.json> <side_log.jsonl> <out.npz>"""
import json, sys, numpy as np
root, recp, logp, outp = sys.argv[1:5]
rec = json.load(open(recp))
gc_t = []
for line in open(logp):
    if '"command": 9' not in line and '"command":9' not in line: continue
    d = json.loads(line)
    if d.get('topic') == '/aeirobot/alice_mobile/command' and d.get('command') == 9: gc_t.append(d['t_recv'])
gc_t = np.array(sorted(gc_t))
out = {}
for k, e in rec['episodes'].items():
    if not e.get('recovered'): continue
    n = len(e['action_gripper_rad']); tq = e['t0'] + np.arange(n) / 30
    gi = np.clip(np.searchsorted(gc_t, tq, side='right') - 1, 0, len(gc_t) - 1)
    gap = tq - gc_t[gi]
    cmd = np.array(e['action_gripper_rad'])[:, 1]; st = np.array(e['state_gripper_rad'])[:, 1]
    lab = (cmd > -0.4).astype(np.int8); valid = gap <= 0.5
    out[f'cmd_{k}'] = cmd; out[f'state_{k}'] = st; out[f'label_{k}'] = lab; out[f'valid_{k}'] = valid; out[f'gap_{k}'] = gap
    edges = np.flatnonzero(np.diff(lab)) + 1
    print(k, n, 'valid %.3f' % valid.mean(), 'edges', [(int(x), 'close' if lab[x] else 'open', bool(valid[x])) for x in edges])
np.savez(outp, **out)
