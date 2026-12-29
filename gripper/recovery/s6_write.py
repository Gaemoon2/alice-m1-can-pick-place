"""3-5: write new dataset with r_gripper (idx 15) replaced in action / observation.state / observation.full_state.
Originals are only read. Usage: python s6_write.py <out_root>"""
import sys, json, shutil, pathlib, numpy as np, pandas as pd
sys.path.insert(0, 'gripper/recovery')
from common import *
from s5_synth import synth
OUT = pathlib.Path(sys.argv[1]); assert not OUT.exists(), f'{OUT} exists'
GI = 15
rec = json.load(open(ROOT / 'grip_recovered_w03a.json'))
pred = json.load(open(RUN / 'pred_edges.json'))
ovr = {k: v for k, v in json.load(open(RUN / 'gripper_edges_override.json')).items() if not k.startswith('_')}
QUALITY = {6: 'no successful grasp; frames ~2900-8061 are the robot being moved through a hallway (not a demo)',
           24: 'no can on table, no grasp attempt detected (gripper open whole episode)',
           25: 'failed attempts / human resets, no grasp detected (gripper open whole episode)',
           23: 'ends while still holding a can (abnormal end)'}
# 2026-12-01 user selection (original numbering): drop 5, 6; 23-25 kept aside for trajectory/video augmentation;
# "ep-k" = drop attempt k and everything after it.
USER_DROP = {5: 'user: drop', 6: 'user: drop (no grasp, hallway footage)',
             23: 'user: augmentation-only (trajectory/video), not in main set',
             24: 'user: augmentation-only (trajectory/video), not in main set',
             25: 'user: augmentation-only (trajectory/video), not in main set'}
# keep through the k-th release, drop the rest. 11/17/22: user "ep-k" (drop attempt k) -> keep k-1 releases.
# 8/12/14: task finished, tail is resets / idle / robot being moved (8 also ends abnormally, 12/14 lose ROS cmd in the tail).
KEEP_RELEASES = {11: 2, 17: 2, 22: 1, 8: 3, 12: 4, 14: 3}
ROS_SRC = set(ROS_EPS) | {12, 14}          # ROS gripper is valid in the kept part of 12/14 (cmd gap <= 0.5 s)
EXCLUDED = {k: v for k, v in {**EXCLUDED, **USER_DROP}.items() if k not in (8, 12, 14)}

def cut_frame(old, el):
    """end (exclusive) = first frame >= 20 after the last kept release where the arm starts to move (speed > 0.1 m/s), max +45."""
    from s3_model import traj_feats
    k = KEEP_RELEASES[old]; opens = [f for f, kk in el if kk == 'open']
    E = opens[k - 1]; sp = traj_feats(old)['speed'].values
    mv = np.flatnonzero(sp[E + 20:E + 46] > 0.1)
    return int(E + 20 + mv[0]) if len(mv) else int(E + 45)

def write_trunc_video(src, dst, n):
    import av
    ic = av.open(str(src)); ist = ic.streams.video[0]
    oc = av.open(str(dst), 'w'); ost = oc.add_stream('libx264', rate=30)
    ost.width, ost.height, ost.pix_fmt = ist.codec_context.width, ist.codec_context.height, 'yuv420p'; ost.options = {'crf': '18'}
    for i, fr in enumerate(ic.decode(ist)):
        if i >= n: break
        f2 = av.VideoFrame.from_ndarray(fr.to_ndarray(format='rgb24'), format='rgb24'); f2.pts = i
        for p in ost.encode(f2): oc.mux(p)
    for p in ost.encode(): oc.mux(p)
    oc.close(); ic.close()

info = json.load(open(ROOT / 'meta/info.json'))
keep = [e for e in range(info['total_episodes']) if e not in EXCLUDED]
(OUT / 'meta').mkdir(parents=True); (OUT / 'data/chunk-000').mkdir(parents=True)
vk = 'observation.images.left_view'; (OUT / f'videos/chunk-000/{vk}').mkdir(parents=True)
side = {'created': '2026-12-01', 'source_dataset': str(ROOT), 'method': 'docs/task2/gripper_recovery_brief.md; gripper/recovery/',
        'index': GI, 'unit': 'rad', 'episodes': {}}
eplines, gidx, total = [], 0, 0
for new, old in enumerate(keep):
    df = load_pq(old); n = len(df)
    if old in ROS_SRC:
        e = rec['episodes'][str(old)]
        a = np.array(e['action_gripper_rad'])[:, 1].astype(np.float32); s = np.array(e['state_gripper_rad'])[:, 1].astype(np.float32)
        lab = (a > -0.4).astype(int); el = edges(lab); src, manual, pmin, amb = 'ros', False, None, []
    else:
        p = pred[str(old)]
        if str(old) in ovr: el = [tuple(x) for x in ovr[str(old)]['edges']]; manual = True
        else: el = [tuple(x) for x in p['edges']]; manual = False
        a, s = synth(n, el); src, pmin, amb = 'estimated', p['p_min_margin'], p['ambiguous']
    trunc = None
    if old in KEEP_RELEASES:
        cut = cut_frame(old, el); trunc = dict(kept_releases=KEEP_RELEASES[old], orig_length=n, kept_frames=cut)
        df, a, s, n = df.iloc[:cut].reset_index(drop=True), a[:cut], s[:cut], cut
        el = [(f, k) for f, k in el if f < cut]; amb = [r for r in amb if r[0] < cut]
    out = df.copy()
    for col, v in (('action', a), ('observation.state', s), ('observation.full_state', s)):
        arr = np.stack(df[col].to_numpy()).astype(np.float32); arr[:, GI] = v
        out[col] = list(arr)
    out['episode_index'] = np.int64(new); out['index'] = np.arange(gidx, gidx + n, dtype=np.int64)
    out.to_parquet(OUT / f'data/chunk-000/episode_{new:06d}.parquet', index=False)
    vsrc, vdst = ROOT / f'videos/chunk-000/{vk}/episode_{old:06d}.mp4', OUT / f'videos/chunk-000/{vk}/episode_{new:06d}.mp4'
    if trunc: write_trunc_video(vsrc, vdst, n)
    else: shutil.copy2(vsrc, vdst)
    eplines.append(dict(json.loads((ROOT / 'meta/episodes.jsonl').read_text().splitlines()[old]), episode_index=new, length=n))
    side['episodes'][str(new)] = dict(orig_episode=old, gripper_source=src, truncated=trunc, edges=[[int(f), k] for f, k in el],
                                      n_grasps=sum(1 for _, k in el if k == 'close'), manual_override=manual,
                                      ambiguous_runs=amb, p_min_margin=pmin, quality_flag=QUALITY.get(old))
    gidx += n; total += n
for old, why in EXCLUDED.items():
    side.setdefault('excluded', {})[str(old)] = why
info.update(total_episodes=len(keep), total_frames=total, total_videos=len(keep), splits={'train': f'0:{len(keep)}'})
json.dump(info, open(OUT / 'meta/info.json', 'w'), indent=4)
(OUT / 'meta/episodes.jsonl').write_text(''.join(json.dumps(l) + '\n' for l in eplines))
for f in ('tasks.jsonl', 'modality.json'): shutil.copy2(ROOT / 'meta' / f, OUT / 'meta' / f)
json.dump(side, open(OUT / 'meta/gripper_recovery.json', 'w'), indent=1)
json.dump({'new_to_orig': {str(i): o for i, o in enumerate(keep)}, 'excluded': {str(k): v for k, v in EXCLUDED.items()}},
          open(OUT / 'meta/episode_map.json', 'w'), indent=1)
json.dump({'joint': 'r_gripper', 'index_in_action_and_state': GI, 'unit': 'rad', 'open': {'cmd': OPEN_CMD, 'state': OPEN_ST},
           'close': {'cmd': CLOSE_CMD, 'state_on_can': CLOSE_ST}, 'range_rad': [-0.7, -0.08], 'revert': True,
           'normalized_alt': {'formula': 'g = (q + 0.7) / 0.62', 'inverse': 'q = g * 0.62 - 0.7', 'meaning': '0 = open, 1 = close',
                              'stored': False},
           'l_gripper': 'untouched (unused, cmd fixed 0)'}, open(OUT / 'meta/gripper_convention.json', 'w'), indent=1)
print('episodes', len(keep), 'frames', total)
