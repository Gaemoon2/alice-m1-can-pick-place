"""3-6: r_gripper vs time with right EEF z, ROS episodes (true vs LOO-synth) + estimated examples."""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'gripper/recovery')
from common import *
from s5_synth import synth
from s3_model import viterbi
from s4_predict import combine
B = pathlib.Path('data/lerobot_can_box_waist_head_20261127_grip')
lab = labels(); P = np.load(RUN / 'loo_probs_video.npz'); Q = np.load(RUN / 'loo_probs_traj.npz'); F = np.load(RUN / 'final_probs.npz')
side = json.load(open(B / 'meta/gripper_recovery.json'))['episodes']; o2n = {v['orig_episode']: int(k) for k, v in side.items()}
eps = [10, 11, 13, 16, 20, 21]
fig, axs = plt.subplots(len(eps), 1, figsize=(13, 2.3 * len(eps)), sharex=False)
for ax, ep in zip(axs, eps):
    df = load_pq(ep); z = np.stack(df['observation.full_state'])[:, 29]; t = np.arange(len(df)) / FPS
    if ep in ROS_EPS:
        pred = viterbi(combine(P[str(ep)], Q[str(ep)]), 5, 30, 15); a, s = synth(len(df), edges(pred))
        ax.plot(t, lab[ep]['cmd'], c='#1f77b4', lw=1.6, label='ROS cmd'); ax.plot(t, lab[ep]['state'], c='#1f77b4', lw=1, ls=':', label='ROS state')
        ax.plot(t, a, c='#d62728', lw=1, label='synth cmd (LOO edges)'); ax.plot(t, s, c='#d62728', lw=0.8, ls=':', label='synth state')
        title = f'orig ep{ep} (ros) — synth from leave-one-out predicted edges'
    else:
        b = pd.read_parquet(B / f'data/chunk-000/episode_{o2n[ep]:06d}.parquet')
        ax.plot(t, np.stack(b['action'])[:, 15], c='#d62728', lw=1.4, label='estimated cmd'); ax.plot(t, np.stack(b['observation.state'])[:, 15], c='#d62728', lw=0.8, ls=':', label='estimated state')
        ax.fill_between(t, -0.75, -0.75 + 0.1 * F[str(ep)], color='#999', alpha=0.5, lw=0, label='P(closed)×0.1')
        title = f'orig ep{ep} (estimated) → new ep{o2n[ep]}'
    ax.set_ylim(-0.78, 0); ax.set_ylabel('r_gripper rad'); ax.set_title(title, fontsize=9, loc='left')
    ax2 = ax.twinx(); ax2.plot(t, z, c='#2ca02c', lw=0.8, alpha=0.7); ax2.set_ylabel('R eef z', color='#2ca02c')
    ax.legend(fontsize=7, loc='upper right', ncol=5)
axs[-1].set_xlabel('time (s)'); fig.tight_layout(); fig.savefig(RUN / 'gripper_timeseries.png', dpi=110)
