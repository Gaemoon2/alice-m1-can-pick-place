"""그리퍼 action에 역 1차 필터를 적용한 새 데이터셋을 만든다 (원본은 건드리지 않음).

녹화된 그리퍼 action(q_d)은 AAM 그리퍼 OneEuro(min_cutoff 0.6 Hz, beta 0) = 1차 저역통과
(tau = 1/(2*pi*0.6) = 0.265 s)를 거친 값이다. 역필터로 필터 전 명령(Command 9)을 복원한다.
    x[k] = q[k-1] + (q[k] - q[k-1]) / alpha,  alpha = 1 - exp(-dt/tau),  x[0] = q[0]
검증(runs/s0_20261204): Command 9와 평균 오차 0.018 -> 0.0015 rad.

사용: python -I make_invgrip_dataset.py <src> <dst> --drop 0 1
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

GRIP = 15  # r_gripper index in action/state
TAU = 0.265
FPS = 30.0
QS = [0.01, 0.10, 0.50, 0.90, 0.99]


def fix_stale(q, thr=0.005):
    """움직이는 중에 같은 q_d가 두 프레임 연속 기록된 경우(녹화 샘플링 지터로 이전 메시지 재사용)
    그 프레임을 앞뒤 평균으로 바꾼다. 안 바꾸면 역필터가 다음 프레임에 두 프레임치 변화를 몰아 넣어
    0.4~0.7 rad 스파이크가 생긴다."""
    q = q.copy(); n = 0
    for k in range(2, len(q) - 1):
        if q[k] == q[k - 1] and abs(q[k + 1] - q[k]) > thr and abs(q[k - 1] - q[k - 2]) > thr:
            q[k] = 0.5 * (q[k - 1] + q[k + 1]); n += 1
    return q, n


def inv_filter(q, alpha):
    x = np.empty_like(q)
    x[0] = q[0]
    x[1:] = q[:-1] + (q[1:] - q[:-1]) / alpha
    return np.clip(x, 0.0, 0.7)


def stats(arr):
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    d = dict(min=a.min(0), max=a.max(0), mean=a.mean(0), std=a.std(0))
    out = {k: v.tolist() for k, v in d.items()}
    out['count'] = [len(a)]
    for q in QS:
        out[f'q{int(round(q*100)):02d}'] = np.quantile(a, q, axis=0).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--drop', type=int, nargs='*', default=[])
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    assert not dst.exists(), f'{dst} already exists'
    info = json.loads((src / 'meta/info.json').read_text())
    assert info['features']['action']['names'][0][GRIP] == 'r_gripper'
    fps = float(info['fps']); alpha = 1 - np.exp(-(1 / fps) / TAU)
    eps = [json.loads(l) for l in (src / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
    old_stats = {json.loads(l)['episode_index']: json.loads(l) for l in (src / 'meta/episodes_stats.jsonl').read_text().splitlines() if l.strip()}
    emap_src = json.loads((src / 'meta/episode_map.json').read_text())
    keep = [e for e in eps if e['episode_index'] not in set(a.drop)]
    vkeys = [k for k, v in info['features'].items() if v.get('dtype') == 'video']

    (dst / 'data/chunk-000').mkdir(parents=True)
    for k in vkeys: (dst / f'videos/chunk-000/{k}').mkdir(parents=True)
    (dst / 'meta').mkdir()

    new_eps, new_stats, new_to_src, gidx, report = [], [], {}, 0, []
    for new_i, e in enumerate(keep):
        old_i = e['episode_index']
        df = pd.read_parquet(src / f'data/chunk-000/episode_{old_i:06d}.parquet')
        A = np.stack(df['action'].values).astype(np.float32)
        q = A[:, GRIP].astype(np.float64)
        qf, n_stale = fix_stale(q)
        x = inv_filter(qf, alpha)
        A[:, GRIP] = x.astype(np.float32)
        n = len(df)
        df['action'] = list(A)
        df['episode_index'] = new_i
        df['index'] = np.arange(gidx, gidx + n, dtype=np.int64)
        assert np.array_equal(df['frame_index'].values, np.arange(n))
        df.to_parquet(dst / f'data/chunk-000/episode_{new_i:06d}.parquet', index=False)
        for k in vkeys:
            shutil.copy2(src / f'videos/chunk-000/{k}/episode_{old_i:06d}.mp4', dst / f'videos/chunk-000/{k}/episode_{new_i:06d}.mp4')
        st = dict(old_stats[old_i]['stats'])
        for col in ('observation.state', 'action', 'observation.full_state'):
            st[col] = stats(np.stack(df[col].values))
        for col in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index'):
            st[col] = stats(df[col].values)
        new_stats.append({'episode_index': new_i, 'stats': st})
        new_eps.append({**e, 'episode_index': new_i})
        new_to_src[str(new_i)] = old_i
        report.append(dict(new=new_i, src=old_i, frames=n, stale_fixed=n_stale, mean_abs_change=float(np.mean(np.abs(x - q))),
                           max_abs_change=float(np.max(np.abs(x - q)))))
        gidx += n

    (dst / 'meta/episodes.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in new_eps))
    (dst / 'meta/episodes_stats.jsonl').write_text(''.join(json.dumps(s, ensure_ascii=False) + '\n' for s in new_stats))
    for f in ('tasks.jsonl', 'modality.json', 'clip_info.json', 'gripper_convention.json'):
        if (src / 'meta' / f).exists(): shutil.copy2(src / 'meta' / f, dst / 'meta' / f)
    info['total_episodes'] = len(new_eps); info['total_frames'] = gidx
    info['total_videos'] = len(new_eps) * len(vkeys); info['splits'] = {'train': f'0:{len(new_eps)}'}
    (dst / 'meta/info.json').write_text(json.dumps(info, ensure_ascii=False, indent=4))
    o2 = emap_src.get('new_to_orig', {})
    tg = {g: [int(k) for k, v in new_to_src.items() if v in idx] for g, idx in emap_src.get('task_groups_new', {}).items()}
    emap = dict(source=str(src.name), dropped_from_source={str(i): '버림 (2026-12-09)' for i in a.drop},
                new_to_source=new_to_src, new_to_orig={k: o2.get(str(v), v) for k, v in new_to_src.items()},
                orig='pickplace_1204_real 원본 번호', task_groups_new=tg,
                source_episode_map=emap_src)
    (dst / 'meta/episode_map.json').write_text(json.dumps(emap, ensure_ascii=False, indent=1))
    (dst / 'meta/invgrip_info.json').write_text(json.dumps(dict(
        what='action[:, 15] (r_gripper) 만 역 1차 필터로 교체. state·다른 action 축·영상은 원본 그대로',
        why='녹화 그리퍼 action = AAM 출력 q_d(OneEuro min_cutoff 0.6 Hz, beta 0 = 1차 LPF). 팔 action(필터 전 IK 목표)과 기준을 맞추고 디플로이 때 이중 필터를 피하려고 필터 전 명령을 복원',
        formula='x[k] = q[k-1] + (q[k]-q[k-1])/alpha, x[0]=q[0], clip [0, 0.7]',
        stale_fix='움직이는 중 같은 값이 연속 기록된 q_d 프레임은 역필터 전에 앞뒤 평균으로 바꿈 (fix_stale)',
        tau_s=TAU, fps=fps, alpha=alpha,
        validation='runs/s0_20261204: pickplace_1204_test ep0/1 vs 사이드 로그 Command 9, 평균 오차 0.018 -> 0.0015 rad',
        per_episode=report), ensure_ascii=False, indent=1))
    print(f'episodes {len(new_eps)} frames {gidx} alpha {alpha:.4f}')
    for r in report: print(r)


if __name__ == '__main__':
    main()
