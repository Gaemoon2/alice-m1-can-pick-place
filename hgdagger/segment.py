"""사이드 로그 → 개입(사람 조작) 구간. 실행 루프 명세 분할 절차 3–7.

규칙 (설정값, 결과가 바뀌면 같은 녹화를 다시 자른다):
  - onoff 가 True 인 연속 프레임 = 개입 후보
  - loop_state = STOP 프레임에서 다시 끊는다 (split_on_stop)
  - 앞쪽 트림: front=status3 → status 가 3 이 된 시점 + front_s(기본 0.3 s)  [status=2 = 벤더 3 s 램프, 12/4 실측]
               front=on      → 켠 시점 + front_s
  - 뒤쪽 트림 back_s(기본 0.2 s), 길이 min_len(기본 25 = chunk/2) 미만 버림

정렬: sim 은 데이터셋 프레임 k = 사이드 로그 tick frame k (같은 sim 시계).
      실기는 align.py 로 녹화 프레임 k → 사이드 로그(Orin) 시각을 구해 --align 으로 넘긴다(상태·onoff·status 를 시각으로 찾음).

.venv/bin/python hgdagger/segment.py <dataset_root> <out.json> [--front status3|on] [--front-s 0.3] [--back-s 0.2] [--align align.json]
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgdagger import side_log  # noqa: E402


@dataclass
class SegParams:
    front: str = "status3"
    front_s: float = 0.3
    back_s: float = 0.2
    min_len: int = 25
    split_on_stop: bool = True
    fps: float = 30.0


def _last_before(ts, vs, t, default=None):
    i = bisect.bisect_right(ts, t + 1e-9) - 1
    return vs[i] if i >= 0 else default


def segment_episode(L, n_frames: int, p: SegParams, frame_times=None):
    """L = 사이드 로그 줄 목록. 반환: [(start, end_exclusive, info)]."""
    ticks = {l["frame"]: l for l in L if l["k"] == "tick"}
    by_time = frame_times is not None          # 실기: 녹화 프레임 ≠ 노드 tick → 상태는 시각으로 찾는다
    if frame_times is None:
        frame_times = [ticks[k]["t"] if k in ticks else None for k in range(n_frames)]
    tk_t = [l["t"] for l in L if l["k"] == "tick"]
    tk_s = [l["loop_state"] for l in L if l["k"] == "tick"]
    on_ev = [(l["t"], bool(l["d"])) for l in L if l["k"] == "onoff"]
    st_ev = [(l["t"], l["d"]) for l in L if l["k"] == "status"]
    on_t, on_v = [t for t, _ in on_ev], [v for _, v in on_ev]
    st_t, st_v = [t for t, _ in st_ev], [v for _, v in st_ev]
    human, stop, status = [], [], []
    for k, t in enumerate(frame_times):
        if t is None:
            human.append(False); stop.append(True); status.append(None); continue
        human.append(bool(_last_before(on_t, on_v, t, False)))
        status.append(_last_before(st_t, st_v, t))
        if by_time:
            stop.append(_last_before(tk_t, tk_s, t, "STOP") == "STOP" or t > (tk_t[-1] if tk_t else -1))
        else:
            tk = ticks.get(k)
            stop.append(tk is None or tk["loop_state"] == "STOP")
    # onoff True 연속 구간
    raw, k = [], 0
    while k < n_frames:
        if human[k]:
            j = k
            while j < n_frames and human[j]:
                j += 1
            raw.append((k, j)); k = j
        else:
            k += 1
    out = []
    for a, b in raw:
        t_on = frame_times[a]
        pieces = [(a, b)]
        if p.split_on_stop:
            pieces, s = [], a
            for k in range(a, b + 1):
                if k == b or stop[k]:
                    if k > s:
                        pieces.append((s, k))
                    s = k + 1
        for s, e in pieces:
            if p.front == "status3":
                k3 = next((k for k in range(a, b) if status[k] == 3), None)
                if k3 is None:
                    continue
                t_start = frame_times[k3] + p.front_s
            else:
                t_start = t_on + p.front_s
            s2 = next((k for k in range(s, e) if frame_times[k] >= t_start - 1e-9), e)
            e2 = e - int(round(p.back_s * p.fps)) if e == b else e   # 뒤쪽 트림은 실제 끄기 직전에만
            if e2 - s2 >= p.min_len:
                out.append((s2, e2, dict(raw=[a, b], piece=[s, e], t_on=t_on)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--front", default="status3", choices=["status3", "on"])
    ap.add_argument("--front-s", type=float, default=0.3)
    ap.add_argument("--back-s", type=float, default=0.2)
    ap.add_argument("--min-len", type=int, default=25)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--align", type=Path, help="실기: align.py 출력 (에피소드별 사이드 로그와 frame_times)")
    a = ap.parse_args()
    p = SegParams(front=a.front, front_s=a.front_s, back_s=a.back_s, min_len=a.min_len)
    eps = [json.loads(l) for l in (a.dataset / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    al = json.loads(a.align.read_text())["episodes"] if a.align else None
    segs, rows = [], []
    cache = {}
    for e in eps:
        ft = None
        if al is not None:
            x = al.get(str(e["episode_index"]))
            if x is None:
                print(f"ep {e['episode_index']}: 정렬 없음 → 건너뜀"); continue
            if not x.get("ok"):
                print(f"ep {e['episode_index']}: 정렬 품질 확인 필요(ok=false) — 그대로 씀")
            e = dict(e, side_log=x["side_log"]); ft = x["frame_times"]
            assert len(ft) == e["length"], (len(ft), e["length"])
        if e["side_log"] not in cache:
            cache[e["side_log"]] = side_log.read(e["side_log"])
        L = cache[e["side_log"]]
        meta = next(l for l in L if l["k"] == "meta")
        for s, t, info in segment_episode(L, e["length"], p, frame_times=ft):
            segs.append(dict(episode=e["episode_index"], start=s, end=t, length=t - s, round=a.round,
                             ckpt=meta.get("ckpt") or meta.get("engine"), side_log=e["side_log"], **info))
        n = sum(x["length"] for x in segs if x["episode"] == e["episode_index"])
        rows.append(dict(episode=e["episode_index"], frames=e["length"], segments=sum(x["episode"] == e["episode_index"] for x in segs),
                         label_frames=n))
    a.out.write_text(json.dumps(dict(dataset=str(a.dataset), params=asdict(p), segments=segs, per_episode=rows), indent=1))
    for r in rows:
        print(r)
    print(f"total {len(segs)} segments, {sum(s['length'] for s in segs)} frames, "
          f"mean {sum(s['length'] for s in segs) / max(1, len(segs)):.1f}")


if __name__ == "__main__":
    main()
