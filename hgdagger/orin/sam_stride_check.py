"""SAM 마스커를 n 프레임마다만 넣었을 때(비동기 ~10 Hz 흉내) 추적이 유지되는지 확인 (12/11). 로봇·ROS 없음, GPU 사용.

  ~/hgdagger/venv/bin/python ~/hgdagger/hgdagger/orin/sam_stride_check.py ~/hgdagger/sam_deploy \
      --ref ~/hgdagger/sam_deploy/out_bench_<시각>/opt --stride 3 --out ~/hgdagger/sam_stride3

샘플 ep1 의 프레임 t (t % stride == 0) 와 그 순간 state 만 순서대로 step() 에 넣는다 (가속: TRT + CUDA Graph, 엔진 있으면).
비교 기준 = 같은 가속 설정으로 매 프레임 넣은 결과 (jetson_build.sh bench 의 opt/policy_input.mp4, log.jsonl):
  - 이벤트(베이스·잡기·놓기)와 고른 캔
  - 넣은 프레임에서 마스크 IoU (둘 다 마스크 화면인 프레임)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sam_dir", type=Path)
    ap.add_argument("--ref", type=Path, required=True, help="매 프레임 결과 폴더 (policy_input.mp4, log.jsonl)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hgdagger.sam_input import SamInput
    import pyarrow.parquet as pq

    sam = SamInput(a.sam_dir)
    print("accel", sam.cfg, "warmup", sam.warmup(), flush=True)
    sam.reset()
    state = np.array(pq.read_table(a.sam_dir / "sample/episode_000001.parquet", columns=["observation.state"]).column(0).to_pylist())
    cap = cv2.VideoCapture(str(a.sam_dir / "sample/episode_000001_left_view.mp4"))
    ref = cv2.VideoCapture(str(a.ref / "policy_input.mp4"))
    ref_ev = [json.loads(l) for l in open(a.ref / "log.jsonl")]
    log = open(a.out / "log.jsonl", "w")
    ious, ms, ev = [], [], []
    for t in range(len(state)):
        ok, bgr = cap.read(); ok2, rbgr = ref.read()
        if not (ok and ok2):
            break
        if t % a.stride:
            continue
        out, info = sam.step(np.ascontiguousarray(bgr[..., ::-1]), state[t], t / 30.0)   # 촬영 시각(s)
        ms.append(info["ms"])
        log.write(json.dumps(dict(info, frame=t)) + "\n")
        if info.get("event"):
            ev.append((t, info["event"]))
        m1 = out.max(2) > 20
        m2 = rbgr.max(2) > 20
        if info["masked"] and m1.mean() < 0.6 and m2.mean() < 0.6:
            u = (m1 | m2).sum()
            ious.append((m1 & m2).sum() / u if u else 1.0)
    ref_events = [(x["t"], x["event"]) for x in ref_ev if x.get("event")]
    print("== 이벤트 (stride", a.stride, ")")
    for t, e in ev:
        print(f"  t{t}: {e}")
    print("== 기준(매 프레임) 이벤트")
    for t, e in ref_events:
        print(f"  t{t}: {e}")
    ious = np.array(ious); ms = np.array(ms)
    trk = ms[ms > 5]
    r = dict(stride=a.stride, frames_in=len(ms), masked_compared=len(ious),
             iou_median=float(np.median(ious)) if len(ious) else None,
             iou_p5=float(np.percentile(ious, 5)) if len(ious) else None,
             iou_min=float(ious.min()) if len(ious) else None,
             frac_iou_below_0p8=float((ious < 0.8).mean()) if len(ious) else None,
             ms_tracking_median=float(np.median(trk)) if len(trk) else None,
             ms_tracking_p95=float(np.percentile(trk, 95)) if len(trk) else None)
    print(json.dumps(r))
    (a.out / "summary.json").write_text(json.dumps(dict(r, events=ev, ref_events=ref_events), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
