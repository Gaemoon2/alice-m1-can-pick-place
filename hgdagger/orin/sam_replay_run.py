"""실기 실행 로그(원본 영상 + joint_states)를 마스커에 다시 넣어 캔 보정 전/후 비교 (12/11). 로봇·ROS 없음, GPU 사용.

  ~/hgdagger/venv/bin/python ~/hgdagger/hgdagger/orin/sam_replay_run.py ~/hgdagger/logs/r0_20261211_162139_live_noteleop \
      --sam-dir ~/hgdagger/sam_deploy --out ~/hgdagger/replay_twocan

실행 로그의 SAM 'base' 이벤트마다: 그 시각부터 --sec 초 동안의 원본 프레임을 --stride 마다(실기 비동기 ~10 Hz 흉내)
첫 프레임 강제 베이스로 넣는다. 보정 끔(off) / 켬(on: 왼쪽 무시 + 붙은 두 캔 자름 + 번짐 자름) 두 번.
결과: 이벤트별 고른 캔 마스크 높이·면적, 자름 횟수, 비교 그림 ev<k>.jpg (왼쪽 off | 오른쪽 on, 첫 프레임과 마지막 프레임).
"""
import argparse
import bisect
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--sam-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sec", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--left-x", type=float, default=250.0)
    ap.add_argument("--max-h", type=float, default=75.0)
    ap.add_argument("--keep-h", type=int, default=62)
    ap.add_argument("--grow", type=float, default=1.5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hgdagger.sam_input import SamInput, install_can_filters, js_to_state19

    side = [json.loads(l) for l in open(a.run_dir / "side.jsonl")]
    js = [r for r in side if r["k"] == "js"]
    js_t = [r["t"] for r in js]
    bases = [r for r in side if r["k"] == "sam" and str(r.get("event") or "").startswith("base") and "no free" not in r["event"]]
    idx = [json.loads(l) for l in open(a.run_dir / "images_idx.jsonl")]
    img_t = [r["t"] for r in idx]
    f = open(a.run_dir / "images.bin", "rb")

    def frame(i):
        f.seek(idx[i]["off"]); return cv2.imdecode(np.frombuffer(f.read(idx[i]["n"]), np.uint8), 1)

    def state(t):
        k = min(max(bisect.bisect_left(js_t, t), 0), len(js) - 1)
        return js_to_state19(js[k]["name"], js[k]["pos"])

    sam = SamInput(a.sam_dir, left_x=a.left_x, max_h=a.max_h, keep_h=a.keep_h, grow=a.grow)
    rm = sys.modules["deploy_mask"].rm
    print("accel", sam.cfg, "warmup", sam.warmup(), flush=True)

    def height(m):
        if m is None or not m.any():
            return 0
        ys = np.nonzero(m.any(1))[0]; return int(ys[-1] - ys[0] + 1)

    res = []
    for k, b in enumerate(bases):
        t0 = b["img_t"] if b.get("img_t") else b["t"]
        i0 = max(bisect.bisect_left(img_t, t0) - 1, 0)
        i1 = bisect.bisect_left(img_t, t0 + a.sec)
        row = dict(ev=k, live_event=b["event"])
        shots = {}
        for tag, on in (("off", False), ("on", True)):
            install_can_filters(rm, a.left_x if on else 0.0, a.max_h if on else 0.0, a.keep_h, sam.fix_stats)
            sam.grow = a.grow if on else 0.0
            sam.fix_stats.clear()
            sam.reset(force_base=True)
            first = last = None; h0 = area0 = None; hmax = 0; ev = None
            for i in range(i0, i1, a.stride):
                bgr = frame(i)
                out, info = sam.step(np.ascontiguousarray(bgr[..., ::-1]), state(idx[i]["t"]), idx[i]["t"])
                ev = ev or info.get("event")
                c = sam.m.masks[1] if getattr(sam.m, "masks", None) else None
                vis = np.ascontiguousarray(out[..., ::-1])
                if first is None and info.get("masked"):
                    first, h0, area0 = vis, height(c), int(c.sum()) if c is not None else 0
                if info.get("masked"):
                    last = vis
                    shown = (vis.max(2) > 20)
                    hmax = max(hmax, height(c))
            row[tag] = dict(event=ev, h_first=h0, area_first=area0, h_max_raw=hmax, **dict(sam.fix_stats))
            shots[tag] = (first, last)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        res.append(row)
        tiles = []
        for tag in ("off", "on"):
            fi, la = shots[tag]
            blank = np.zeros((360, 640, 3), np.uint8)
            col = np.vstack([x if x is not None else blank for x in (fi, la)])
            cv2.putText(col, tag, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            tiles.append(col)
        cv2.imwrite(str(a.out / f"ev{k}.jpg"), cv2.resize(np.hstack(tiles), None, fx=0.5, fy=0.5))
    (a.out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
