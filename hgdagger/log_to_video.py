"""실기 실행 로그(ros_node 실행 폴더) → 영상(webm, VP8). 로봇·GPU 없음, CPU 만 (12/17).

  .venv/bin/python hgdagger/log_to_video.py runs/orin_logs_1211 runs/orin_logs_1204 --out runs/robot_videos

실행 폴더(images.bin + images_idx.jsonl + side.jsonl) 마다 영상 하나:
  - 왼쪽: 헤드 카메라 원본 (/aeirobot/alice/vr/left_image, 수신 시각 기준)
  - 오른쪽(SAM 실행만): 정책 입력 마스크 화면 (policy_images.bin). 1.5 s 넘게 새 마스크가 없으면 '마스크 없음'
  - 위: 날짜·시각, LIVE/DRY, 모델, 단계(prestart), 정책 모드(AUTO/STOP)
  - 아래: 최근 이벤트(단계 전환·정책 시작/정지·SAM base/grasp/released·자동 상자 밀기·토크 멈춤 등) 4 s 동안
출력: <out>/<YYYY-MM-DD>/<HHMMSS>_<live|dry>_<모델>.webm  + <out>/<날짜>/INDEX.md (시각순 목록)
"""
import argparse
import bisect
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def load_jsonl(p):
    out = []
    if not p.exists():
        return out
    for line in open(p, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def run_info(d: Path):
    side = load_jsonl(d / "side.jsonl")
    meta = next((r for r in side if r.get("k") == "meta"), {})
    eng = Path(meta.get("engine") or "?").name.replace("_fp32.engine", "")
    live = "live" if (not meta.get("dry_run", "dry" in d.name)) and "dry" not in d.name else "dry"
    return side, meta, eng, live


def timeline(side):
    """(t, 글) 이벤트, (t, 단계), (t, 모드)"""
    ev, phase, mode = [], [], []
    for r in side:
        k, t = r.get("k"), r.get("t")
        if k == "prestart":
            phase.append((t, r["to"]))
            ev.append((t, f"[{r['frm']}->{r['to']}] {r.get('msg', '')}"))
        elif k == "event":
            kind, det = r.get("kind", ""), r.get("detail", "")
            if "->" in kind:
                mode.append((t, kind.split("->")[1]))
            ev.append((t, f"{kind} {det}".strip()))
        elif k == "sam" and r.get("event"):
            ev.append((t, f"[SAM] {r['event']}"))
        elif k in ("auto_push", "auto_start", "ens_reset", "torque_stop", "torque"):
            ev.append((t, f"{k} " + " ".join(f"{a}={b}" for a, b in r.items() if a not in ("t", "k"))))
    return sorted(ev), sorted(phase), sorted(mode)


def at(seq, t, default=None):
    i = bisect.bisect_right([x[0] for x in seq], t) - 1
    return seq[i][1] if i >= 0 else default


def convert(d: Path, out_root: Path, fps=15.0, scale=0.6, overwrite=False):
    idx = load_jsonl(d / "images_idx.jsonl")
    if not idx:
        return dict(run=d.name, skip="영상 없음")
    side, meta, eng, live = run_info(d)
    t0, t1 = idx[0]["t"], idx[-1]["t"]
    lt = time.localtime(t0)
    day = time.strftime("%Y-%m-%d", lt)
    name = f"{time.strftime('%H%M%S', lt)}_{live}_{eng}.webm"
    out_dir = out_root / day
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    pidx = load_jsonl(d / "policy_images_idx.jsonl")
    ev, phase, mode = timeline(side)
    info = dict(run=d.name, day=day, file=str(out.relative_to(out_root)), start=time.strftime("%H:%M:%S", lt),
                dur=round(t1 - t0, 1), live=live, model=eng, sam=bool(pidx),
                n_grasp=sum(1 for _, e in ev if e.startswith("[SAM] grasp")),
                auto=[e for _, e in ev if e.startswith(("STOP->AUTO", "AUTO->STOP"))][:6],
                end=next((e for _, e in reversed(ev) if e.startswith("AUTO->STOP")), ""))
    if out.exists() and not overwrite:
        return dict(info, skip="이미 있음")
    W, H = int(640 * scale), int(360 * scale)
    BAR = 40
    cols = 2 if pidx else 1
    size = (W * cols, H + 2 * BAR)
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    f_raw = open(d / "images.bin", "rb")
    f_pol = open(d / "policy_images.bin", "rb") if pidx else None
    rt = [r["t"] for r in idx]
    pt = [r["t"] for r in pidx]
    font = ImageFont.truetype(FONT, 15)
    font_s = ImageFont.truetype(FONT, 13)
    cache = {}

    def frame(f, rows, i, key):
        if cache.get(key, (None,))[0] == i:
            return cache[key][1]
        f.seek(rows[i]["off"])
        img = cv2.imdecode(np.frombuffer(f.read(rows[i]["n"]), np.uint8), 1)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA) if img is not None else np.zeros((H, W, 3), np.uint8)
        cache[key] = (i, img)
        return img

    n = int((t1 - t0) * fps) + 1
    for j in range(n):
        tt = t0 + j / fps
        canvas = np.zeros((size[1], size[0], 3), np.uint8)
        i = max(bisect.bisect_right(rt, tt) - 1, 0)
        canvas[BAR:BAR + H, :W] = frame(f_raw, idx, i, "raw")
        mask_note = None
        if pidx:
            k = bisect.bisect_right(pt, tt) - 1
            if k >= 0 and tt - pt[k] <= 1.5:
                canvas[BAR:BAR + H, W:] = frame(f_pol, pidx, k, "pol")
            else:
                mask_note = "마스크 없음"
        im = Image.fromarray(canvas[..., ::-1])
        dr = ImageDraw.Draw(im)
        ph, md = at(phase, tt, "IDLE"), at(mode, tt, "STOP")
        head = (f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(tt))}  {live.upper()}  {eng}  "
                f"단계 {ph}  정책 {md}")
        dr.text((6, 10), head, font=font, fill=(255, 220, 0) if md == "AUTO" else (230, 230, 230))
        if pidx:
            dr.text((6, BAR + 2), "원본", font=font_s, fill=(0, 255, 255))
            dr.text((W + 6, BAR + 2), "SAM 마스크 (정책 입력)", font=font_s, fill=(0, 255, 0))
            if mask_note:
                dr.text((W + 6, BAR + H // 2), mask_note, font=font, fill=(150, 150, 150))
        recent = [e for te, e in ev if tt - 4.0 <= te <= tt][-2:]
        for r_i, e in enumerate(recent):
            col = (255, 90, 90) if any(w in e for w in ("STOP", "!!", "중단", "실패", "torque", "거부")) else (120, 180, 255)
            dr.text((6, BAR + H + 2 + 18 * r_i), e[:110 if cols == 2 else 55], font=font_s, fill=col)
        wr.write(np.asarray(im)[..., ::-1].copy())
    wr.release()
    f_raw.close()
    f_pol and f_pol.close()
    return dict(info, size_mb=round(out.stat().st_size / 1e6, 1))


def write_index(out_root: Path, results):
    by_day = {}
    for r in results:
        if r.get("day"):
            by_day.setdefault(r["day"], []).append(r)
    for day, rs in by_day.items():
        rs.sort(key=lambda r: r["start"])
        L = [f"# 실기 실행 영상 {day}", "", "시각순. 왼쪽 원본(헤드 카메라), SAM 실행은 오른쪽에 정책 입력 마스크. 위: 단계·정책 모드, 아래: 이벤트.", "",
             "| 시작 | 길이 | 모드 | 모델 | SAM | 잡기 | 정책 끝난 이유 | 영상 | 원본 로그 |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            end = (r.get("end") or "").replace("|", "/")
            L.append(f"| {r['start']} | {r['dur']:.0f} s | {r['live']} | {r['model']} | {'O' if r['sam'] else ''} | "
                     f"{r['n_grasp'] or ''} | {end[:60]} | [{Path(r['file']).name}]({Path(r['file']).name}) | `{r['run']}` |")
        (out_root / day / "INDEX.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path, help="실행 폴더들이 있는 폴더 (또는 실행 폴더)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only", default="", help="실행 폴더 이름에 이 글이 있는 것만")
    a = ap.parse_args()
    runs = []
    for r in a.roots:
        cand = [r] if (r / "images_idx.jsonl").exists() else sorted(p for p in r.iterdir() if (p / "images_idx.jsonl").exists())
        runs += [p for p in cand if a.only in p.name]
    print(f"실행 {len(runs)}개 → {a.out}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(convert, p, a.out, a.fps, a.scale, a.overwrite): p for p in runs}
        for f in futs:
            try:
                r = f.result()
            except Exception as e:
                r = dict(run=futs[f].name, error=f"{type(e).__name__}: {e}")
            results.append(r)
            print(json.dumps({k: r.get(k) for k in ("run", "file", "dur", "size_mb", "skip", "error")}, ensure_ascii=False), flush=True)
    write_index(a.out, results)
    (a.out / "convert_log.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
