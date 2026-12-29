"""SAM 마스크 입력 (트랙 B, 12/11): 정책 meta 의 input 이 "sam_mask" 인 모델에 카메라 원본 대신 넣을 영상을 만든다.

마스커 = 팀 인식 모듈 `masker/perception_yoloe/deploy_mask.py` (DeployMasker,
YOLOE + SAM2 tiny, ultralytics 8.4.225). 이 파일은 그 모듈을 노드에 붙이는 얇은 층이다.

- 상태 19개는 학습 데이터 observation.state 와 같은 순서·단위로 /joint_states 에서 만든다
  (l 팔 7, l_gripper, r 팔 7, r_gripper, waist_y, waist_upper_pitch, waist_lower_pitch; 그리퍼는 Data Studio 처럼 0~1 로 자름).
- 마스커는 BGR 을 받고 BGR 을 돌려준다. 노드는 RGB 를 쓰므로 여기서 바꾼다.
- 카메라 프레임마다 순서대로 step() (같은 프레임을 두 번 넣지 않는다). reset() 은 실행 시작(새 상태 머신)마다.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from . import joint_map as jm

STATE19 = tuple(f"l_{j}" for j in jm.ARM) + ("l_gripper",) + tuple(f"r_{j}" for j in jm.ARM) + \
    ("r_gripper", "waist_y", "waist_upper_pitch", "waist_lower_pitch")
GRIP_CLIP = (0.0, 1.0)


def js_to_state19(names, positions):
    idx = {n: i for i, n in enumerate(names)}
    if any(n not in idx for n in STATE19):
        return None
    s = np.asarray([positions[idx[n]] for n in STATE19], np.float64)
    for g in ("l_gripper", "r_gripper"):
        k = STATE19.index(g)
        s[k] = min(max(s[k], GRIP_CLIP[0]), GRIP_CLIP[1])
    return s


def mode_cfg(fields, mode, cfg, where=""):
    """마스커 패키지의 DeployConfig 필드 → 모드에 맞는 설정. dent 는 찌그러짐 기능이 있는 패키지만."""
    if mode == "dent":
        if "dent_tint" not in fields:
            raise SystemExit(f"SAM dent 모드인데 {where} 마스커에 찌그러짐 기능 없음 (찌그러짐 판별 포함 마스커 필요)")
        return dict(dict(dent_tint="red"), **cfg)
    if mode != "normal":
        raise ValueError(mode)
    if "dent_tint" in fields:                     # dent 패키지를 정상 캔 모드로: README '이전 판과 같음'
        return dict(dict(dent_tint="", aside_x=0.0), **cfg)
    return dict(cfg)


def crop_tall(mask, max_h, keep_h):
    """12/11: 붙어 있는 캔 두 개(앞뒤)가 YOLOE 에서 한 검출로 나오면 마스크가 캔 하나보다 훨씬 높다
    (실기 r0_162139: 한 캔 57–61 px, 두 캔 80–83 px). 높이가 max_h 보다 크면 맨 아래 점에서 keep_h 만 남긴다 —
    규칙(lowest_left)이 고르는 것은 맨 앞(가장 아래) 캔이므로. 누운 캔은 높이가 낮아(~35–45 px) 해당 없음."""
    ys = np.nonzero(mask.any(1))[0]
    if not len(ys) or ys[-1] - ys[0] + 1 <= max_h:
        return mask, False
    m = mask.copy()
    m[:ys[-1] - keep_h + 1] = False
    return m, True


def install_can_filters(rm, left_x=0.0, max_h=0.0, keep_h=62, stats=None):
    """마스커 패키지는 고치지 않고 rm.pick_can 결과(후보 캔)만 고친다 (_select 가 rm.pick_can(..., 'free') 로 후보를 받음).
    - left_x: 화면 왼쪽(무게중심 x < left_x px) 검출은 뺀다 — 왼쪽 트레이 등 오검출 (12/11)
    - max_h: 너무 높은 검출(붙은 두 캔)은 아래 keep_h px 만 (crop_tall)"""
    orig = getattr(rm.pick_can, "_orig", rm.pick_can)
    stats = stats if stats is not None else {}

    def fix(d):
        if max_h:
            m, cut = crop_tall(d["mask"], max_h, keep_h)
            if cut:
                stats["n_crop"] = stats.get("n_crop", 0) + 1
                d = dict(d, mask=m)
        return d

    def keep(d):
        return not left_x or rm.centroid(d["mask"])[0] >= left_x

    def pick_can(dets, *args, **kw):
        out = orig(dets, *args, **kw)
        if isinstance(out, list):
            return [fix(d) for d in out if keep(d)]
        if out is not None:
            return fix(out) if keep(out) else None
        return out
    pick_can._orig = orig
    pick_can.left_x, pick_can.max_h, pick_can.keep_h = left_x, max_h, keep_h
    rm.pick_can = pick_can
    return stats


def install_left_cut(rm, left_x):
    return install_can_filters(rm, left_x=left_x)


class SamInput:
    def __init__(self, handoff_dir, masker=None, accel=True, mode="normal", left_x=0.0, max_h=75.0, keep_h=62,
                 grow=1.5, grow_dilate=15, **cfg):
        """mode: 'normal' = 정상 캔만 (찌그러짐 기능 끔), 'dent' = 찌그러진 캔이면 목표 캔을 빨갛게 + 오른쪽에 치운 캔(x≥570) 제외
        (찌그러짐 판별 포함 마스커 패키지 필요, 12/11). 모델과 맞아야 함: sam_v2 → normal, sam_merged/sam_dent → dent."""
        self.mode = mode
        self.fix_stats = {}                   # n_crop (붙은 두 캔 자름), n_grow_clip (추적 중 번짐 자름)
        self.grow, self.grow_dilate = grow, int(grow_dilate)
        self._g_area = self._g_prev = None
        """handoff_dir: perception_yoloe/ 와 yoloe_runs/ 가 있는 폴더. masker 를 주면 그것을 쓴다(테스트)."""
        self.dir = Path(handoff_dir)
        if masker is None:
            sys.path.insert(0, str(self.dir / "perception_yoloe"))
            from deploy_mask import DeployConfig, DeployMasker   # noqa: E402  (ultralytics 필요)
            import dataclasses
            cfg = mode_cfg({f.name for f in dataclasses.fields(DeployConfig)}, mode, cfg, self.dir)
            if accel:                    # jetson_build.sh build 로 만든 엔진이 있으면 TRT + CUDA Graph (bench: 추적 169→99 ms, IoU 0.999)
                enc, mem = self.dir / "trt/sam2t_enc_768_fp16.engine", self.dir / "trt/sam2t_memenc_768_b2_fp16.engine"
                if enc.exists() and mem.exists():
                    cfg = dict(dict(trt_encoder=str(enc), trt_memenc=str(mem), graph_decoder=True), **cfg)
            self.cfg = cfg
            masker = DeployMasker(DeployConfig(**cfg))
            if left_x or max_h:
                install_can_filters(sys.modules["deploy_mask"].rm, left_x, max_h, keep_h, self.fix_stats)
        self.m = masker
        self.cfg = getattr(self, "cfg", {})
        self.n_masked = 0
        self.last_base = None
        import threading
        self.lock = threading.Lock()          # 마스커 호출은 한 번에 하나 (스레드 step / 점검 probe)
        self.n = 0
        self.last = {}
        self.events = []          # (t, event) 노드가 출력·기록

    def warmup(self, hw=(360, 640), n_track=5):
        """첫 YOLOE 호출(~1.4 s)·SAM2 첫 호출이 실행 중에 걸리지 않게 시작 때 한 번 돌린다. 각 단계 ms 반환."""
        import realtime_mask as rm   # deploy_mask 가 sys.path 에 넣음
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 255, (*hw, 3), dtype=np.uint8)
        out = {}
        t = time.perf_counter(); rm.detect(self.m.yoloe, frame, self.m.cfg.conf, agnostic=True)
        out["yoloe_first_ms"] = round((time.perf_counter() - t) * 1e3, 1)
        t = time.perf_counter(); rm.detect(self.m.yoloe, frame, self.m.cfg.conf, agnostic=True)
        out["yoloe_ms"] = round((time.perf_counter() - t) * 1e3, 1)
        m1 = np.zeros(hw, bool); m1[150:200, 400:450] = True
        m2 = np.zeros(hw, bool); m2[220:280, 300:340] = True
        t = time.perf_counter(); self.m.sam.prompt(frame, [m1, m2], [0, 1], reset=True)
        out["sam_prompt_ms"] = round((time.perf_counter() - t) * 1e3, 1)
        ts = []
        for _ in range(n_track):
            t = time.perf_counter(); self.m.sam.track(frame); ts.append((time.perf_counter() - t) * 1e3)
        out["sam_track_ms"] = round(float(np.median(ts)), 1)
        f = getattr(self.m, "dent_f", None)
        if f is not None:                          # 찌그러짐 분류기 첫 호출(CUDA)도 미리
            t = time.perf_counter(); f(frame, m2); f(frame, m2)
            out["dent_cls_ms"] = round((time.perf_counter() - t) * 1e3 / 2, 1)
        self.reset()                 # 마스커 상태·SAM2 메모리는 베이스 감지 때 reset=True 로 다시 시작
        return out

    def reset(self, force_base: bool = False):
        """force_base: 다음 첫 프레임을 베이스로 보고 바로 YOLOE·SAM2 시작 (12/11: ②·③ 시작하자마자 마스크).
        로봇은 이미 베이스 자세(①)라 학습 데이터처럼 출발 전부터 마스크 화면. 마스커 자체 조건(dmin<base_arm, d>dmin+delta)을
        dmin 을 아주 작게 둬서 첫 프레임에 만족시킨다 (그리퍼 열림일 때)."""
        self.m.reset()
        if force_base and hasattr(self.m, "dmin"):
            self.m.dmin = -1.0
        self.last = {}
        self.t0 = None
        self.n_masked = 0
        self.last_base = None
        self._g_area = self._g_prev = None

    # 마스커 내부 프레임 수(self.m.t)를 시각 기준 30 fps 프레임 번호로 맞춘다 (12/11). 비동기로 ~10 Hz 만 넣으면
    # min_hold(90프레임 = 3 s) 가 9 s 가 되어 놓기를 '잡기 실패'로 오인 → 다음 캔으로 못 넘어감 (sam_stride_check stride 3 에서 확인).
    time_based = True
    fps = 30.0

    def step(self, rgb, state19, t):
        """rgb uint8 (H,W,3) → (정책에 넣을 rgb, info)."""
        s = time.perf_counter()
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        if self.time_based and t is not None and hasattr(self.m, "t"):
            if getattr(self, "t0", None) is None:
                self.t0 = float(t) - self.m.t / self.fps
            self.m.t = max(self.m.t, int(round((float(t) - self.t0) * self.fps)))
        with self.lock:
            out, info = self.m.step(bgr, state19)
            if out is not bgr:
                out = self._grow_guard(out, info)
        out = rgb if out is bgr else np.ascontiguousarray(out[..., ::-1])
        info = dict(info)
        info["wall_ms"] = round((time.perf_counter() - s) * 1e3, 1)
        self.n_masked = getattr(self, "n_masked", 0) + int(bool(info.get("masked")))
        if str(info.get("event") or "").startswith("base"):
            self.last_base = info["event"]
        self.n += 1
        self.last = info
        if info.get("event"):
            self.events.append((t, info["event"]))
        return out, info

    def _grow_guard(self, out, info):
        """12/11 (2): 추적 중 목표 캔 마스크가 시작 때 면적의 grow 배를 넘으면(옆 캔으로 번짐) 직전 마스크를
        grow_dilate px 넓힌 범위 밖은 검정으로. 정책 입력 영상만 고친다 (SAM 내부 추적은 그대로)."""
        masks = getattr(self.m, "masks", None)
        if not self.grow or not masks or len(masks) < 2 or masks[1] is None:
            return out
        can = np.asarray(masks[1], bool)
        if str(info.get("event") or "").startswith("base") or self._g_area is None:
            self._g_area, self._g_prev = max(int(can.sum()), 1), can
            return out
        if can.sum() <= self.grow * self._g_area:
            self._g_prev = can
            return out
        import cv2
        k = 2 * self.grow_dilate + 1
        allow = cv2.dilate(self._g_prev.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        clip = can & allow
        jaw = np.asarray(masks[0], bool) if masks[0] is not None else np.zeros_like(can)
        out = out.copy()
        out[can & ~clip & ~jaw] = 0
        self._g_prev = clip
        self.fix_stats["n_grow_clip"] = self.fix_stats.get("n_grow_clip", 0) + 1
        info["grow_clip"] = round(float(can.sum()) / self._g_area, 2)
        return out

    def probe(self, rgb):
        """점검(②)용: 지금 영상에서 YOLOE 로 오른쪽 집게·후보 캔·규칙으로 고른 캔을 찾아본다. 추적 상태는 건드리지 않음.
        → dict(ok, note, n_cans, chosen_xy, ms)"""
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        s = time.perf_counter()
        with self.lock:
            sel, note = self.m._select(bgr)
            dbg = getattr(self.m, "sel_debug", None) or {}
        pts, k = dbg.get("points") or [], dbg.get("chosen")
        img = rgb
        if sel is not None:                      # 정책이 실행 때 받을 것과 같은 모양: 검정 + 집게 + 고른 캔
            img = np.ascontiguousarray(self.m.render(bgr, sel)[..., ::-1])
        return dict(ok=sel is not None, note=note, n_cans=len(pts),
                    chosen_xy=(pts[k] if (k is not None and k < len(pts)) else None),
                    ms=round((time.perf_counter() - s) * 1e3, 1), image=img, points=pts, chosen=k)

    def pop_events(self):
        e, self.events = self.events, []
        return e


class SamWorker:
    """마스커를 별도 스레드에서 돌린다 (12/11 비동기). 제어 루프(30 Hz)는 기다리지 않는다.

    submit(): 새 카메라 프레임(JPEG bytes)과 그 순간의 관절을 맡긴다. 아직 처리 못 한 프레임이 있으면 버리고 최신 것만 남긴다.
    take():   새로 끝난 결과가 있으면 (정책 rgb, 촬영 시각, 그 순간 q9, info, 원본 rgb) 한 번 돌려준다.
    request_reset(): 다음 처리 전에 마스커 reset, 그 전에 맡긴 프레임·결과는 버림.
    마스커(GPU, SAM2 메모리)는 이 스레드만 만진다. sync=True 면 스레드 없이 submit 안에서 바로 처리(테스트용)."""

    def __init__(self, sam: SamInput, decode, sync: bool = False, on_result=None):
        """on_result(rgb, cap_t, info): 마스크가 나올 때마다 이 스레드에서 부름 (화면용 토픽 발행 등). 예외는 무시."""
        import threading
        self.sam, self.decode, self.sync, self.on_result = sam, decode, sync, on_result
        self.n_pub_err = 0
        self.cv = threading.Condition()
        self.pending = None
        self.result = None
        self.gen = 0
        self.reset_req = False
        self.stopped = False
        self.n_in = self.n_done = self.n_drop = self.n_bad = 0
        self.busy_ms = []
        if not sync:
            self.th = threading.Thread(target=self._run, name="sam_worker", daemon=True)
            self.th.start()

    def submit(self, data, cap_t, state19, q9):
        with self.cv:
            if self.pending is not None:
                self.n_drop += 1
            self.pending = (self.gen, bytes(data), float(cap_t), np.array(state19, float), np.array(q9, float))
            self.n_in += 1
            self.cv.notify()
        if self.sync:
            self._once()

    def request_reset(self, force_base: bool = False):
        with self.cv:
            self.gen += 1
            self.reset_req = True
            self.force_base = force_base
            self.pending = None
            self.result = None
            self.cv.notify()
        if self.sync:
            self._once()

    def take(self):
        with self.cv:
            r, self.result = self.result, None
        return r

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()

    def _grab(self, wait):
        with self.cv:
            while wait and not self.stopped and not self.reset_req and self.pending is None:
                self.cv.wait()
            if self.stopped:
                return None, None, None
            rst, self.reset_req = self.reset_req, False
            job, self.pending = self.pending, None
            return rst, job, self.gen

    def _once(self, wait=False):
        rst, job, gen = self._grab(wait)
        if rst is None and job is None and gen is None:
            return False
        if rst:
            self.sam.reset(force_base=getattr(self, "force_base", False))
        if job is None or job[0] != gen:
            return True
        _, data, cap_t, s19, q9 = job
        rgb = self.decode(data)
        if rgb is None:
            self.n_bad += 1
            return True
        s = time.perf_counter()
        out, info = self.sam.step(rgb, s19, cap_t)
        self.busy_ms.append((time.perf_counter() - s) * 1e3)
        with self.cv:
            fresh = job[0] == self.gen
            if fresh:
                self.result = (out, cap_t, q9, info, rgb)
                self.n_done += 1
        if fresh and self.on_result is not None:
            try:
                self.on_result(out, cap_t, info)
            except Exception:
                self.n_pub_err += 1
        return True

    def _run(self):
        while self._once(wait=True):
            pass
