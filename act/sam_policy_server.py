"""SAM 마스크 입력 ACT 정책 서버 (트랙 B, 2026-12-11). 학습 컨테이너 안에서 실행, 유닉스 소켓.

act_real/policy_server.py 와 같은 모델·전처리에, 앞단에 팀 인식 모듈 DeployMasker(YOLOE + 규칙 + SAM2)를 붙였다.
실기용 policy_server.py 는 건드리지 않는다.

docker exec -d act-train bash -lc 'PYTHONPATH=<ultralytics 설치 경로> python3 -W ignore \
    act/sam_policy_server.py \
    --ckpt runs/act_sam/train_c50_s130k/policy_last.ckpt \
    --socket runs/act_sam/sam_policy.sock > runs/act_sam/sam_policy_server.log 2>&1'

요청:
  ("meta",)                         → dict (policy_server 와 같음 + sam=True)
  ("reset",)                        → ("ok",)   에피소드 시작마다 (마스커 상태 초기화)
  ("mask", rgb, state19)            → ("ok", masked_rgb, info)              추론 없이 마스커만 한 프레임 진행
  ("infer", rgb, state9, state19)   → ("ok", chunk, dt, masked_rgb, info)   마스커 한 프레임 + 마스크 화면으로 추론
  ("close",)
- rgb: RGB uint8 (360, 640, 3) (시뮬 head 그대로). 마스커는 BGR 을 받으므로 서버에서 바꾼다.
- state19: observation.state 순서 (l팔7, l_gripper, r팔7, r_gripper, waist_y, waist_upper_pitch, waist_lower_pitch), rad, 그리퍼 1204 규약.
- 마스커는 모든 프레임에 순서대로 불러야 한다 (README 4절) → 추론하지 않는 스텝은 "mask" 로 보낸다.
"""
import argparse
import os
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
from policy_server import MEAN, STD, load  # noqa: E402

HANDOFF = Path("third_party/masker/perception_yoloe")
sys.path.insert(0, str(HANDOFF))
from deploy_mask import DeployConfig, DeployMasker  # noqa: E402


class StartBaseMasker(DeployMasker):
    """첫 베이스 즉시 인식 (2026-12-11): 에피소드 시작 자세를 바로 베이스로 보고 첫 프레임에서 캔을 고른다.
    원래 규칙은 팔이 시작 자세에서 출발하는 순간까지 기다려 첫 집기 마스크가 1–3 s 늦게 켜졌다 (README 7절).
    첫 프레임에서 집게·캔을 못 찾으면 start_tries 프레임 동안 매 프레임 다시 시도하고, 그 뒤엔 원래 규칙으로 돌아간다.
    두 번째 베이스부터는 원래 규칙 그대로."""

    start_tries = 30
    edge_px = 6           # 마스크 맨 아래 픽셀이 화면 아래 끝에서 이 안이면 제외 (그리퍼 손목·팔이 캔으로 잡힘, 2026-12-11 seed 8 t0 (508, 358))

    def _select(self, frame):
        """원본 DeployMasker._select 와 같고, 후보 캔에서 화면 아래 끝에 붙은 것을 뺀다 (인수인계 원본은 그대로)."""
        from deploy_mask import box_zone, choose_can, lowest_left_can, nearest_can
        import realtime_mask as rm
        self.sel_debug = None
        dets, _ = rm.detect(self.yoloe, frame, self.cfg.conf, agnostic=True)
        jw = rm.right_jaws(dets, frame.shape[1], self.cfg.jaw_frac)
        if len(jw) < 2:
            return None, 'right jaws not found'
        fin = np.any([d['mask'] for d in jw], 0)
        bz = box_zone(frame)
        H = frame.shape[0]
        cans, dropped = [], []
        for d in rm.pick_can(dets, fin, None, [], 'all', 'free'):
            if bz is not None and rm.inside(d['mask'], bz):
                continue
            ys = np.nonzero(d['mask'])[0]
            if ys.max() >= H - self.edge_px:  # 집게 겹침 조건은 넣지 않음: 두 집게 사이 목표 캔이 빠짐 (12-11 시험)
                dropped.append(rm.centroid(d['mask']).round().tolist()); continue
            cans.append(d)
        k = (lowest_left_can(cans, self.cfg.row_tol) if self.cfg.rule == 'lowest_left'
             else nearest_can(cans, self.cfg.home_point) if self.cfg.rule == 'home'
             else choose_can(cans, self.cfg.ref_point, self.cfg.front_k))
        self.sel_debug = dict(points=[[float(np.nonzero(d['mask'])[1][np.nonzero(d['mask'])[0] == np.nonzero(d['mask'])[0].max()].mean()),
                                       int(np.nonzero(d['mask'])[0].max())] for d in cans], chosen=k, row_tol=self.cfg.row_tol,
                              dropped=dropped)
        if k is None:
            return None, 'no free can'
        return (fin, cans[k]['mask']), (f'{len(cans)} cans (dropped {len(dropped)} at bottom edge), picked {cans[k]["cls"]} '
                                        f'at {rm.centroid(cans[k]["mask"]).round().tolist()}')

    def reset(self):
        super().reset()
        self.start_pending = True

    def step(self, frame, state):
        if self.start_pending and self.phase == 'wait_base':
            closed = float(state[self.cfg.grip_index]) < self.cfg.grip_closed
            if not closed and self.t < self.start_tries:
                t0 = time.perf_counter()
                sel, note = self._select(frame)
                info = dict(t=self.t, phase=self.phase, event=f'base (start): {note}', select=self.sel_debug)
                out = frame
                if sel is not None:
                    self.masks = tuple(self.sam.prompt(frame, list(sel), [0, 1], reset=True))
                    self.phase = 'tracking'; self.grasps += 1; self.start_pending = False
                    out = self.render(frame, self.masks)
                d = self._d(state); self.dmin = min(self.dmin, d)
                info.update(masked=out is not frame, ms=round((time.perf_counter() - t0) * 1000, 1), d=round(d, 3),
                            grip=round(float(state[self.cfg.grip_index]), 3))
                self.t += 1
                return out, info
            self.start_pending = False
        return super().step(frame, state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-at-start", action="store_true", help="첫 프레임을 바로 베이스로 보고 캔 선택 (StartBaseMasker)")
    ap.add_argument("--grip-closed", type=float, default=0.2, help="마스커 잡기 판정: r_gripper 가 이 값보다 작으면 닫힘 (원래 0.2, 2026-12-11 시뮬 kp10 은 0.23 에서 멈춰 0.27 사용)")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--act", type=Path, default=Path("/workspace/act"))
    a = ap.parse_args()
    model, stats, meta = load(a.ckpt, a.act)
    masker = (StartBaseMasker if a.base_at_start else DeployMasker)(DeployConfig(grip_closed=a.grip_closed))
    meta = dict(meta, sam=True, sam_handoff=str(HANDOFF.parent), base_at_start=a.base_at_start, grip_closed=a.grip_closed)
    print("loaded", meta, flush=True)

    def mask(rgb, s19):
        assert rgb.shape == (360, 640, 3) and rgb.dtype == np.uint8, rgb.shape
        out_bgr, info = masker.step(np.ascontiguousarray(rgb[..., ::-1]), np.asarray(s19, np.float64))
        return np.ascontiguousarray(out_bgr[..., ::-1]), info

    if os.path.exists(a.socket):
        os.remove(a.socket)
    with Listener(a.socket, family="AF_UNIX") as lis:
        os.chmod(a.socket, 0o666)
        print("listening", a.socket, flush=True)
        while True:
            conn = lis.accept(); print("client connected", flush=True)
            masker.reset()
            try:
                while True:
                    msg = conn.recv()
                    if msg[0] == "meta":
                        conn.send(meta)
                    elif msg[0] == "reset":
                        masker.reset(); conn.send(("ok",))
                    elif msg[0] == "mask":
                        m, info = mask(msg[1], msg[2])
                        conn.send(("ok", m, info))
                    elif msg[0] == "infer":
                        rgb, state, s19 = msg[1], msg[2], msg[3]
                        t0 = time.perf_counter()
                        m, info = mask(rgb, s19)
                        with torch.inference_mode():
                            img = torch.from_numpy(m).cuda().permute(2, 0, 1).float() / 255.
                            img = ((img - MEAN) / STD)[None, None]
                            q = (torch.from_numpy(np.asarray(state, np.float32)).cuda() - stats["qpos_mean"]) / stats["qpos_std"]
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                pred, _, _ = model(q[None], img, None)
                            act = pred[0].float() * stats["action_std"] + stats["action_mean"]
                        conn.send(("ok", act.cpu().numpy().astype(np.float32), time.perf_counter() - t0, m, info))
                    elif msg[0] == "close":
                        conn.close(); break
            except (EOFError, BrokenPipeError, ConnectionResetError):  # 시뮬을 강제로 꺼도 서버는 다음 연결을 기다린다
                print("client gone", flush=True)


if __name__ == "__main__":
    main()
