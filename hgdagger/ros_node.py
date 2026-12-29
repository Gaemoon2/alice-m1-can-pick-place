"""HG-DAgger 실기 노드 (Orin, rclpy humble). 핵심 로직은 `ros_adapter.AdapterCore`.

기본은 dry-run: 추론·상태 전환·사이드 로그만 하고 **명령을 발행하지 않는다**. 발행은 `--live` 를 줄 때만.

실행 (Orin, alice):
    source /opt/ros/humble/setup.bash; source ~/crashlab_msgs_ws/install/setup.bash  (12/11: 없으면 ~/bt_msgs_ws/install/setup.bash)
    export ROS_DOMAIN_ID=51 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    cd ~/hgdagger && ~/hgdagger/venv/bin/python -m hgdagger.ros_node \
        --engine ckpt/r0_c50_s50k_fp32.engine --meta ckpt/r0_c50_s50k.meta.json --round 0 --out logs/

조작: 키 하나(Enter 불필요) 또는 토픽 `/crashlab/hgdagger/cmd` (std_msgs/String "start" | "resume" | "stop").
12/11 기본(실행 전 단계, `prestart.py`): s ① 베이스 자세로 이동 → s ② 정책 점검(발행 없음) → s ③ 새로 켠 것처럼 시작.
  r = (한 번 실행한 뒤) 이동·점검 없이 그 자리에서 바로 새 시작, x = 정지, q = 즉시 정지+종료.
  `--no-prestart` 면 예전처럼 s 가 바로 시작.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "hgdagger"

from .arbiter import ArbiterConfig, Mode  # noqa: E402
from .joint_map import POLICY_JOINTS  # noqa: E402
from .ros_adapter import CMD_TOPIC, SAFETY_LIMITS, AdapterCore, EventAlerts, PolicyMeta  # noqa: E402
from .prestart import BASE_POSE, BasePose, PrestartConfig  # noqa: E402
from .side_log import SideLog  # noqa: E402

CTRL_TOPIC = "/crashlab/hgdagger/cmd"
VIEW_TOPIC = "/crashlab/hgdagger/policy_image"   # 정책 입력(마스크) 영상, 화면용 (orin/sam_viewer.py)


class Tee:
    """stdout 을 화면과 파일에 같이."""

    def __init__(self, *fs):
        self.fs = fs

    def write(self, x):
        for i, f in enumerate(self.fs):
            f.write(x if i == 0 else _ANSI.sub("", x))       # 파일(console.log)에는 색 코드 없이

    def flush(self):
        for f in self.fs:
            f.flush()

    def isatty(self):
        return self.fs[0].isatty()


import re as _re
_ANSI = _re.compile(r"\x1b\[[0-9;]*m")
_BLUE, _RED, _RESET = "\033[1;94m", "\033[1;91m", "\033[0m"
# 12/11: 핵심 진행사항(단계 전환·자동 진행·정책 시작/정지·SAM 캔 이벤트·모션)은 파란색, 실패·경고(!!)는 빨간색
_KEY = _re.compile(r"^\[[A-Z]+->[A-Z]+\]|^\[\d\d:\d\d:[\d.]+\] \w+->\w+|^자동|^\[SAM\] (base|grasp|released|re-opened)"
                   r"|^   모션 \d+ 재생|^   SAM 첫 마스크|^s: 정책 정지|^ready \(")


def color_line(line: str, tty: bool = True) -> str:
    if not tty:
        return line
    if line.lstrip().startswith("!!") or "!! " in line[:40] or any(w in line for w in ("중단", "실패", "거부", "끊김")):
        return _RED + line + _RESET
    if _KEY.search(line):
        return _BLUE + line + _RESET
    return line


def fmt_j(j, v):
    import math
    return f"{v:.3f}" if j == "r_gripper" else f"{math.degrees(v):.1f}"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="TensorRT 엔진 (fp32)")
    ap.add_argument("--meta", required=True, help="export_ckpt.py 가 만든 .meta.json")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out", default="logs", help="사이드 로그 폴더")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--live", action="store_true", help="실제로 Command 발행 (없으면 dry-run)")
    ap.add_argument("--allow-grip-mismatch", action="store_true", help="1204 가 아닌 그리퍼 단위 모델로 --live 허용")
    ap.add_argument("--no-recording-check", action="store_true", help="시작 점검에서 Data Studio 녹화 확인 생략 (dry-run 전용)")
    ap.add_argument("--ds-url", default="http://127.0.0.1:8000/api/collection/status")
    ap.add_argument("--no-ds-stream", action="store_true",
                    help="시작 때 영상이 없으면 Data Studio 카메라 기록기(스트리밍)를 켜는 기능 끔 (다른 프로그램 카메라는 절대 안 뺏음)")
    ap.add_argument("--hold-fill", action="store_true", help="Command(11) 정책 밖 관절을 NaN 대신 고정값으로")
    ap.add_argument("--infer-only", action="store_true",
                    help="모니터 전용: 텔레옵·상태 머신 없이 영상+관절로 추론만 하고 값·안전 범위를 1초마다 표시 (발행기 없음)")
    ap.add_argument("--no-teleop", action="store_true",
                    help="텔레옵 없이 시험: status·녹화 확인 생략, 사람 넘겨받기 없음 (정지 = x/Ctrl-C/비상정지). "
                         "관절 한계 자르기·속도 제한·30° 튐 STOP·영상/관절 끊김 STOP 은 그대로")
    ap.add_argument("--no-save-images", action="store_true", help="수신 영상(JPEG) 저장 안 함")
    ap.add_argument("--no-prestart", action="store_true", help="예전 방식: s 가 바로 AUTO (이동·점검 단계 없음)")
    ap.add_argument("--base-pose", default=None, help="베이스 자세 json (기본 base_pose_1211.json)")
    ap.add_argument("--home-arm-only", action="store_true", help="베이스 자세 이동 때 머리·허리 pitch 는 건드리지 않음(NaN)")
    ap.add_argument("--home-speed", type=float, default=10.0, help="베이스 자세 이동 속도 상한 deg/s (최소 3 s)")
    ap.add_argument("--check-max-dev", type=float, default=10.0, help="점검: |a0−q| 팔·허리 한도 deg")
    ap.add_argument("--auto-start", action="store_true",
                    help="노드 켜면 s 없이 ① 베이스 자세 → ② 점검 → ③ 실행. 어느 단계든 실패하면 그 단계에서 멈춤(이후 s 로). 취소: x")
    ap.add_argument("--auto-start-delay", type=float, default=1.5, help="관절·영상 들어온 뒤 ① 시작까지 (s)")
    ap.add_argument("--auto-push", type=int, default=0, choices=(0, 1, 2, 3, 4),
                    help="SAM 모델 실행 중 캔을 다 넣고 베이스에서 --auto-push-idle 초 멈추면(마스크 안 켜짐) 자동으로 "
                         "정책 정지 → 베이스 자세 → 이 번호 모션 재생 (0 = 끔)")
    ap.add_argument("--auto-push-idle", type=float, default=2.0)
    ap.add_argument("--push-motions", default=str(Path(__file__).with_name("motions") / "push_ssamm_waist_v21.npz"),
                    help="상자 밀기 모션 npz. 베이스 자세(HOMED)에서 숫자 키 1~4 = ep0~ep3 재생")
    ap.add_argument("--sam-mode", choices=["auto", "normal", "dent"], default="auto",
                    help="SAM 마스커: normal = 정상 캔만(~/hgdagger/sam_deploy), dent = 정상+찌그러진 캔(빨강, 치운 캔 제외, "
                         "~/hgdagger/sam_deploy_dent). auto = 모델 체크포인트 경로에 sam_dent 가 있으면 dent")
    ap.add_argument("--sam-left-x", type=float, default=250.0,
                    help="SAM: 무게중심 x 가 이 값(px, 640 폭)보다 왼쪽인 캔 검출은 무시 (왼쪽 트레이 오검출 방지, 12/11; 0 = 끔)")
    ap.add_argument("--sam-max-h", type=float, default=75.0,
                    help="SAM: 고른 캔 검출 높이가 이 값(px)보다 크면 붙은 두 캔으로 보고 아래 --sam-keep-h 만 (0 = 끔)")
    ap.add_argument("--sam-keep-h", type=int, default=62)
    ap.add_argument("--sam-grow", type=float, default=1.5,
                    help="SAM: 추적 중 목표 캔 마스크가 시작 면적의 이 배를 넘으면 번진 부분을 검정으로 (0 = 끔)")
    ap.add_argument("--sam-ens-reset", choices=("off", "base", "all"), default="off",
                    help="SAM: 실행 중 화면이 바뀔 때 앙상블(예전 chunk) 비우기. base = 마스크 켜질 때(다음 캔), all = + 잡을 때(마스크 꺼짐)")
    ap.add_argument("--sam-mode-force", action="store_true", help="모델과 맞지 않는 SAM 모드로도 --live 허용")
    ap.add_argument("--sam-dir", default=None,
                    help="마스커 폴더 직접 지정 (기본: 모드에 따라 ~/hgdagger/sam_deploy 또는 sam_deploy_dent)")
    ap.add_argument("--sam-no-accel", action="store_true", help="SAM2 TRT 엔진·CUDA Graph 쓰지 않음 (PyTorch)")
    ap.add_argument("--no-view-topic", action="store_true", help="화면용 마스크 영상 토픽 발행 안 함")
    ap.add_argument("--sam-sync", action="store_true", help="SAM 마스커를 제어 주기 안에서 동기로 (기본은 별도 스레드 + 지연 보정)")
    ap.add_argument("--torque-limit", type=float, default=20.0,
                    help="AUTO·베이스 자세 이동 중 |팔꿈치(r_el_p) effort| 가 이 값을 넘으면(--torque-ticks 연속) 현재 자세 유지 명령 후 STOP. 0 = 끔")
    ap.add_argument("--torque-ticks", type=int, default=3)
    ap.add_argument("--entry-grace", type=float, default=0.0,
                    help="AUTO 진입 후 이 시간(s) 동안 30° 튐 STOP 대신 변화량 제한(첫 0.5 s 2°/주기)만 적용. "
                         "기본 0 = 끔. 재개 직후 튐 STOP 이 잦을 때만 0.5 (그동안 관절마다 최대 약 30° 움직일 수 있음)")
    a = ap.parse_args(argv)
    if not 0.0 <= a.entry_grace <= 1.0:
        ap.error("--entry-grace 는 0–1 s")
    if a.live and a.infer_only:
        ap.error("--infer-only 는 --live 와 같이 쓸 수 없다")
    if not 1.0 <= a.home_speed <= 30.0:
        ap.error("--home-speed 는 1–30 deg/s")
    if a.no_teleop:
        a.no_recording_check = True
    elif a.live and a.no_recording_check:
        ap.error("--live 에서는 녹화 확인을 끌 수 없다 (텔레옵 없는 시험은 --no-teleop)")
    return a


def make_cfg(a, sam: bool = False) -> ArbiterConfig:
    kw = dict(img_stale=0.9) if sam else {}          # SAM 비동기: 마스크 영상이 추적 ~0.15 s, 베이스(YOLOE+SAM 시작+dent 분류) 0.5–0.65 s 늦게 옴
                                                     # (12/11 dent 실행: 첫 마스크 0.52 s → 0.5 기준에 걸려 시작 거부. 늦은 만큼 chunk 앞부분은 버림. 1 s 끊김 STOP 은 그대로)
    return ArbiterConfig(require_human_off_signal=False, control_hz=a.hz, require_teleop=not a.no_teleop,
                         entry_grace=a.entry_grace, **kw)


def check_live_allowed(meta: PolicyMeta, a, sam_loaded: bool = False) -> None:
    if a.live and meta.grip_name != "1204" and not a.allow_grip_mismatch:
        raise SystemExit(f"모델 그리퍼 단위 {meta.grip_name} ≠ 현재 로봇(1204, 0=잡음 0.7=벌림). --live 거부")
    if meta.image_input == "sam_mask" and sam_loaded:
        return                       # 12/11: 마스커(sam_input.SamInput)가 노드에 붙음
    if a.live and meta.image_input != "rgb":
        # 12/11: SAM 계열은 마스킹 영상으로 학습. 이 노드는 카메라 원본을 그대로 넣으므로 분포 밖 → 발행 금지.
        # 마스킹 모듈(YOLOE+SAM2)을 노드에 연결할 때 이 검사를 함께 고친다. dry-run·추론 모니터는 허용.
        raise SystemExit(f"모델 입력 '{meta.image_input}' — 이 노드는 원본 RGB만 넣는다(마스킹 모듈 미연결). --live 거부")


def main(argv=None):
    a = parse_args(argv)
    meta = PolicyMeta.load(a.meta)
    check_live_allowed(meta, a, sam_loaded=meta.image_input == "sam_mask")   # 그리퍼 단위만 먼저; 입력은 마스커 로드 뒤 다시

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import Bool, Int32, String
    from aeirobot_msgs.msg import Command

    from .trt_policy import TRTPolicy

    sam = None
    if meta.image_input == "sam_mask" and not a.infer_only:
        if a.no_prestart:
            raise SystemExit("SAM 마스크 모델은 실행 전 단계(s 세 번)가 필요하다 (--no-prestart 와 같이 못 씀)")
        from .sam_input import SamInput
        src = json.loads(Path(a.meta).read_text()).get("source_ckpt", "")
        model_mode = "dent" if "sam_dent" in src else "normal"
        sam_mode = model_mode if a.sam_mode == "auto" else a.sam_mode
        if sam_mode != model_mode:
            msg = f"SAM 모드 {sam_mode} 가 모델({Path(src).parent.name or a.meta}, {model_mode} 데이터로 학습)과 다름"
            if a.live and not a.sam_mode_force:
                raise SystemExit(msg + " → --live 거부 (--sam-mode-force 로만)")
            print("!! " + msg, flush=True)
        a.sam_dir = a.sam_dir or str(Path.home() / "hgdagger" / ("sam_deploy_dent" if sam_mode == "dent" else "sam_deploy"))
        print(f"SAM 모드: {sam_mode}" + (" (찌그러진 캔이면 빨강, 오른쪽 x≥570 치운 캔 제외)" if sam_mode == "dent" else " (정상 캔만)")
              + f" | 마스커 {a.sam_dir}", flush=True)
        sam = SamInput(a.sam_dir, accel=not a.sam_no_accel, mode=sam_mode, left_x=a.sam_left_x,
                       max_h=a.sam_max_h, keep_h=a.sam_keep_h, grow=a.sam_grow)
        print(f"SAM 캔 보정: 왼쪽 무시 x<{a.sam_left_x:.0f}px" if a.sam_left_x else "SAM 캔 보정: 왼쪽 무시 끔",
              f"| 붙은 두 캔 자름 h>{a.sam_max_h:.0f}→{a.sam_keep_h}px" if a.sam_max_h else "| 두 캔 자름 끔",
              f"| 추적 번짐 >{a.sam_grow:.1f}배 자름" if a.sam_grow else "| 번짐 자름 끔", flush=True)
        print(f"SAM 가속: {sam.cfg or 'PyTorch 그대로'}", flush=True)
        print(f"SAM 워밍업 {sam.warmup(tuple(meta.image_hw))}", flush=True)
    elif meta.image_input not in ("rgb", "sam_mask"):
        raise SystemExit(f"모르는 모델 입력 {meta.image_input}")
    check_live_allowed(meta, a, sam_loaded=sam is not None)
    policy = TRTPolicy(a.engine)
    assert policy.image_hw == meta.image_hw and policy.chunk == meta.chunk, (policy.image_hw, policy.chunk, meta)
    policy(np.zeros((*meta.image_hw, 3), np.uint8), np.zeros(9, np.float32))      # 첫 호출 준비

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if a.infer_only:
        log = SideLog(out / f"r{a.round}_{stamp}_monitor.jsonl", t=time.time(), round=a.round, engine=a.engine, meta=a.meta,
                      ckpt_step=meta.step, grip=meta.grip_name, clock="orin", dry_run=True, infer_only=True, hz=a.hz)
        return run_infer_only(a, meta, policy, log)
    # 실행 폴더 하나에 전부: side.jsonl(명령·상태·chunk·관절 전체), images.bin + images_idx.jsonl(수신 JPEG), console.log
    kind = ("live" if a.live else "dry") + ("_noteleop" if a.no_teleop else "")
    run_dir = out / f"r{a.round}_{stamp}_{kind}"; run_dir.mkdir(parents=True)
    sys.stdout = Tee(sys.stdout, open(run_dir / "console.log", "w"))
    color_tty = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    log = SideLog(run_dir / "side.jsonl", t=time.time(), round=a.round, engine=a.engine, meta=a.meta, ckpt_step=meta.step,
                  grip=meta.grip_name, clock="orin", dry_run=not a.live, no_teleop=a.no_teleop, hz=a.hz,
                  nan_others=not a.hold_fill, entry_grace=a.entry_grace, argv=sys.argv, limits=str(SAFETY_LIMITS),
                  prestart=not a.no_prestart, base_pose=a.base_pose or str(BASE_POSE), home_torso=not a.home_arm_only,
                  home_speed=a.home_speed, torque_limit=a.torque_limit, torque_ticks=a.torque_ticks,
                  image_input=meta.image_input, sam_dir=a.sam_dir if sam is not None else None,
                  sam_mode=sam.mode if sam is not None else None,
                  sam_async=sam is not None and not a.sam_sync, sam_cfg=sam.cfg if sam is not None else None)


    rclpy.init()
    node = Node("crashlab_hgdagger")
    pub = node.create_publisher(Command, CMD_TOPIC, 10) if a.live else None

    def publish(m):
        msg = Command(); msg.command = m.command; msg.style = m.style; msg.value = [float(x) for x in m.value]
        pub.publish(msg)

    cfg = make_cfg(a, sam=sam is not None)
    if a.entry_grace > 0:
        print(f"!! entry_grace {a.entry_grace:.2f} s 켜짐: AUTO 진입 직후 튐은 STOP 대신 변화량 제한", flush=True)
    now = time.time

    def logged_policy(rgb, q):           # 추론마다 chunk 전체를 남긴다
        c = policy(rgb, q)
        log.write(now(), "chunk", q=q, c=c)
        return c
    view_pub = None
    if sam is not None and not a.sam_sync and not a.no_view_topic:
        # 화면용: 마스커 스레드가 마스크마다 JPEG 로 발행 (제어 루프와 무관). header.stamp = 원본 촬영 시각, frame_id = 상태 JSON
        import cv2
        view_pub = node.create_publisher(CompressedImage, VIEW_TOPIC, 2)

        def publish_view(rgb, cap_t, info):
            ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return
            m = CompressedImage(); m.format = "jpeg"
            m.header.stamp.sec = int(cap_t); m.header.stamp.nanosec = int((cap_t % 1) * 1e9)
            sel = info.get("select") or {}
            pts, k = sel.get("points") or [], sel.get("chosen")
            m.header.frame_id = json.dumps(dict(phase=info.get("phase"), masked=bool(info.get("masked")), ms=info.get("ms"),
                                                event=info.get("event"), probe=bool(info.get("probe")),
                                                dent=bool(info.get("dent")),
                                                sel=pts[k] if (k is not None and k < len(pts)) else None,
                                                pts=[[round(float(x), 1), int(y)] for x, y in pts][:20]), ensure_ascii=False)
            from array import array
            m.data = array("B", buf.tobytes())
            view_pub.publish(m)
    pre = None if a.no_prestart else PrestartConfig(speed_deg_s=a.home_speed, home_torso=not a.home_arm_only,
                                                     check_max_dev_deg=a.check_max_dev, hz=a.hz,
                                                     auto_push=a.auto_push, auto_push_idle_s=a.auto_push_idle,
                                                     auto_start=a.auto_start, auto_start_delay_s=a.auto_start_delay)
    core = AdapterCore(logged_policy, meta, log, live=a.live, publish=publish if a.live else None, cfg=cfg,
                       nan_others=not a.hold_fill, prestart=pre, torque_limit=a.torque_limit, torque_ticks=a.torque_ticks,
                       base=None if pre is None else BasePose.load(a.base_pose or BASE_POSE), sam=sam,
                       sam_async=sam is not None and not a.sam_sync,
                       sam_on_result=publish_view if view_pub is not None else None, sam_ens_reset=a.sam_ens_reset)
    if sam is not None:
        print(f"SAM 앙상블 비우기: {dict(off='끔 (③ 시작 때만)', base='마스크 켜질 때(다음 캔 고름)', all='마스크 켜질 때 + 잡을 때')[a.sam_ens_reset]}", flush=True)
    if a.auto_start:
        if pre is None:
            print("!! --auto-start 는 --no-prestart 와 같이 못 씀 → 무시", flush=True)
        else:
            print(f"자동 시작: 관절·영상 들어오면 {a.auto_start_delay:.1f} s 뒤 ① 베이스 자세 → ② 점검 → ③ 실행 "
                  "(실패하면 그 단계에서 멈춤 → s 로 이어서 / 취소: x)", flush=True)
    if a.auto_push:
        if sam is None:
            print("!! --auto-push 는 SAM 모델에서만 (마스커로 '캔 다 넣음'을 판단) → 무시", flush=True)
        else:
            print(f"자동 상자 밀기: 캔 다 넣고 베이스에서 {a.auto_push_idle:.1f} s 정지 → 정책 정지 → 베이스 자세 → 모션 {a.auto_push}"
                  " (취소: x / s)", flush=True)
    if view_pub is not None:
        core.view_cb = publish_view                      # ② 점검 검출 결과도 화면으로
    if core.seq is not None and Path(a.push_motions).exists():      # 상자 밀기 모션 (숫자 키 1~4)
        from .sam_input import STATE19
        z = np.load(a.push_motions)
        assert tuple(str(n) for n in z["names"]) == STATE19, z["names"]
        eps = sorted((k for k in z.files if k.startswith("ep")), key=lambda k: int(k[2:]))
        core.seq.motions = {i + 1: dict(name=k, traj=z[k], fps=float(z["fps"])) for i, k in enumerate(eps)}
        print("상자 밀기 모션: " + ", ".join(f"{i}={m['name']}({len(m['traj']) / m['fps']:.1f}s)"
                                          for i, m in core.seq.motions.items()), flush=True)
    pin_bin = pin_idx = None
    if sam is not None:                                  # 정책에 들어간 영상(마스크/원본)을 JPEG 로 저장
        import cv2
        pin_bin = open(run_dir / "policy_images.bin", "wb"); pin_idx = open(run_dir / "policy_images_idx.jsonl", "w")

        def save_policy_image(rgb, t, info, raw):
            ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                off = pin_bin.tell(); pin_bin.write(buf.tobytes())
                pin_idx.write(json.dumps(dict(t=round(t, 6), off=off, n=len(buf), phase=info.get("phase"),
                                              masked=info.get("masked"), ms=info.get("ms"))) + "\n")
        core.on_policy_image = save_policy_image
    img_bin = None if a.no_save_images else open(run_dir / "images.bin", "wb")
    img_idx = None if a.no_save_images else open(run_dir / "images_idx.jsonl", "w")
    last_js = [None]

    def on_image(m):
        t = now()
        core.on_image(m.data, t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        if img_bin is not None:
            b = bytes(m.data); off = img_bin.tell(); img_bin.write(b)
            img_idx.write(json.dumps(dict(t=round(t, 6), off=off, n=len(b),
                                          stamp=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)) + "\n")

    def on_js(m):
        t = now()
        core.on_joint_state(m.name, m.position, t, m.effort)
        last_js[0] = (t, list(m.name), list(m.position), list(m.velocity), list(m.effort))
    if a.no_recording_check:
        core.recording_ok = lambda now: True
        core.loop.arb.recording_ok = lambda: True
    lock = threading.Lock()

    be = qos_profile_sensor_data
    rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)

    def cb(f):
        def w(*x):
            with lock:
                f(*x)
        return w

    for q in (rel, be):   # onoff 발행자는 RELIABLE·volatile. 둘 다 받아도 Arbiter 가 같은 값은 무시
        node.create_subscription(Bool, "/aeirobot/teleop/onoff", cb(lambda m: core.on_onoff(m.data, now())), q)
    node.create_subscription(Int32, "/aeirobot/teleop/status", cb(lambda m: core.on_status(m.data, now())), be)
    node.create_subscription(CompressedImage, "/aeirobot/alice/vr/left_image", cb(on_image), be)
    node.create_subscription(JointState, "/joint_states", cb(on_js), be)
    node.create_subscription(Command, CMD_TOPIC, cb(lambda m: core.on_command_seen(m.command, m.value, now())), be)
    for t in ("/record", "/aeirobot/alice/vr/recording"):
        node.create_subscription(Bool, t, cb(lambda m, t=t: core.on_record(t, m.data, now())), be)

    def ctrl(s):
        s = s.strip().lower()
        with lock:
            if s == "start":
                core.request_start(now())
            elif s == "resume":
                core.request_resume(now())
            elif s.startswith("push") and s[4:].strip().isdigit():
                core.request_push(int(s[4:].strip()), now())
            elif s == "stop":
                core.request_stop(now(), "manual")
        print(f"[cmd] {s}", flush=True)
    node.create_subscription(String, CTRL_TOPIC, lambda m: ctrl(m.data), rel)

    stop_all = threading.Event()

    def poll_ds():           # Data Studio 녹화 상태 1 Hz
        while not stop_all.is_set():
            try:
                with urllib.request.urlopen(a.ds_url, timeout=0.8) as r:
                    d = json.loads(r.read())
                with lock:
                    core.on_recording_status(d, now())
            except Exception:
                pass
            stop_all.wait(1.0)

    def quit_now(reason):
        with lock:                      # 다음 주기부터 발행 없음 (q 를 누른 그 순간 STOP)
            core.request_stop(now(), reason)
        print(f"[{reason}] 발행 중단, 종료", flush=True)
        stop_all.set()

    tty_state = [None]

    def keys():
        """키 하나로 바로 동작 (Enter 불필요): s 시작, x 정지, q 즉시 정지+종료."""
        fd = sys.stdin.fileno() if sys.stdin and not sys.stdin.closed else None
        if fd is not None and os.isatty(fd):
            import termios
            import tty
            tty_state[0] = (fd, termios.tcgetattr(fd))
            tty.setcbreak(fd)
            read = lambda: os.read(fd, 1).decode(errors="ignore")
        else:
            read = lambda: sys.stdin.read(1)
        while not stop_all.is_set():
            k = read()
            if not k:
                return
            k = k.lower()
            if k == "s":
                ctrl("start")
            elif k == "r":
                ctrl("resume")
            elif k in "1234":
                ctrl(f"push {k}")
            elif k == "x":
                ctrl("stop")
            elif k == "q":
                quit_now("q")
                return

    threading.Thread(target=poll_ds, daemon=True).start()
    if not a.no_ds_stream:
        from .ds_stream import base_from_status_url, ensure_camera_stream

        def ds_stream():
            img_ok = lambda: core.img_t is not None and now() - core.img_t < 0.5
            r = ensure_camera_stream(base_from_status_url(a.ds_url), img_ok, say=lambda m: print(m, flush=True))
            log.write(now(), "ds_stream", result=r)
        threading.Thread(target=ds_stream, daemon=True).start()
    threading.Thread(target=keys, daemon=True).start()

    perf, last_print = [], [now()]
    alerts = EventAlerts()                    # 상태 전환은 바로 한 줄, '정책 튐' STOP 은 경고 상자 + 터미널 벨

    def tick():
        t0 = time.perf_counter()
        with lock:
            t = now()
            if last_js[0] is not None:       # 관절 전체(21개) 위치·속도·토크를 주기마다
                tj, n, pos, vel, eff = last_js[0]
                log.write(t, "js", tj=tj, name=n, pos=pos, vel=vel, eff=eff)
            core.tick(t)
            alert_lines = alerts.poll(core.arb)
            if core.sam is not None:
                for te, ev in core.sam.pop_events():
                    alert_lines.append(f"[SAM] {ev}")
            if core.seq is not None:
                seq_lines = core.seq.pop_msgs()
                if any("점검 통과" in x or "점검 실패" in x for x in seq_lines) and core.seq.last_check is not None:
                    from .ros_adapter import format_summary
                    seq_lines = [format_summary(core.seq.last_check).replace("(발행 없음: 모니터 전용)", "(점검: 발행 없음)")] + seq_lines
                alert_lines = seq_lines + alert_lines
            dt = time.perf_counter() - t0            # 알림 출력은 주기 시간 측정에서 뺀다
            perf.append(dt)
            for line in alert_lines:
                print(color_line(line, color_tty), flush=True)
            if t - last_print[0] >= 1.0:
                p = np.asarray(perf) * 1e3
                arb = core.arb
                log.write(t, "perf", ticks=len(p), p50_ms=float(np.percentile(p, 50)), max_ms=float(p.max()),
                          over_period=int((p > 1e3 / a.hz).sum()), bad_images=core.bad_images)
                ph = f"[{core.seq.phase.value}] " if core.seq is not None else ""
                print(f"{'LIVE' if a.live else 'DRY'} {ph}{arb.mode.value:5s} status={arb.last_status} onoff={arb.last_onoff} "
                      f"img_age={min(arb.img_age(t), 99):.2f}s rec={core.recording_ok(t)} tick p50={np.percentile(p, 50):.1f}ms "
                      f"max={p.max():.1f}ms pub={core.n_published} clip={core.n_clipped} jumpSTOP={alerts.n_jump} "
                      f"el_eff={'-' if core.eff is None else f'{core.eff:.1f}'}/{core.torque_limit:.0f} trqSTOP={core.n_torque_trips}"
                      + (f" sam={core.sam.last.get('phase', '-')}{'(M)' if core.sam.last.get('masked') else ''}"
                         f"{'(DENT)' if core.sam.last.get('dent') else ''} "
                         f"{core.sam.last.get('wall_ms', '-')}ms n={core.sam_frames}"
                         + (f" drop={core.sam_worker.n_drop} skip={core.loop.last_skip}" if core.sam_worker is not None else "")
                         + (f" ensR={getattr(core, 'n_ens_reset', 0)}" if core.sam_ens_reset != "off" else "")
                         + (f" crop={core.sam.fix_stats.get('n_crop', 0)} grow={core.sam.fix_stats.get('n_grow_clip', 0)}"
                            if core.sam is not None and hasattr(core.sam, "fix_stats") else "")
                         if core.sam is not None else "")
                      + (f" stop='{arb.stop_reason}'" if arb.mode is Mode.STOP else ""), flush=True)
                if core.q9 is not None:
                    sent = core.limits.clip(core.loop.last_cmd)[0] if arb.mode is Mode.AUTO and core.loop.last_cmd is not None else None
                    print("   q   " + " ".join(f"{j[2:] if j.startswith('r_') else j}={fmt_j(j, v)}" for j, v in zip(POLICY_JOINTS, core.q9)), flush=True)
                    if sent is not None:
                        print("   cmd " + " ".join(f"{j[2:] if j.startswith('r_') else j}={fmt_j(j, v)}" for j, v in zip(POLICY_JOINTS, sent)), flush=True)
                if img_bin is not None:
                    img_bin.flush(); img_idx.flush()
                if pin_bin is not None:
                    pin_bin.flush(); pin_idx.flush()
                perf.clear(); last_print[0] = t
                log.f.flush()

    node.create_timer(1.0 / a.hz, tick)
    print(f"ready ({'LIVE: 명령 발행함' if a.live else 'DRY-RUN: 발행 안 함'}"
          f"{', 텔레옵 없음: 정지는 x / q / Ctrl-C / 비상정지' if a.no_teleop else ''}) run_dir={run_dir}\n"
          + ("  키(Enter 불필요): s = 시작(AUTO), x = 정지, q = 즉시 정지+종료" if a.no_prestart else
             "  키(Enter 불필요): s ① 베이스 자세로 이동 → s ② 정책 점검(발행 없음) → s ③ 실행 시작 | "
             "r = 한 번 실행한 뒤 그 자리에서 바로 재개 | x = 정지 | q = 즉시 정지+종료\n"
             + (f"  실행 중 s = 캔 집기 그만 → 베이스 자세 → 모션 {a.auto_push} 상자 밀기 (자동)" if a.auto_push else
                "  실행 중 s = 정책 정지(작업 끝) → s = 베이스 자세로 → 1~4 = 상자 밀기 모션 재생")), flush=True)
    try:
        while rclpy.ok() and not stop_all.is_set():
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        if tty_state[0] is not None:
            import termios
            termios.tcsetattr(tty_state[0][0], termios.TCSADRAIN, tty_state[0][1])
        with lock:
            core.request_stop(now(), "shutdown")
            log.write(now(), "end", n_torque_trips=core.n_torque_trips, n_published=core.n_published, n_clipped=core.n_clipped, frames=core.loop.frame,
                      n_jump_stops=alerts.n_jump)
        core.close()
        log.close()
        if img_bin is not None:
            img_bin.close(); img_idx.close()
        if pin_bin is not None:
            pin_bin.close(); pin_idx.close()
        print(f"종료. 로그 {run_dir}", flush=True)
        node.destroy_node()
        if rclpy.ok():          # Ctrl-C(SIGINT)면 rclpy 가 이미 종료함
            rclpy.shutdown()


def run_infer_only(a, meta, policy, log):
    """모니터 전용. Command 발행기를 만들지 않는다 (명령 토픽 import 도 하지 않음)."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState

    from .ros_adapter import InferMonitor, format_summary

    rclpy.init()
    node = Node("crashlab_hgdagger_monitor")
    mon = InferMonitor(policy, meta, log)
    now = time.time
    be = qos_profile_sensor_data
    node.create_subscription(CompressedImage, "/aeirobot/alice/vr/left_image", lambda m: mon.on_image(m.data, now()), be)
    node.create_subscription(JointState, "/joint_states", lambda m: mon.on_joint_state(m.name, m.position, now()), be)
    tty = sys.stdout.isatty()
    last = [now()]

    def tick():
        t = now()
        mon.tick(t)
        if t - last[0] >= 1.0:
            s = mon.summary()
            txt = format_summary(s, mon.bad_images, mon.skipped)
            if s is not None:
                log.write(t, "infer_summary", ok=s["ok"], n=s["n"], infer_p50=s["infer_p50"], infer_max=s["infer_max"],
                          hard=s["hard"].tolist(), jump=s["jump"].tolist(), train=s["train"].tolist())
            log.f.flush()
            print(("\033[2J\033[H" if tty else "") + time.strftime("%H:%M:%S ") + txt + "\n(Ctrl-C 종료)", flush=True)
            last[0] = t

    node.create_timer(1.0 / a.hz, tick)
    print(f"MONITOR ONLY (발행기 없음) log={log.path}", flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        log.write(now(), "monitor_end", n=mon.n, skipped=mon.skipped, bad_images=mon.bad_images)
        log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
