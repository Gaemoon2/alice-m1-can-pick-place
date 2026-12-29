"""HG-DAgger 배관 리허설: ACT 루프(AUTO/HUMAN/STOP) + 가짜 텔레옵 + 사이드 로그를 sim에서 돌린다.

공용 로직은 `hgdagger/` (실기 루프도 같은 코드). 이 스크립트는 Isaac 환경·정책 서버 연결만 맡는다.
sim 성공률은 판단하지 않는다(배관 확인용).

1) 정책 서버: sim_m1/README.md "ACT 실행" 1) 과 같음
2) 자동 시나리오 (헤드리스):
   ~/isaacsim/python.sh sim_m1/scripts/run_hgdagger_sim.py --seconds 40 --scenario default
3) 키보드 (창): --gui --scenario none
   Enter 시작/재개 · X 정지 · Y 텔레옵 토글(사람이 끔) · U 신호 없이 끔(자동 off 흉내)
   1 손끝 X(테이블 가로, + 로봇 오른쪽) · 2 손끝 Y(테이블 깊이, + 먼 쪽) · 3 손끝 Z(위) · 4 waist_y 선택 · ↑/↓ 손끝 ±1 cm(오른팔 7축 IK, sim/arm_ik.py) 또는 waist_y ±2°
   G 그리퍼 열기/닫기 전환. 같은 조작을 "HG-DAgger control" 팝업(sim/hg_panel.py)의 버튼·체크박스(하나만 선택)로도 할 수 있다

출력: sim_m1/results/hgdagger_runs/<timestamp>/ep{i}_side.jsonl, ep{i}_head.webm, ep{i}_frames.npz, result.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--socket", default=str(Path.home() / "gyeongmun/runs/act_real_20261202/policy.sock"))
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--seconds", type=float, default=40.0)
ap.add_argument("--n-standing", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--placement", default="measured", choices=["measured", "fitted", "fit1204"],
                help="베이스 배치: measured = 12-04 실측, fit1204 = 1204 녹화 프레임 피팅, fitted = 옛 1127 영상 피팅")
ap.add_argument("--scenario", default="default", help="default | jump | none(키보드만)")
ap.add_argument("--grip", default="auto", choices=["auto", "1127", "1204"],
                help="정책 그리퍼 단위. 기존 train_c50_s50k = 1127(−0.7 벌림), 새 데모 ckpt = 1204(0.7 벌림). "
                     "auto = 정책 서버 meta.grip_convention (없으면 1127)")
ap.add_argument("--posture", default="auto", choices=["auto", "scene", "1204"],
                help="scene = scene.json 기준 에피소드(−50°/40°, 기존 ckpt와 같음), 1204 = 1204 데이터 ep2~23 첫 프레임 (양팔·허리·머리 전부). "
                     "auto = 그리퍼 규약이 1204면 1204, 아니면 scene")
# 실물 맞춤 옵션 (run_act_sim.py 와 같음, 2026-12-09 반영)
ap.add_argument("--physics-dt", type=float, default=1 / 120, help="물리 스텝 [s] (env 기본 1/120)")
ap.add_argument("--can-physx", default=None, help='캔 PhysX 설정 JSON, 예 {"pos_iters":32,"vel_iters":4,"ccd":true,"max_depen_vel":1.0}')
ap.add_argument("--background", action="store_true", help="배경 물체 켜기 (fit1204 배치면 1204 영상으로 구운 텍스처)")
ap.add_argument("--can-friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"), help="캔 물리 재질 마찰. 미지정 = 재질 없음(0.5)")
ap.add_argument("--can-friction-combine", choices=["average", "min", "multiply", "max"], default=None, help="캔 마찰 합치기 (min 이면 캔 값 그대로)")
ap.add_argument("--init-pose", default=None, help="시작 자세 JSON (pose_rad, 예: sim_m1/config/initial_pose_test1204_ep1.json). --posture 위에 덮어씀")
ap.add_argument("--layout", default=None, help="고정 캔 배치 json (예: sim_m1/config/replay_layout_20261204_fit1204.json). 없으면 무작위 배치")
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--out", default=None)
ap.add_argument("--gui", action="store_true")
ap.add_argument("--entry-grace", type=float, default=0.5,
                help="AUTO 진입 후 이 시간(s) 동안 '정책 튐' STOP 대신 변화량 제한만 (sim 전용 완화, 0 = 실기와 같음)")
ap.add_argument("--adaptive-window", type=int, default=0, metavar="W_SMALL",
                help="0 = 끔(기본). N 이면 파지·놓기 구간에서 최근 N 개 묶음만 앙상블 (사이드 로그 tick.ens_w)")
ap.add_argument("--key-script", default="", help='시험용: 시각에 키 넣기 "6:Y,7:KEY_3,7.5:UP,12:Y" (키 이름은 팝업·키보드와 같음)')
ap.add_argument("--vr", default="", metavar="HOST:PORT",
                help="Quest 앱 중계(hgdagger/vr_relay.py) 주소, 예 127.0.0.1:10101. "
                     "왼손 주먹 0.5 s = Y(텔레옵 토글), 오른손 = 손끝 IK, 오른 검지 = 그리퍼, 헤드셋에 머리 카메라 영상")
ap.add_argument("--vr-gain", type=float, default=1.0, help="손 이동 → 로봇 손끝 이동 배율")
ap.add_argument("--vr-grip-gain", type=float, default=2.0, help="검지 굽힘 배율 (2 = 반만 쥐어도 닫힘, 벤더 기본)")
ap.add_argument("--vr-stale", type=float, default=1.5,
                help="손 pose 가 이 시간(s) 넘게 끊기면 텔레옵 '신호 없이 꺼짐' → STOP. 그 전까지는 팔이 마지막 목표에 머묾 "
                     "(12/16: 0.5 → 1.5, 핫스팟 0.5–0.9 s 끊김으로 STOP 잦음)")
ap.add_argument("--follow-speed", type=float, default=0.0,
                help="텔레옵 켜진 동안 명령이 목표를 따라가는 관절 속도 상한 deg/s (그리퍼 제외, 즉시). 0 = 예전(켤 때 3 s 램프 후 바로)")
ap.add_argument("--follow-tau", type=float, default=0.3, help="따라가기 시정수 s (--follow-speed 와 함께)")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui, "width": 1280 if args.gui else 640, "height": 720 if args.gui else 360})
ROOT_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
sys.path.insert(0, str(ROOT_REPO))
from multiprocessing.connection import Client  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from env import CFG, POLICY_JOINTS, ROOT, AliceCanEnv  # noqa: E402
from placement import PlacementParams  # noqa: E402

if args.layout:  # 실측 고정 배치: env.reset 이 쓰는 배치 함수를 layout 캔으로 바꾼다 (run_act_sim.py 와 같은 방식)
    import env as _E
    from placement import CanPose
    _lp = Path(args.layout); _lp = _lp if _lp.is_absolute() else ROOT.parent / _lp
    LAYOUT = json.loads(_lp.read_text())
    _poses = [CanPose(kind=c["kind"], variant=c["variant"], standing=c["standing"], x=c["x"], y=c["y"],
                      yaw=float(np.radians(c["yaw_deg"])), extra={"name": c["name"]}) for c in LAYOUT["cans"]]
    _E.sample = lambda *_a, **_k: _poses
    _mb = LAYOUT.get("measured_base", {})
    if _mb and (list(_mb.get("corner_xy_m", CFG["robot"]["corner_xy"])) != list(CFG["robot"]["corner_xy"]) or _mb.get("yaw_deg", 90.0) != CFG["robot"]["yaw_deg"]):
        print("WARNING layout measured_base != scene.json robot", _mb, CFG["robot"]["corner_xy"], CFG["robot"]["yaw_deg"], flush=True)
    if "box_corner_xy_m" in LAYOUT and list(LAYOUT["box_corner_xy_m"]) != list(CFG["box"]["corner_xy"]):
        print("WARNING layout box != scene.json box", LAYOUT["box_corner_xy_m"], CFG["box"]["corner_xy"], flush=True)
    print("layout", _lp.name, [(c["name"], c["x"], c["y"], c["standing"]) for c in LAYOUT["cans"]], flush=True)
if args.background:
    CFG["scene_objects_only"] = False
    if args.placement == "fit1204":
        CFG["background_baked"] = "background_baked_1204.json"
    print("background", CFG.get("background_baked", "background_baked.json"), flush=True)

from hgdagger import joint_map as jm  # noqa: E402
from hgdagger import side_log  # noqa: E402
from hgdagger.arbiter import ArbiterConfig, Mode  # noqa: E402
from hgdagger.fake_teleop import FakeTeleop, ScriptedOperator, load_target_limits  # noqa: E402
from hgdagger.loop import HGDaggerLoop  # noqa: E402
from hgdagger.arbiter import AdaptiveWindowConfig  # noqa: E402

assert tuple(POLICY_JOINTS) == jm.POLICY_JOINTS
D = np.pi / 180

# 자동 시나리오: (시각 s, 동작, 인자). 오른팔 7·그리퍼·waist_y 순서의 offset(rad) = 켤 때 사람 손이 로봇과 어긋난 양
SCENARIOS = {
    "default": [
        (0.0, "offset", np.r_[np.full(7, 8 * D), 0.0, 3 * D]),
        (6.0, "on", None), (14.0, "off", None),            # 정상 개입 → 사람이 끔 → 0.5 s 뒤 AUTO
        (20.0, "offset", np.r_[np.full(7, -5 * D), 0.0, 0.0]),
        (22.0, "on", None), (28.0, "autooff", None),       # 저절로 꺼짐 → STOP
        (32.0, "resume", None),                             # 사람이 재개 → AUTO
    ],
    "jump": [(0.0, "offset", np.r_[np.full(7, 10 * D), 0.0, 0.0]), (6.0, "on", None), (12.0, "off", None)],
    "none": [],
}

out_dir = Path(args.out) if args.out else ROOT / "results/hgdagger_runs" / time.strftime("%Y%m%d_%H%M%S")
out_dir.mkdir(parents=True, exist_ok=True)
conn = Client(args.socket, family="AF_UNIX")
conn.send(("meta",)); meta = conn.recv()
print("policy meta", meta, flush=True)
assert tuple(meta["joint_names"]) == jm.POLICY_JOINTS and abs(meta["fps"] - 30.0) < 1e-6


def policy_fn(rgb, q9):
    conn.send(("infer", rgb, q9)); _, chunk, _ = conn.recv()
    return chunk


if args.grip == "auto":
    args.grip = meta.get("grip_convention", "1127")
GRIP = jm.GRIP_1127 if args.grip == "1127" else jm.GRIP_1204
print("gripper convention", args.grip, flush=True)
if args.posture == "auto":
    args.posture = "1204" if args.grip == "1204" else "scene"
env = AliceCanEnv(app, placement=args.placement, control_hz=meta["fps"], physics_dt=args.physics_dt, grip=args.grip)
if args.can_physx:
    env.can_physx = json.loads(args.can_physx)
if args.can_friction:
    env.can_friction = tuple(args.can_friction); env.can_friction_combine = args.can_friction_combine
    print("can_friction", env.can_friction, env.can_friction_combine, flush=True)
print("physics_dt", env.dt, "can_physx", env.can_physx, flush=True)
env.stage.SetTimeCodesPerSecond(meta["fps"])
env.start()
q_init = None
if args.posture == "1204":
    from env import initial_pose_1204  # 1204 데이터 첫 프레임 전 관절 (2026-12-08, 이전엔 허리·머리만)
    q_init = initial_pose_1204(args.grip)
if args.init_pose:  # 특정 녹화 첫 프레임 자세: --layout 배치와 같은 녹화에서 시작
    _ip = Path(args.init_pose); _ip = _ip if _ip.is_absolute() else ROOT.parent / _ip
    q_init = dict(q_init or {}); q_init.update(json.loads(_ip.read_text())["pose_rad"])
print("posture", args.posture, "init_pose", args.init_pose, flush=True)

# ---------------------------------------------------------------- 키보드 (GUI)
KEYQ = []
if args.gui:
    import carb.input
    import omni.appwindow
    _kb = omni.appwindow.get_default_app_window().get_keyboard()

    def _on_key(e, *_):
        if e.type == carb.input.KeyboardEventType.KEY_PRESS:
            KEYQ.append(e.input.name)
        return True
    _sub = carb.input.acquire_input_interface().subscribe_to_keyboard_events(_kb, _on_key)
    from hg_panel import ControlPanel  # 조작 팝업: 버튼·관절 체크 → KEYQ (키보드와 같은 처리)
    PANEL = ControlPanel(KEYQ, jm.GRIP_IDX, jm.POLICY_JOINTS.index("waist_y"), grip_open=(0.7 if args.grip == "1204" else -0.7))

# ---------------------------------------------------------------- 손끝 IK (C안: 시뮬과 같은 URDF, 오른팔 7축만)
from arm_ik import ARM as IK_ARM, RightArmIK  # noqa: E402

SEL_KEYS = ["x", "y", "z", "waist_y"]
KEY_SCRIPT = [(float(a), b) for a, b in (x.split(":") for x in args.key_script.split(",") if x)]
IK = RightArmIK()


def _full_q(target9):
    q = dict(env.q_hold)                       # 허리 pitch·머리·왼팔 = 시작 자세 그대로
    q.update({j: float(v) for j, v in zip(jm.POLICY_JOINTS, target9)})
    return q


T_WB = env.base_T()                            # base_footprint → 테이블(world) 좌표. world x = 테이블 긴 변(가로, + 로봇 오른쪽),
R_WB = T_WB[:3, :3]                            # world y = 테이블 깊이(+ 로봇에서 먼 쪽), z = 위. 원점 = 테이블 왼쪽 앞 모서리


def hand_xyz(target9):
    """손끝 위치, 테이블 좌표(m)."""
    return (T_WB @ IK.tip_pose(_full_q(target9)))[:3, 3]


def nudge_hand(axis, d, tp, lo, hi):
    """테이블 좌표 축(axis 0 가로 / 1 깊이 / 2 위)으로 d m 이동 → 로봇 좌표로 바꿔 IK."""
    q = _full_q(tp.target)
    p = IK.tip_pose(q)[:3, 3].copy(); p += R_WB.T @ (np.eye(3)[axis] * d)
    q2, err, ok = IK.solve_position(q, p, lo[:7], hi[:7])
    if err > 0.005:                            # 5 mm 넘게 못 맞추면 움직이지 않음 (한계·도달거리)
        msg = f"IK failed: {'xyz'[axis]} {d * 100:+.0f} cm (err {err * 1000:.0f} mm, joint limit/reach)"
        print(msg, flush=True)
        return msg
    tg = tp.target.copy(); tg[:7] = [q2[n] for n in IK_ARM]
    tp.set_target(tg)
    return "" if ok else f"partial: err {err * 1000:.1f} mm"


VR = None
if args.vr:
    from hgdagger.vr_input import HandMapper, VRLink  # noqa: E402
    VR = VRLink(args.vr)
    print("VR relay connected", args.vr, flush=True)
D2 = np.pi / 180


def vr_overlay(frame, mode, tp, st, ik_err):
    """헤드셋용 영상: 머리 카메라 + 모드·안내 글자 → jpeg."""
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).copy()
    col = {"AUTO": (80, 200, 80), "HUMAN": (0, 170, 255), "STOP": (60, 60, 230)}.get(mode, (200, 200, 200))
    cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
    age = st.get("pose_age", 1e9)
    cv2.putText(img, f"{mode}  teleop={'ON' if tp.on else 'off'}  grip={tp.target[jm.GRIP_IDX]:.2f}  hand={'ok' if age < 0.3 else ('WAIT' if age < args.vr_stale else 'LOST')}",
                (8, 21), 0, 0.55, col, 2)
    cv2.putText(img, "left fist 0.5s = teleop on/off" + (f"   IK err {ik_err * 1000:.0f}mm" if ik_err > 0.01 else ""),
                (8, 352), 0, 0.5, (255, 255, 255), 1)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


# ---------------------------------------------------------------- Isaac 창 시점 저장·복원 (--gui --vr, 12/16)
# 사용자가 맞춘 뷰포트 시점을 2 s 마다 sim_m1/config/vr_view.json 에 저장, 다음 실행 시작 때 그 시점으로 맞춘다.
VIEW_FILE = ROOT / "config/vr_view.json" if (args.gui and args.vr) else None


def _view_get():
    from omni.kit.viewport.utility import get_active_viewport
    import omni.usd
    from pxr import Gf, Usd, UsdGeom
    vp = get_active_viewport(); path = str(vp.camera_path)
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    coi = prim.GetAttribute("omni:kit:centerOfInterest").Get() if prim.HasAttribute("omni:kit:centerOfInterest") else Gf.Vec3d(0, 0, -1)
    eye, tgt = M.Transform(Gf.Vec3d(0, 0, 0)), M.Transform(Gf.Vec3d(*coi))
    out = dict(camera=path, eye=[round(float(v), 4) for v in eye], target=[round(float(v), 4) for v in tgt])
    w = PANEL.win                                   # HG-DAgger control 패널 위치·크기
    out["panel"] = [int(w.position_x), int(w.position_y), int(w.width), int(w.height)]
    wi, aw = _app_window()                          # 메인 창 위치 (전체화면이 아닐 때만 갱신 → 다음에 같은 모니터에 띄움)
    if wi is not None and not wi.is_window_fullscreen(aw):
        p = wi.get_window_position(aw); out["window_pos"] = [int(p.x), int(p.y)]
    elif _view_last and "window_pos" in _view_last:
        out["window_pos"] = _view_last["window_pos"]
    return out


def _app_window():
    try:
        import carb.windowing
        import omni.appwindow
        return carb.windowing.acquire_windowing_interface(), omni.appwindow.get_default_app_window().get_window()
    except Exception:
        return None, None


def _window_fullscreen(v):
    """메인 창: (저장된 위치로 옮긴 뒤) 최대화.
    전체화면은 X11·NVIDIA·GNOME 46 에서 합성을 건너뛰어 GNOME 화면 녹화에 검게 찍혀서 최대화로 바꿈 (12/16)."""
    import carb
    wi, aw = _app_window()
    if wi is None or aw is None:
        return
    if wi.is_window_fullscreen(aw):
        wi.set_window_fullscreen(aw, False)
    if v and "window_pos" in v:
        wi.set_window_position(aw, carb.Int2(*v["window_pos"]))
    wi.maximize_window(aw)


def _view_set(v):
    if "panel" in v:
        x, y, w, h = v["panel"]
        PANEL.win.position_x, PANEL.win.position_y, PANEL.win.width, PANEL.win.height = x, y, w, h
    cam = v.get("camera", "/OmniverseKit_Persp")
    try:
        from isaacsim.core.rendering_manager import ViewportManager
        ViewportManager.set_camera_view(cam, eye=list(v["eye"]), target=list(v["target"]))
    except ImportError:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=np.array(v["eye"]), target=np.array(v["target"]), camera_prim_path=cam)


_view_last = None
if VIEW_FILE is not None:
    try:
        if VIEW_FILE.exists():
            _view_last = json.loads(VIEW_FILE.read_text())
        _window_fullscreen(_view_last)
        for _ in range(5):                 # 전체화면 크기가 잡힌 뒤 패널·시점을 놓는다
            app.update()
        if _view_last:
            _view_set(_view_last)
            for _ in range(3):
                app.update()
        print("viewport restored", VIEW_FILE.name, _view_last, flush=True)
    except Exception as e:  # 시점 복원 실패는 실행을 막지 않는다
        print("viewport restore failed:", e, flush=True)


def view_autosave():
    global _view_last
    if VIEW_FILE is None:
        return
    try:
        v = _view_get()
        if v != _view_last:
            VIEW_FILE.write_text(json.dumps(v, indent=1)); _view_last = v
    except Exception as e:
        print("viewport save failed:", e, flush=True)


results = []
for ep in range(args.episodes):
    rgb, state = env.reset(PlacementParams(seed=args.seed + ep, n_standing=args.n_standing), q_init=q_init, settle_steps=30)
    log = side_log.SideLog(out_dir / f"ep{ep}_side.jsonl", round=args.round, ckpt=meta["ckpt"], clock="sim",
                           scenario=args.scenario, grip=args.grip, posture=args.posture, seed=args.seed + ep,
                           init_pose=args.init_pose, layout=args.layout, background=args.background,
                           can_friction=args.can_friction, physics_dt=args.physics_dt)
    lo, hi = load_target_limits(grip=GRIP)   # 실기 IK 가 낼 수 있는 범위로 목표 자르기
    tp = FakeTeleop(jump=(args.scenario == "jump"), grip=GRIP, lo=lo, hi=hi,
                    follow_vmax=(args.follow_speed * D if args.follow_speed > 0 else None), follow_tau=args.follow_tau)
    tp.set_target(state)
    script = SCENARIOS[args.scenario]
    op = ScriptedOperator(tp, [s for s in script if s[1] != "resume"], sweep=np.r_[np.full(7, 4 * D), 0.0, 2 * D])
    resumes = [s[0] for s in script if s[1] == "resume"]
    loop = HGDaggerLoop(policy_fn, meta["chunk"], log, teleop=tp, cfg=ArbiterConfig(control_hz=meta["fps"], entry_grace=args.entry_grace), grip=GRIP,
                        adaptive=(AdaptiveWindowConfig(w_small=args.adaptive_window) if args.adaptive_window else None))
    vw = cv2.VideoWriter(str(out_dir / f"ep{ep}_head.webm"), cv2.VideoWriter_fourcc(*"VP90"), meta["fps"], (640, 360))
    dt = 1.0 / meta["fps"]
    T = int(args.seconds * meta["fps"])
    hold = state.copy()
    rec = dict(t=[], state=[], ik=[], applied=[], mode=[], grip_cmd=[])
    # mp4v: 이 PC OpenCV에 H.264 인코더가 없음. 캐시 단계(cv2)에서 읽기만 하면 되므로 충분
    vmp4 = cv2.VideoWriter(str(out_dir / f"ep{ep}_head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), meta["fps"], (640, 360))
    last_rgb = rgb if rgb is not None else np.zeros((360, 640, 3), np.uint8)
    sel = "x"
    ik_msg = ""
    loop.arb.request_start(0.2)            # 시작 명령 (점검 통과해야 AUTO)
    if VR is not None:
        g_open = GRIP.hi if args.grip == "1204" else GRIP.lo        # 1204: 0.7 벌림 / 1127: −0.7 벌림
        g_closed = GRIP.lo if args.grip == "1204" else GRIP.hi
        VMAP = HandMapper(gain=args.vr_gain, grip_gain=args.vr_grip_gain, grip_open=g_open, grip_closed=g_closed,
                          stale_s=args.vr_stale)
        vr_st = VR.tick(None, tp.status(0.0))
        vr_tog, vr_app = vr_st.get("toggles", 0), vr_st.get("app_onoff", 0)
        vr_was_on, vr_err = False, 0.0
    for k in range(T):
        t = k * dt
        # 사람 입력
        KEYQ.extend(n for ts, n in KEY_SCRIPT if abs(t - ts) < dt / 2)
        if VR is not None:   # Quest: 왼손 주먹 / 앱 onoff → Y, 손 추적 끊김 0.5 s → U(신호 없이 꺼짐 = STOP)
            vr_st = VR.tick(vr_overlay(last_rgb, loop.arb.mode.value, tp, VR.last, vr_err) if k % 2 == 0 else None, tp.status(t))
            if vr_st.get("toggles", 0) > vr_tog:
                vr_tog = vr_st["toggles"]; KEYQ.append("Y"); log.write(t, "vr", d="fist_toggle")
            if vr_st.get("app_onoff", 0) > vr_app:
                vr_app = vr_st["app_onoff"]
                if bool(vr_st.get("app_onoff_last")) != tp.on:
                    KEYQ.append("Y"); log.write(t, "vr", d="app_onoff")
            if tp.on and not VMAP.fresh(vr_st) and "U" not in KEYQ:
                KEYQ.append("U"); log.write(t, "vr", d="hand_lost", age=float(min(vr_st.get("pose_age", 1e9), 99)))
        for name in KEYQ:
            if name in ("ENTER", "NUMPAD_ENTER"):
                loop.arb.request_start(t)
            elif name == "X":
                loop.arb.request_stop(t, "manual stop key")
            elif name == "Y":
                tp.set_target(state) if not tp.on else None; tp.toggle(t, state, human_signal=True)
            elif name == "U" and tp.on:
                tp.toggle(t, state, human_signal=False)
            elif name.startswith("KEY_") and name[4:] in ("1", "2", "3", "4"):
                sel = SEL_KEYS[int(name[4:]) - 1]           # 1 손끝 X(테이블 가로) · 2 Y(테이블 깊이) · 3 Z(위) · 4 waist_y
            elif name in ("UP", "DOWN"):
                sgn = 1 if name == "UP" else -1
                if sel == "waist_y":
                    tp.nudge(jm.POLICY_JOINTS.index("waist_y"), sgn * 2 * D)
                else:                                       # 손끝 ±1 cm → 오른팔 7축 IK (sim/arm_ik.py)
                    ik_msg = nudge_hand("xyz".index(sel), sgn * 0.01, tp, lo, hi)
            elif name == "G":
                g = tp.target[jm.GRIP_IDX]; tp.nudge(jm.GRIP_IDX, (GRIP.hi if abs(g - GRIP.lo) < abs(g - GRIP.hi) else GRIP.lo) - g)
        KEYQ.clear()
        if VR is not None:
            if tp.on and not vr_was_on:      # 켜는 순간: 손 pose ↔ 로봇 손끝 기준점
                VMAP.set_anchor(vr_st, IK.tip_pose(_full_q(tp.target)))
                log.write(t, "vr", d="anchor", hand=vr_st.get("p"))
            if tp.on:
                goal = VMAP.tip_goal(vr_st)
                tg = tp.target.copy()
                if goal is not None:
                    q2, vr_err, _ok = IK.solve_position(_full_q(tg), goal[0], lo[:7], hi[:7], R_goal=goal[1])
                    if vr_err < 0.03:            # 3 cm 넘게 못 맞추면(한계·도달거리) 팔은 그대로
                        tg[:7] = [q2[n] for n in IK_ARM]
                g = VMAP.grip(vr_st)
                if g is not None:
                    tg[jm.GRIP_IDX] = g
                tp.set_target(tg)
            vr_was_on = tp.on
        if VIEW_FILE is not None and k % 15 == 5:
            view_autosave()
        if k % 3 == 0:   # 캔 위치 (m, 테이블 좌표) — 창을 닫아 끝나도 남도록 사이드 로그에 바로 쓴다 (12/16 캔 튐 분석용)
            log.write(t, "cans", p=np.round(env.can_world_poses(), 4).tolist())
        if args.gui and k % 3 == 0:
            PANEL.update(t, loop.arb.mode.value, tp.target, sel, hand_xyz(tp.target), ik_msg)
        if any(abs(t - r) < dt / 2 for r in resumes):
            loop.arb.request_start(t)
        op.tick(t, state)
        cmd = loop.step(t, rgb, state, t if rgb is not None else None)
        if cmd is not None:
            hold = np.asarray(cmd, float)
        # 녹화: 프레임 k = 이 주기의 관측(rgb, state) + 이 주기의 IK 목표·명령 (Data Studio 와 같은 의미)
        if rgb is not None:
            last_rgb = rgb
        frame = last_rgb if rgb is None else rgb
        vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)); vmp4.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        rec["t"].append(t); rec["state"].append(state.copy()); rec["ik"].append(tp.ik_target())
        rec["applied"].append(np.asarray(cmd if cmd is not None else np.full(9, np.nan), float)); rec["mode"].append(loop.arb.mode.value)
        rec["grip_cmd"].append(float(hold[jm.GRIP_IDX]))   # 그리퍼 action = 실제 나간 명령(AAM q_d 에 해당)
        rgb, state = env.step(hold.astype(np.float32))   # 아무도 안 보내면 마지막 명령 유지
    vw.release(); vmp4.release(); log.close()
    np.savez(out_dir / f"ep{ep}_frames.npz", hold=json.dumps(env.q_hold), fps=meta["fps"], grip=args.grip,
             **{k: np.asarray(v) for k, v in rec.items()})
    ev = [(round(e.t, 3), e.kind, e.detail) for e in loop.arb.events]
    r = dict(episode=ep, conflicts=loop.conflicts, final_mode=loop.arb.mode.value, events=ev,
             frames_by_mode={m: rec["mode"].count(m) for m in ("AUTO", "HUMAN", "STOP")})
    results.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
(out_dir / "result.json").write_text(json.dumps(dict(meta=meta, args=vars(args), episodes=results), indent=1, ensure_ascii=False))
conn.send(("close",))
if VR is not None:
    VR.close()
print("saved", out_dir, flush=True)
if args.gui:
    env.timeline.pause()
    while app.is_running():
        app.update()
app.close()
