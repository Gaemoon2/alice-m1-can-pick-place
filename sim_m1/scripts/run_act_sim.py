"""시뮬에서 실물 학습 ACT 폐루프 실행.

1) 정책 서버(학습 컨테이너) 먼저 실행:
   docker exec -d act-train python3 -W ignore act/policy_server.py \
       --ckpt runs/act/train_c50_s50k/policy_last.ckpt --socket runs/act/policy.sock
2) ~/isaacsim/python.sh sim_m1/scripts/run_act_sim.py --episodes 3 --seconds 60 --n-standing 4 --seed 0

제어: 30 Hz(학습 데이터 fps), 매 스텝 추론 + ACT temporal ensembling(k=0.01).
출력: sim_m1/results/act_runs/<timestamp>/ep{i}_head.mp4, ep{i}_overview.mp4, result.json
성공 판정: 박스 내부(칸) 안에 들어간 캔 수 (캔 중심이 박스 내부 사각형 안 & z < 박스 높이)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--socket", default=str(Path.home() / "gyeongmun/runs/act_real_20261202/policy.sock"))
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--n-standing", type=int, default=4)
ap.add_argument("--n-crushed", type=int, default=2, help="찌그러진 캔 수 (정상 캔 = 6 − 이 값). 0 이면 정상 캔 6개 (2026-12-11)")
ap.add_argument("--n-cans", type=int, default=6, help="전체 캔 수 1~6 (정상 캔 = 이 값 − n-crushed). 예: --n-cans 4 --n-standing 4 --n-crushed 0 = 서 있는 정상 캔 4개")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--placement", default="measured", choices=["measured", "fitted", "fit1204"],
                help="베이스 배치: measured = 12-04 실측, fit1204 = 1204 녹화 프레임 피팅, fitted = 옛 1127 영상 피팅")
ap.add_argument("--ensemble-k", type=float, default=0.01)
ap.add_argument("--adaptive-window", type=int, default=0, metavar="W_SMALL",
                help="0 = 끔(기본). N 이면 파지·놓기 구간에서 최근 N 개 묶음만 앙상블 (hgdagger.arbiter.AdaptiveWindowConfig)")
ap.add_argument("--query-every", type=int, default=1, help="1이면 매 스텝 추론+앙상블, N이면 N스텝마다 청크 실행")
ap.add_argument("--out", default=None)
ap.add_argument("--physics-dt", type=float, default=1 / 120, help="물리 스텝 [s] (env 기본 1/120)")
ap.add_argument("--can-physx", default=None, help='캔 PhysX 설정 JSON, 예 {"pos_iters":32,"vel_iters":4,"ccd":true,"max_depen_vel":1.0}')
ap.add_argument("--background", action="store_true", help="배경 물체 켜기 (scene_objects_only=false 로 덮어씀)")
ap.add_argument("--gui", action="store_true", help="Isaac 창 띄우기 (뷰포트 = overview 카메라, 끝나면 창 닫을 때까지 유지)")
ap.add_argument("--grip", default="auto", choices=["auto", "1127", "1204"],
                help="정책 그리퍼 단위. auto = 정책 서버 meta.grip_convention (없으면 1127)")
ap.add_argument("--posture", default="auto", choices=["auto", "scene", "1204"],
                help="초기 자세. scene = scene.json 기준 에피소드(허리 −50°·머리 40°), 1204 = 1204 데이터 ep2~23 첫 프레임 "
                     "(양팔·허리·머리 전부, scene.json initial_pose_1204_rad). auto = 그리퍼 규약이 1204면 1204, 아니면 scene")
ap.add_argument("--can-friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"), help="캔 물리 재질 마찰. 미지정 = 재질 없음(0.5)")
ap.add_argument("--can-friction-combine", choices=["average", "min", "multiply", "max"], default=None, help="캔 마찰 합치기 (min 이면 캔 값 그대로)")
ap.add_argument("--init-pose", default=None, help="시작 자세 JSON (pose_rad, 예: sim_m1/config/initial_pose_test1204_ep1.json). --posture 위에 덮어씀")
ap.add_argument("--layout", default=None, help="고정 캔 배치 json (예: sim_m1/config/replay_layout_20261204.json, 2026-12-04 실측). 없으면 무작위 배치")
ap.add_argument("--sam", action="store_true",
                help="SAM 마스크 입력(트랙 B, 2026-12-11). act/sam_policy_server.py 서버 필요. "
                     "매 프레임 head 화면+state19 를 서버 마스커에 넣고, 마스크 화면으로 추론. ep{i}_policy.webm·ep{i}_sam.jsonl 저장")
ap.add_argument("--live-port", type=int, default=0,
                help="0 = 끔. N 이면 http://localhost:N 에 head | 정책 입력(SAM) 화면을 실시간 MJPEG 로 보여줌 (2026-12-11)")
ap.add_argument("--sam-flush", action="store_true",
                help="SAM 화면 모드(마스크↔원본)가 바뀌는 스텝에서 temporal ensembling 초기화: 이전 화면으로 만든 청크의 남은 예측을 버리고 "
                     "새 화면 청크만 평균 (2026-12-11). --sam, --query-every 1, --adaptive-window 0 에서만")
ap.add_argument("--flush-blend", type=int, default=5,
                help="--sam-flush 초기화 직후 이 스텝 수 동안 직전 실행 액션에서 새 앙상블 액션으로 선형 전환 (0 = 바로 교체)")
ap.add_argument("--latest-only", action="store_true",
                help="청크 평균(temporal ensembling) 없이 매 스텝 이번 추론 청크의 첫 액션만 실행 (2026-12-11). --query-every 1, --adaptive-window 0 에서만")
ap.add_argument("--sam-every", type=int, default=0,
                help="실물 조건 흉내 (2026-12-11): N 스텝마다만 이미지→(마스커)→추론 (3 = 10 fps). 0 = 끔(매 스텝). 제어는 매 스텝")
ap.add_argument("--infer-delay", type=int, default=0, help="--sam-every 와 함께: 청크를 이 스텝 수 뒤에야 사용 (SAM+추론 지연, 4 ≈ 133 ms)")
ap.add_argument("--chunk-mode", default="ensemble", choices=["ensemble", "latest", "recent"],
                help="--sam-every 와 함께: 청크 사용 방식 (act/chunk_sched.py)")
ap.add_argument("--xfade", type=int, default=3, help="latest: 새 청크로 바뀐 뒤 선형 전환 스텝")
ap.add_argument("--recent-n", type=int, default=3, help="recent: 평균할 최근 청크 수")
args, _ = ap.parse_known_args()
if args.sam_every:
    assert args.query_every == 1 and not args.adaptive_window and not args.sam_flush and not args.latest_only, \
        "--sam-every 는 --query-every/--adaptive-window/--sam-flush/--latest-only 없이"
if args.latest_only:
    assert args.query_every == 1 and not args.adaptive_window and not args.sam_flush, "--latest-only 는 --query-every 1, --adaptive-window 0, --sam-flush 없이"
if args.sam_flush:
    assert args.sam and args.query_every == 1 and not args.adaptive_window, "--sam-flush 는 --sam, --query-every 1, --adaptive-window 0 에서만"

LIVE = {"jpg": None}
if args.live_port:  # 실시간 보기: 최신 프레임만 MJPEG 로 내보냄 (OpenCV GUI 없는 빌드라 창 대신 브라우저)
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/stream":
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
                self.wfile.write(b"<html><body style='margin:0;background:#111'><img src='/stream' style='width:100%'></body></html>")
                return
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            last = None
            try:
                while True:
                    j = LIVE["jpg"]
                    if j is not None and j is not last:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                        last = j
                    _time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError):
                pass

    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", args.live_port), _H).serve_forever, daemon=True).start()
    print(f"LIVE http://localhost:{args.live_port}", flush=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui, "width": 1280 if args.gui else 640, "height": 720 if args.gui else 360})
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from multiprocessing.connection import Client  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from env import CFG, POLICY_JOINTS, ROOT, AliceCanEnv, initial_pose_1204  # noqa: E402
from placement import PlacementParams  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hgdagger.arbiter import AdaptiveWindowConfig, TemporalEnsembler  # noqa: E402
from act.chunk_sched import ChunkScheduler  # noqa: E402

if args.layout:  # 실측 고정 배치: env.reset 이 쓰는 배치 함수를 layout 캔으로 바꾼다 (replay_episode.py 와 같은 방식)
    import env as _E
    from placement import CanPose
    _lp = Path(args.layout); _lp = _lp if _lp.is_absolute() else ROOT.parent / _lp
    LAYOUT = json.loads(_lp.read_text())
    _poses = [CanPose(kind=c["kind"], variant=c["variant"], standing=c["standing"], x=c["x"], y=c["y"],
                      yaw=float(np.radians(c["yaw_deg"])), extra={"name": c["name"]}) for c in LAYOUT["cans"]]
    _E.sample = lambda *_a, **_k: _poses
    # 베이스·박스 실측값이 scene.json 과 같은지 확인 (다르면 경고만)
    _mb = LAYOUT.get("measured_base", {})
    if _mb and (list(_mb.get("corner_xy_m", CFG["robot"]["corner_xy"])) != list(CFG["robot"]["corner_xy"]) or _mb.get("yaw_deg", 90.0) != CFG["robot"]["yaw_deg"]):
        print("WARNING layout measured_base != scene.json robot", _mb, CFG["robot"]["corner_xy"], CFG["robot"]["yaw_deg"], flush=True)
    if "box_corner_xy_m" in LAYOUT and list(LAYOUT["box_corner_xy_m"]) != list(CFG["box"]["corner_xy"]):
        print("WARNING layout box != scene.json box", LAYOUT["box_corner_xy_m"], CFG["box"]["corner_xy"], flush=True)
    print("layout", _lp.name, [(c["name"], c["x"], c["y"], c["standing"]) for c in LAYOUT["cans"]], flush=True)

out_dir = Path(args.out) if args.out else ROOT / "results/act_runs" / time.strftime("%Y%m%d_%H%M%S")
out_dir.mkdir(parents=True, exist_ok=True)
conn = Client(args.socket, family="AF_UNIX")
conn.send(("meta",)); meta = conn.recv()
print("policy meta", meta, flush=True)
assert meta["joint_names"] == POLICY_JOINTS, (meta["joint_names"], POLICY_JOINTS)
assert abs(meta["fps"] - 30.0) < 1e-6
assert bool(meta.get("sam")) == args.sam, f"--sam={args.sam} 인데 서버 meta.sam={meta.get('sam')} (sam_policy_server.py ↔ policy_server.py 확인)"
S19 = ["l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r", "l_gripper",
       "r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper",
       "waist_y", "waist_upper_pitch", "waist_lower_pitch"]  # observation.state 순서 (SAM 마스커 입력)

if args.background:
    CFG["scene_objects_only"] = False
    # 배경 텍스처: fit1204 배치면 1204 영상으로 구운 판 (bake_background.py --set 1204)
    if args.placement == "fit1204":
        CFG["background_baked"] = "background_baked_1204.json"
    print("background", CFG.get("background_baked", "background_baked.json"), flush=True)
grip = meta.get("grip_convention", "1127") if args.grip == "auto" else args.grip
print("gripper convention", grip, flush=True)
posture = ("1204" if grip == "1204" else "scene") if args.posture == "auto" else args.posture
_D = np.pi / 180
Q_INIT = initial_pose_1204(grip) if posture == "1204" else None  # 1204 데이터 첫 프레임 전 관절 (scene.json)
if args.init_pose:  # 특정 녹화 첫 프레임 자세 (2026-12-09): --layout 배치와 같은 녹화에서 시작
    _ip = Path(args.init_pose); _ip = _ip if _ip.is_absolute() else ROOT.parent / _ip
    Q_INIT = dict(Q_INIT or {}); Q_INIT.update(json.loads(_ip.read_text())["pose_rad"])
print("posture", posture, Q_INIT, flush=True)
env = AliceCanEnv(app, placement=args.placement, control_hz=meta["fps"], physics_dt=args.physics_dt, grip=grip)
if args.can_physx:
    env.can_physx = json.loads(args.can_physx)
if args.can_friction:
    env.can_friction = tuple(args.can_friction); env.can_friction_combine = args.can_friction_combine
    print("can_friction", env.can_friction, env.can_friction_combine, flush=True)
print("physics_dt", env.dt, "can_physx", env.can_physx, flush=True)
env.stage.SetTimeCodesPerSecond(meta["fps"])
# PhysX 접촉 보고: 캔이 닿은 상대(로봇 충돌 형상·다른 캔·박스 등)와 임펄스를 제어 스텝마다 기록 (2026-12-03)
env.contact_report = True
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import PhysicsSchemaTools  # noqa: E402

CONTACT_T = [-1]; CONTACTS = []  # (step, can collider, other collider, impulse N·s)


def _on_contact(headers, data):
    if CONTACT_T[0] < 0:
        return
    for h in headers:
        c0 = str(PhysicsSchemaTools.intToSdfPath(h.collider0)); c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider1))
        if "/World/Cans/" in c0:
            can, other = c0, c1
        elif "/World/Cans/" in c1:
            can, other = c1, c0
        else:
            continue
        if other.startswith("/World/Table"):
            continue  # 테이블 바닥 접촉은 너무 많아 생략
        imp = sum(float(np.linalg.norm(np.asarray(data[k].impulse)))
                  for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data))
        CONTACTS.append((CONTACT_T[0], can, other, imp))


_contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(_on_contact)
# 주의: app.update() 1회는 1/30 s가 아니라 1/60 s (측정). env.step()이 타임라인 시간으로
# 1/fps 만큼 진행하도록 update 횟수를 맞춘다 → 정책 1 스텝 = 실물 1 프레임.


def add_overview_camera():
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from pxr import Gf, UsdGeom
    cam = RtxCamera("/World/OverviewCam")
    g = UsdGeom.Camera(env.stage.GetPrimAtPath("/World/OverviewCam"))
    x = UsdGeom.Xformable(g); x.ClearXformOpOrder()
    for nm in list(g.GetPrim().GetPropertyNames()):
        if nm.startswith("xformOp:"):
            g.GetPrim().RemoveProperty(nm)
    eye = np.array([1.55, -0.30, 0.85]); tgt = np.array([0.62, 0.28, 0.02])
    f = (tgt - eye) / np.linalg.norm(tgt - eye); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); u = np.cross(r, f)
    # USD 카메라: -Z 전방, +Y 위. 행 벡터 규약(행 = 기저, 마지막 행 = 위치)
    m = Gf.Matrix4d(*r, 0, *u, 0, *(-f), 0, *eye, 1)
    x.AddTransformOp().Set(m)
    g.CreateFocalLengthAttr(14.0); g.CreateHorizontalApertureAttr(20.955); g.CreateVerticalApertureAttr(11.787)
    g.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
    return cam


from isaacsim.sensors.experimental.rtx import CameraSensor  # noqa: E402

ov_cam = add_overview_camera()
# --gui 면 바깥 시점은 Isaac 창 뷰포트로 보므로 별도 렌더(센서)·녹화를 만들지 않는다 (2026-12-11, 속도)
ov_sensor = None if args.gui else CameraSensor(ov_cam, resolution=(360, 640), annotators=["rgb"])
from scipy.spatial.transform import Rotation  # noqa: E402

_eye = np.array([1.55, -0.30, 0.85]); _tgt = np.array([0.62, 0.28, 0.02])
_f = (_tgt - _eye) / np.linalg.norm(_tgt - _eye); _r = np.cross(_f, [0, 0, 1]); _r /= np.linalg.norm(_r); _u = np.cross(_r, _f)
_q = Rotation.from_matrix(np.c_[_r, _u, -_f]).as_quat()  # xyzw
if ov_sensor is not None:  # 센서가 xform op 을 translate/orient 로 다시 만든 경우만. --gui 면 add_overview_camera 의 transform op 그대로 (같은 위치·방향)
    ov_cam.set_world_poses(positions=_eye[None], orientations=np.array([[_q[3], _q[0], _q[1], _q[2]]]))
env.start()
if args.gui:  # 마우스 외력 (2026-12-11): Shift + 왼쪽 드래그. 기본 구성엔 omni.physx.ui 가 없어 안 됐음.
    # 장면 구성 전에 켜면 env._build 의 app.update 에서 크래시 → 장면·타임라인 시작 뒤에 켠다
    import carb.settings
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.physx.ui", True)
    _st = carb.settings.get_settings()
    _st.set_bool("/physics/mouseInteractionEnabled", True); _st.set_bool("/physics/mouseGrab", True)
    app.update()
    print("mouse interaction: Shift + 왼쪽 드래그 (omni.physx.ui)", flush=True)
    from omni.kit.viewport.utility import get_active_viewport
    get_active_viewport().camera_path = "/World/OverviewCam"
b = CFG["box"]
inner = (b["corner_xy"][0] + (b["outer_x"] - b["inner_x"]) / 2, b["corner_xy"][1] + (b["outer_y"] - b["inner_y"]) / 2)
inner = (inner[0], inner[1], inner[0] + b["inner_x"], inner[1] + b["inner_y"])


def state19(state9):
    """SAM 마스커용 19개 state. 팔·허리 = 시뮬 관절값, r_gripper = state9 의 실물 단위값, l_gripper = 열림(0.695, 정책 밖 고정)."""
    q = dict(zip(env.dof_names, env.robot.get_dof_positions().numpy()[0]))
    s = [float(q.get(n, 0.0)) for n in S19]
    s[S19.index("l_gripper")] = 0.695
    s[S19.index("r_gripper")] = float(state9[7])
    return np.array(s, np.float32)


def cans_in_box():
    P = env.can_world_poses()
    return int(sum((inner[0] < p[0] < inner[2]) and (inner[1] < p[1] < inner[3]) and (p[2] < b["height"]) for p in P)), P


results = []
for ep in range(args.episodes):
    params = PlacementParams(seed=args.seed + ep, n_standing=args.n_standing, n_normal=args.n_cans - args.n_crushed, n_crushed=args.n_crushed)
    rgb, state = env.reset(params, q_init=Q_INIT, settle_steps=30)
    T = int(args.seconds * meta["fps"]); C = meta["chunk"]
    all_actions = np.full((T, T + C, 9), np.nan, np.float32)
    # 영상: VP9 WebM (mp4v 는 브라우저·앱 미리보기에서 재생 안 됨, 이 PC 의 OpenCV 엔 H.264 인코더 없음)
    vw_head = cv2.VideoWriter(str(out_dir / f"ep{ep}_head.webm"), cv2.VideoWriter_fourcc(*"VP90"), meta["fps"], (640, 360))
    vw_ov = None if ov_sensor is None else cv2.VideoWriter(str(out_dir / f"ep{ep}_overview.webm"), cv2.VideoWriter_fourcc(*"VP90"), meta["fps"], (640, 360))
    lat = []; trace = []; chunk = None
    prev_masked = None; flush_at = None; a_flush = None; flushes = []  # --sam-flush 상태
    if args.sam:
        conn.send(("reset",)); conn.recv()
        vw_pol = cv2.VideoWriter(str(out_dir / f"ep{ep}_policy.webm"), cv2.VideoWriter_fourcc(*"VP90"), meta["fps"], (640, 360))
        sam_log = open(out_dir / f"ep{ep}_sam.jsonl", "w")
    sched = ChunkScheduler(C, args.chunk_mode, args.infer_delay, args.ensemble_k, args.xfade, args.recent_n) if args.sam_every else None
    a_last = None; n_hold = 0; masked = None
    ens =TemporalEnsembler(C, args.ensemble_k, AdaptiveWindowConfig(w_small=args.adaptive_window)) if args.adaptive_window else None
    # 프레임별 물리 기록 (캔 위치·자세, 오른 그리퍼 관절 7개) → ep{k}_physics.npz. 캔 점프 같은 사건 분석용 (2026-12-03)
    from isaacsim.core.experimental.prims import RigidPrim
    can_view = RigidPrim(list(env.cans))
    GI = [i for i, n in enumerate(env.dof_names) if n.startswith("r_new_")]
    can_pos, can_quat, grip_q = [], [], []
    CONTACTS.clear()
    for t in range(T):
        if rgb is None:
            rgb, state = env.step(state); continue
        if sched is not None:  # 실물 조건: N 스텝마다 이미지·추론, 지연 뒤 청크 사용, 제어는 매 스텝
            if t % args.sam_every == 0:
                if args.sam:
                    conn.send(("infer", rgb, state, state19(state))); _, chunk, dt, masked, info = conn.recv(); lat.append(dt)
                    sam_log.write(json.dumps(dict(info, step=t), default=float) + "\n")
                    if info.get("event"):
                        print(f"SAM t{t}: {info['event']}", flush=True)
                    sched.add(t, chunk, bool(info.get("masked")))
                    if args.live_port:
                        fr = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.cvtColor(masked, cv2.COLOR_RGB2BGR)])
                        cv2.putText(fr, f"sim head  ep{ep} t{t}  [{args.chunk_mode} every{args.sam_every} d{args.infer_delay}]", (8, 22), 0, 0.55, (0, 0, 255), 2)
                        cv2.putText(fr, f"policy input (SAM)  {info.get('phase')}", (648, 22), 0, 0.6, (0, 255, 255), 2)
                        if info.get("event"):
                            LIVE["ev"] = f"t{t}: {info['event']}"
                        cv2.putText(fr, LIVE.get("ev", "")[:70], (648, 350), 0, 0.5, (0, 255, 255), 1)
                        LIVE["jpg"] = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                else:
                    conn.send(("infer", rgb, state)); _, chunk, dt = conn.recv(); lat.append(dt)
                    sched.add(t, chunk)
            if args.sam and masked is not None:
                vw_pol.write(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))  # 마지막 정책 입력 화면 (이미지 사이에는 그대로)
            a = sched.action(t)
            if a is None:  # 첫 청크 도착 전: 지금 자세 유지
                a = a_last if a_last is not None else state.copy(); n_hold += 1
            a = np.asarray(a, np.float32); a_last = a
        else:
            if args.sam:  # 마스커는 모든 프레임에 순서대로
                if t % args.query_every == 0:
                    conn.send(("infer", rgb, state, state19(state))); _, chunk, dt, masked, info = conn.recv(); lat.append(dt)
                    all_actions[t, t:t + C] = chunk
                else:
                    conn.send(("mask", rgb, state19(state))); _, masked, info = conn.recv()
                vw_pol.write(cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
                if args.live_port:
                    fr = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.cvtColor(masked, cv2.COLOR_RGB2BGR)])
                    cv2.putText(fr, f"sim head  ep{ep} t{t}", (8, 22), 0, 0.6, (0, 0, 255), 2)
                    cv2.putText(fr, f"policy input (SAM)  {info.get('phase')}", (648, 22), 0, 0.6, (0, 255, 255), 2)
                    if info.get("event"):
                        LIVE["ev"] = f"t{t}: {info['event']}"
                    cv2.putText(fr, LIVE.get("ev", "")[:70], (648, 350), 0, 0.5, (0, 255, 255), 1)
                    LIVE["jpg"] = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                m_now = bool(info.get("masked"))
                if args.sam_flush and prev_masked is not None and m_now != prev_masked and trace:
                    all_actions[:t, t:] = np.nan  # 이전 화면 모드로 만든 청크의 남은 예측 버림 (이번 스텝 청크만 남음)
                    flush_at, a_flush = t, np.asarray(trace[-1]["action"], np.float32)
                    flushes.append(dict(step=t, to="mask" if m_now else "original"))
                    print(f"FLUSH t{t}: {'original→mask' if m_now else 'mask→original'}", flush=True)
                prev_masked = m_now
                sam_log.write(json.dumps(dict(info, step=t), default=float) + "\n")  # info["t"] = 마스커 프레임 수, step = 제어 스텝
                if info.get("event"):
                    print(f"SAM t{t}: {info['event']}", flush=True)
            elif t % args.query_every == 0:
                conn.send(("infer", rgb, state)); _, chunk, dt = conn.recv(); lat.append(dt)
                all_actions[t, t:t + C] = chunk
            if ens is not None:  # 적응 창: 같은 temporal ensembling, 파지·놓기 구간만 최근 묶음
                ens.t = t  # rgb 없는 스텝을 건너뛰어도 시각을 맞춤
                if t % args.query_every == 0:
                    ens.add(chunk)
                a = ens.current().astype(np.float32)
            elif args.latest_only:  # 평균 없이 가장 최신 청크의 첫 값
                a = chunk[0].astype(np.float32)
            elif args.query_every == 1:
                cand = all_actions[:t + 1, t]; cand = cand[~np.isnan(cand[:, 0])]
                w = np.exp(-args.ensemble_k * np.arange(len(cand))); w /= w.sum()
                a = (cand * w[:, None]).sum(0)
                if flush_at is not None and t - flush_at < args.flush_blend:  # 초기화 직후 튐 방지: 직전 액션 → 새 액션 선형 전환
                    wb = (args.flush_blend - (t - flush_at)) / (args.flush_blend + 1)
                    a = (wb * a_flush + (1 - wb) * a).astype(np.float32)
            else:
                a = chunk[t % args.query_every]
        CONTACT_T[0] = len(trace)  # 이 스텝 동안의 접촉 = physics 배열 같은 인덱스
        rgb, state = env.step(a)
        CONTACT_T[0] = -1
        trace.append(dict(t=t, state=state.tolist(), action=a.tolist(), ens_w=(ens.window if ens is not None else C)))
        cp, cq = can_view.get_world_poses()
        can_pos.append(cp.numpy().copy()); can_quat.append(cq.numpy().copy())
        grip_q.append(env.robot.get_dof_positions().numpy()[0, GI].copy())
        if rgb is not None:
            vw_head.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if args.live_port and not args.sam:  # 원본 RGB 정책: 정책 입력 = head 화면 그대로
                fr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(fr, f"sim head = policy input (RGB)  ep{ep} t{t}", (8, 22), 0, 0.6, (0, 0, 255), 2)
                LIVE["jpg"] = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        d, _ = ov_sensor.get_data("rgb") if ov_sensor is not None else (None, None)
        if d is not None:
            ov = cv2.cvtColor(np.asarray(d.numpy())[..., :3], cv2.COLOR_RGB2BGR)
            n_in, _ = cans_in_box() if t % 15 == 0 else (None, None)
            vw_ov.write(ov)
    vw_head.release()
    if vw_ov is not None:
        vw_ov.release()
    if args.sam:
        vw_pol.release(); sam_log.close()
    n_in, P = cans_in_box()
    r = dict(episode=ep, seed=params.seed, n_standing=params.n_standing, cans_in_box=n_in, total_cans=len(P),
             success_any=n_in > 0, final_can_xyz=np.round(P, 3).tolist(),
             initial_cans=[dict(kind=c.kind, standing=c.standing, x=round(c.x, 3), y=round(c.y, 3), yaw_deg=round(float(np.degrees(c.yaw)), 1)) for c in env.can_poses],
             policy_latency_ms=round(1000 * float(np.mean(lat)), 1) if lat else None,
             sam_flush=flushes if args.sam_flush else None,
             rt=dict(sam_every=args.sam_every, infer_delay=args.infer_delay, chunk_mode=args.chunk_mode, xfade=args.xfade,
                     recent_n=args.recent_n, hold_steps=n_hold) if args.sam_every else None)
    results.append(r); print(json.dumps(r), flush=True)
    np.save(out_dir / f"ep{ep}_ens_w.npy", np.array([x["ens_w"] for x in trace], np.int16))
    np.save(out_dir / f"ep{ep}_trace.npy", np.array([[*x["state"], *x["action"]] for x in trace], np.float32))
    np.savez(out_dir / f"ep{ep}_physics.npz", t=np.array([x["t"] for x in trace]), can_pos=np.array(can_pos),
             can_quat=np.array(can_quat), can_paths=np.array(list(env.cans)), grip_q=np.array(grip_q),
             grip_names=np.array([env.dof_names[i] for i in GI]),
             contacts=np.array(CONTACTS, dtype=object))
(out_dir / "result.json").write_text(json.dumps(dict(meta=meta, args=vars(args), episodes=results), indent=1, ensure_ascii=False))
conn.send(("close",))
print("saved", out_dir)
if args.gui:
    env.timeline.pause()
    while app.is_running():
        app.update()
app.close()
