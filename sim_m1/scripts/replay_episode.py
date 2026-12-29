"""실물 에피소드의 명령(action)을 시뮬에 그대로 재생하고, 같은 캔 배치에서 실물처럼 집고 놓는지 본다.

~/isaacsim/python.sh sim_m1/scripts/replay_episode.py [--layout sim_m1/config/replay_ep4_layout.json] [--frames N] [--no-video]
- 시작: 실물 state[0] 자세로 정지 출발. 매 프레임(1/30 s) action 전 관절(21개)을 env.q_hold 로 넣고
  env.step() → 실물 명령 경로(지연·AAM 필터·위치 한계, env.real_cmd_path) 그대로 적용.
- 캔: layout json 배치 (placement.sample 대신).
출력: sim_m1/results/replay/ep<k>_<시각>/ result.json, trace.npz, side.webm(실물 | 시뮬 head | 바깥 시점)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--layout", default="sim_m1/config/replay_ep4_layout.json")
ap.add_argument("--frames", type=int, default=None)
ap.add_argument("--placement", choices=["measured", "fitted", "fit1204"], default="measured",
                help="로봇 베이스. measured = 현장 실측(scene.json, 기본), fitted = 옛 영상 피팅(base_placement.json)")
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--head-video", action="store_true",
                help="sim head 화면만 head.mp4(BGR 640x360, 30fps)로 따로 저장 (SAM 마스커 입력 확인용, 2026-12-10)")
ap.add_argument("--background", action="store_true", help="배경 물체 켜기 (run_act_sim.py --background 와 같음)")
ap.add_argument("--base-yaw-delta", type=float, default=0.0,
                help="베이스 yaw 보정 [deg]. base 원점(base_footprint) 기준으로 돌린다 (측정 모서리 기준 아님). "
                     "2026-12-08 test1204 ep1 집기·놓기 5건 피팅 ~9 (rms 3.6 cm)")
ap.add_argument("--waist-offset", type=float, default=0.0,
                help="waist_y 보정 [deg]. 녹화 state·action 의 waist_y 에 더해서 넣는다 (시뮬 waist 0 = 실물 waist 0 + 이 값). "
                     "2026-12-08 test1204 ep1 집기·놓기 5건 FK 피팅값 8.66 (베이스 yaw 오차와 구분 안 됨)")
ap.add_argument("--settle", type=int, default=30)
ap.add_argument("--in-hand", action="store_true",
                help="집은 캔(picked_frame 있음)을 처음엔 치워 두고, 실물 닫힘 명령 시작 프레임에 시뮬 손가락 사이(패드 중점)에 놓는다. "
                     "접근 중 밀림을 빼고 파지·운반·놓기만 본다")
# ---- 물리 설정. 기본값 = 기존 sim_m1 값(2026-12-03 정책이 다루는 관절: SLAM Manager 값 비교 후 sim_m1 유지). None = 지정 안 함(자동). SLAM Manager 실측: sim_m1/results/slam_manager_physics_dump_20261203.json
ph = ap.add_argument_group("physics")
ph.add_argument("--physics-dt", type=float, default=1 / 120, help="물리 스텝 [s]. sim_m1 1/120 (SLAM Manager 1/100)")
ph.add_argument("--solver", choices=["TGS", "PGS"], default="TGS", help="PhysX 솔버. sim_m1 TGS (SLAM Manager PGS — 파지 약화, 2026-12-03 비교)")
ph.add_argument("--stabilization", choices=["on", "off"], default="off", help="sim_m1 off (SLAM Manager on)")
ph.add_argument("--scene-ccd", choices=["on", "off"], default="on", help="장면 CCD. sim_m1 on (SLAM Manager off)")
ph.add_argument("--broadphase", choices=["MBP", "GPU", "SAP"], default="GPU", help="sim_m1 GPU (SLAM Manager MBP)")
ph.add_argument("--gpu-dynamics", choices=["on", "off"], default="on", help="sim_m1 on (SLAM Manager off)")
ph.add_argument("--art-vel-iters", type=int, default=4, help="로봇 articulation velocity 반복. sim_m1 4 (SLAM Manager 1, position 은 32 공통)")
ph.add_argument("--can-physx", default=None, help='캔 강체 JSON: pos_iters, vel_iters, ccd, max_depen_vel, sleep. 예 {"max_depen_vel":1.0,"sleep":0}')
ph.add_argument("--can-mass", type=float, default=None, help="캔 질량 [kg]. 미지정 = scene.json (0.0158)")
ph.add_argument("--can-friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"), help="캔 물리 재질. 미지정 = 재질 없음(0.5/0.5)")
ph.add_argument("--can-friction-combine", choices=["average", "min", "multiply", "max"], default=None, help="캔 마찰 합치기 방식 (미지정 = PhysX 기본 average)")
ph.add_argument("--finger-contact-offset", type=float, default=None, help="오른 그리퍼(r_new_*) 충돌체 contactOffset [m]. SLAM Manager 0.0005")
ph.add_argument("--finger-rest-offset", type=float, default=None, help="오른 그리퍼 충돌체 restOffset [m]. SLAM Manager 0")
ph.add_argument("--grip-gains", type=float, nargs=3, default=None, metavar=("KP", "KD", "MAXF"),
                help="오른 그리퍼 crank 드라이브 덮어쓰기 (이 실행만, env.GRIP_GAINS 패치). 예 5000 150 1000")
ph.add_argument("--finger-friction", type=float, nargs=2, default=None, metavar=("STATIC", "DYNAMIC"),
                help="오른 그리퍼(r_new_*) 충돌체 물리 재질 (combine=min). 미지정 = 재질 없음(PhysX 기본 0.5/0.5)")
ph.add_argument("--tag", default="", help="결과 폴더 이름 꼬리표")
ap.add_argument("--gui", action="store_true", help="Isaac 창 띄우기 (뷰포트 = 바깥 시점 카메라, 끝나면 창 닫을 때까지 유지)")
args, _ = ap.parse_known_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui, "width": 1280 if args.gui else 640, "height": 720 if args.gui else 360})
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import env as E  # noqa: E402
from placement import CanPose  # noqa: E402

LAY = json.loads((ROOT.parent / args.layout if not Path(args.layout).is_absolute() else Path(args.layout)).read_text())
if LAY.get("table_size_y"):
    E.CFG["table"]["size_y"] = float(LAY["table_size_y"])
if args.background:
    E.CFG["scene_objects_only"] = False
    if args.placement == "fit1204":
        E.CFG["background_baked"] = "background_baked_1204.json"
    print("background", E.CFG.get("background_baked", "background_baked.json"), flush=True)
POSES = [CanPose(kind=c["kind"], variant=c["variant"], standing=c["standing"], x=c["x"], y=c["y"],
                 yaw=float(np.radians(c["yaw_deg"])), extra={"name": c["name"]}) for c in LAY["cans"]]
NAMES_CAN = [c["name"] for c in LAY["cans"]]
E.sample = lambda *_a, **_k: POSES  # env.reset 이 쓰는 배치 함수를 고정 배치로 바꿈

# layout 의 dataset/npz_prefix/grip 이 있으면 그것을 쓴다 (2026-12-08: pickplace_1204_test 19축, 그리퍼 1204 규약 0.7=열림 0=닫힘)
DS = Path.home() / "gyeongmun" / LAY.get("dataset", "data/lerobot_can_box_waist_head_20261127_grip")
GRIP = LAY.get("grip")  # None = 1127 규약 (열림 −0.70, 닫힘 −0.08)
GRIP_OPEN = -0.70 if GRIP in (None, "1127") else 0.70
ep = int(LAY["episode"])
# Isaac python 에 pandas/pyarrow 가 없어 parquet 을 미리 npz 로 뽑아 둔다:
#   .venv/bin/python -c "...np.savez('sim_m1/results/replay/ep4_real.npz', state=, action=, names=)"
_z = np.load(ROOT / f"results/replay/{LAY.get('npz_prefix', '')}ep{ep}_real.npz")
NAMES = [str(n) for n in _z["names"]]; S = _z["state"]; A = _z["action"]
if args.waist_offset:
    S = S.copy(); A = A.copy(); _wi = NAMES.index("waist_y")
    S[:, _wi] += np.radians(args.waist_offset); A[:, _wi] += np.radians(args.waist_offset)
T = len(A) if args.frames is None else min(args.frames, len(A))

if args.base_yaw_delta:
    from urdf_fk import rpy_to_R as _rpy
    _bp0 = E.base_pose

    def _bp(*a, **k):
        T = _bp0(*a, **k).copy(); T[:3, :3] = _rpy(0, 0, np.radians(args.base_yaw_delta)) @ T[:3, :3]; return T
    E.base_pose = _bp
if args.grip_gains:
    E.GRIP_GAINS = {k: tuple(args.grip_gains) for k in E.GRIP_GAINS}
    print("grip gains override:", E.GRIP_GAINS, flush=True)
env = E.AliceCanEnv(app, placement=args.placement, physics_dt=args.physics_dt, grip=GRIP); env.stage.SetTimeCodesPerSecond(30)
env.can_physx = json.loads(args.can_physx) if args.can_physx else None
env.can_mass = args.can_mass
env.can_friction = tuple(args.can_friction) if args.can_friction else None
env.can_friction_combine = args.can_friction_combine


def apply_physics(st):
    """장면·로봇·손가락 물리 설정을 timeline play 전에 USD 에 적용하고, 실제 값을 돌려준다."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    sc = st.GetPrimAtPath("/World/physicsScene"); px = PhysxSchema.PhysxSceneAPI(sc)
    if args.solver: px.CreateSolverTypeAttr(args.solver)
    if args.stabilization: px.CreateEnableStabilizationAttr(args.stabilization == "on")
    px.CreateEnableCCDAttr(args.scene_ccd == "on")
    if args.broadphase: px.CreateBroadphaseTypeAttr(args.broadphase)
    if args.gpu_dynamics: px.CreateEnableGPUDynamicsAttr(args.gpu_dynamics == "on")
    art = st.GetPrimAtPath("/World/robot/Geometry/base_footprint")
    PhysxSchema.PhysxArticulationAPI(art).CreateSolverVelocityIterationCountAttr(int(args.art_vel_iters))
    n_f = 0
    fmat = None
    if args.finger_friction:
        from pxr import UsdShade
        fmat = UsdShade.Material.Define(st, "/World/Looks/finger_physics")
        fm = UsdPhysics.MaterialAPI.Apply(fmat.GetPrim())
        fm.CreateStaticFrictionAttr(float(args.finger_friction[0])); fm.CreateDynamicFrictionAttr(float(args.finger_friction[1]))
        fm.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(fmat.GetPrim()).CreateFrictionCombineModeAttr().Set("min")
    if fmat is not None or args.finger_contact_offset is not None or args.finger_rest_offset is not None:
        # 그리퍼 충돌체 19개 중 16개가 instance proxy 라 직접 못 고친다 → 오른 그리퍼(r_new_*) instance 만 해제
        for p in list(Usd.PrimRange(st.GetPrimAtPath("/World/robot"))):
            if "/r_new_" in str(p.GetPath()) and p.IsInstance():
                p.SetInstanceable(False)
        for p in Usd.PrimRange(st.GetPrimAtPath("/World/robot")):
            if "/r_new_" in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI):
                c = PhysxSchema.PhysxCollisionAPI.Apply(p)
                if args.finger_contact_offset is not None: c.CreateContactOffsetAttr(float(args.finger_contact_offset))
                if args.finger_rest_offset is not None: c.CreateRestOffsetAttr(float(args.finger_rest_offset))
                if fmat is not None:
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(fmat, UsdShade.Tokens.strongerThanDescendants, "physics")
                n_f += 1
    a = lambda attr: (attr.Get() if attr and attr.HasValue() else None)  # noqa: E731
    return dict(placement=args.placement, base_xyz=[round(float(v), 4) for v in env.Tb[:3, 3]], physics_dt=env.dt, timeStepsPerSecond=a(px.GetTimeStepsPerSecondAttr()),
                solverType=a(px.GetSolverTypeAttr()), solverType_authored=bool(px.GetSolverTypeAttr().HasAuthoredValue()),
                enableStabilization=a(px.GetEnableStabilizationAttr()), enableCCD=a(px.GetEnableCCDAttr()),
                broadphaseType=a(px.GetBroadphaseTypeAttr()), enableGPUDynamics=a(px.GetEnableGPUDynamicsAttr()),
                gpu_dynamics_authored=bool(px.GetEnableGPUDynamicsAttr().HasAuthoredValue()),
                art_pos_iters=a(PhysxSchema.PhysxArticulationAPI(art).GetSolverPositionIterationCountAttr()),
                art_vel_iters=a(PhysxSchema.PhysxArticulationAPI(art).GetSolverVelocityIterationCountAttr()),
                finger_collision_prims=n_f, finger_contact_offset=args.finger_contact_offset, finger_rest_offset=args.finger_rest_offset,
                finger_friction=args.finger_friction,
                can_physx=env.can_physx, can_mass=env.can_mass if env.can_mass is not None else E.CFG["can"]["mass"],
                can_friction=env.can_friction, can_friction_combine=env.can_friction_combine)


PHYS = apply_physics(env.stage)
print("PHYSICS", json.dumps(PHYS), flush=True)
# 바깥 시점 카메라 (run_act_sim.py 와 같은 위치)
from pxr import Gf, UsdGeom  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402

ov_cam = RtxCamera("/World/OverviewCam")
g = UsdGeom.Camera(env.stage.GetPrimAtPath("/World/OverviewCam"))
g.CreateFocalLengthAttr(14.0); g.CreateHorizontalApertureAttr(20.955); g.CreateVerticalApertureAttr(11.787)
g.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
_eye = np.array([1.45, -0.25, 0.95]); _tgt = np.array([0.70, 0.35, 0.02])
_f = (_tgt - _eye) / np.linalg.norm(_tgt - _eye); _r = np.cross(_f, [0, 0, 1]); _r /= np.linalg.norm(_r); _u = np.cross(_r, _f)
_q = Rotation.from_matrix(np.c_[_r, _u, -_f]).as_quat()
ov_cam.set_world_poses(positions=_eye[None], orientations=np.array([[_q[3], _q[0], _q[1], _q[2]]]))
ov_sensor = CameraSensor(ov_cam, resolution=(360, 640), annotators=["rgb"]) if not args.no_video else None
env.start()
if args.gui:  # 뷰포트를 바깥 시점 카메라로 (마우스로 돌려 볼 수 있음)
    from omni.kit.viewport.utility import get_active_viewport
    get_active_viewport().camera_path = "/World/OverviewCam"

q0 = {n: float(v) for n, v in zip(NAMES, S[0]) if n != "l_gripper"}
env.reset(None, q_init=q0, settle_steps=args.settle)
cans = RigidPrim(list(env.cans))
cp0 = cans.get_world_poses()[0].numpy().copy()
print("CANS after settle", dict(zip(NAMES_CAN, np.round(cp0, 3).tolist())), flush=True)

# ---- in-hand 모드: 손가락(et 메쉬) 중심을 링크 좌표로 미리 계산
import re  # noqa: E402

from scipy.spatial.transform import Rotation as Rot  # noqa: E402
from urdf_fk import rpy_to_R  # noqa: E402


def _stl(path):
    b = path.read_bytes()
    if b[:5] == b"solid" and b"facet" in b[:300]:
        return np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", b), float)
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    d = np.frombuffer(b[84:84 + n * 50], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return d["v"].reshape(-1, 3).astype(float)


_URDF = (ROOT / "robot/alice_m1_both_crgp_v1.urdf")
_txt = _URDF.read_text()


def _et_centroid(link):
    m = re.search(r'<link name="%s">.*?<visual name="et_\d+">\s*<origin xyz="([^"]+)" rpy="([^"]+)"\s*/>\s*<geometry>\s*<mesh filename="([^"]+)"' % link, _txt, re.S)
    V = _stl(_URDF.parent / m.group(3)); V = V / 1000 if np.abs(V).max() > 5 else V
    R = rpy_to_R(*map(float, m.group(2).split())); return R @ V.mean(0) + np.array(list(map(float, m.group(1).split())))


PAD_C = {lk: _et_centroid(lk) for lk in ("r_new_left_jaw", "r_new_right_jaw")}


def pads_now():
    q = dict(zip(env.dof_names, env.robot.get_dof_positions().numpy()[0]))
    P = [env.fk.link_pose(lk, q, env.Tb) @ np.r_[c, 1] for lk, c in PAD_C.items()]
    return P[0][:3], P[1][:3]


gi_all = NAMES.index("r_gripper")
INHAND = {}  # can index -> 놓을 프레임
if args.in_hand:
    _o = A[:, gi_all] * np.sign(GRIP_OPEN)  # 열림 방향이 + 가 되게
    rising = [t for t in range(1, len(A)) if _o[t - 1] >= 0.65 > _o[t]]  # 닫기 시작 프레임
    for i, c in enumerate(LAY["cans"]):
        if c.get("picked_frame") is not None:
            INHAND[i] = min(rising, key=lambda t: abs(t - c["picked_frame"]))
    print("IN-HAND place frames", {NAMES_CAN[i]: t for i, t in INHAND.items()}, flush=True)
PARK = {i: np.array([30.0 + 2 * i, 30.0, 0.1]) for i in INHAND}
place_z = {}


def park():
    if not PARK:
        return
    p, q = cans.get_world_poses(); p = p.numpy().copy(); q = q.numpy().copy()
    for i, xyz in PARK.items():
        p[i] = xyz; q[i] = [1, 0, 0, 0]
    cans.set_world_poses(p, q); cans.set_velocities(np.zeros((len(p), 3)), np.zeros((len(p), 3)))


def place_in_hand(i):
    pl, pr = pads_now(); mid = (pl + pr) / 2; cdir = (pr - pl) / np.linalg.norm(pr - pl)
    c = LAY["cans"][i]; R = E.CFG["can"]["body_d"] / 2; Hc = E.CFG["can"]["height"]
    gx, gy = c.get("grasp_xy", mid[:2])  # layout 의 grasp_xy (그리퍼 메쉬 간격으로 찾은 값) 우선
    if c["standing"]:  # 테이블 위에 똑바로 세움
        ax = np.array([0, 0, 1.0]); xyz = np.array([gx, gy, Hc / 2 + 0.002])
    else:  # 테이블 위에 눕힘 (layout yaw)
        yaw = np.radians(c["yaw_deg"]); ax = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        xyz = np.array([gx, gy, R + 0.004])
    # 캔 로컬 +z(축) → ax
    rot, _ = Rot.align_vectors([ax], [[0, 0, 1.0]]); x, y, z_, w = rot.as_quat()
    PARK.pop(i)
    p, q = cans.get_world_poses(); p = p.numpy().copy(); q = q.numpy().copy()
    p[i] = xyz; q[i] = [w, x, y, z_]
    cans.set_world_poses(p, q); cans.set_velocities(np.zeros((len(p), 3)), np.zeros((len(p), 3)))
    place_z[i] = float(xyz[2])
    print(f"PLACE {NAMES_CAN[i]} t={t} can={np.round(xyz, 3).tolist()} pad_mid={np.round(mid, 3).tolist()} "
          f"pad_gap={np.linalg.norm(pr - pl):.3f} close_dir={np.round(cdir, 2).tolist()}", flush=True)


park()
out = ROOT / "results/replay" / f"{LAY.get('npz_prefix', '')}ep{ep}{'_inhand' if args.in_hand else ''}{'_' + args.tag if args.tag else ''}_{time.strftime('%Y%m%d_%H%M%S')}"; out.mkdir(parents=True, exist_ok=True)
PI = [NAMES.index(j) for j in E.POLICY_JOINTS]
vw = None
hw = cv2.VideoWriter(str(out / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360)) if args.head_video else None
if not args.no_video:
    vw = cv2.VideoWriter(str(out / "side.webm"), cv2.VideoWriter_fourcc(*"VP90"), 30, (640 * 3, 360))
    cap = cv2.VideoCapture(str(DS / f"videos/chunk-000/observation.images.left_view/episode_{ep:06d}.mp4"))
b = E.CFG["box"]
inner = (b["corner_xy"][0] + (b["outer_x"] - b["inner_x"]) / 2, b["corner_xy"][1] + (b["outer_y"] - b["inner_y"]) / 2)
inner = (inner[0], inner[1], inner[0] + b["inner_x"], inner[1] + b["inner_y"])

sim_state, can_pos, can_quat = [], [], []
t0 = time.time()
stopped_at = None
for t in range(T):
    if args.gui:  # 창에서 일시정지(⏸)하면 이어질 때까지 기다리고, 정지(■)·창 닫기면 여기서 끝낸다
        while app.is_running() and env.timeline.is_playing() is False and not env.timeline.is_stopped():
            app.update()
        if not app.is_running() or env.timeline.is_stopped():
            stopped_at = t
            print(f"GUI: f{t} 에서 타임라인 정지/창 닫힘 → 재생 중단 (정지하면 물리 상태가 초기화되어 이어갈 수 없음)", flush=True)
            break
    q = {n: float(v) for n, v in zip(NAMES, A[t]) if n != "l_gripper"}
    env.q_hold = q
    for i, tp in INHAND.items():
        if t == tp and i in PARK:
            place_in_hand(i)
    park()
    try:
        rgb, st = env.step(A[t, PI].astype(np.float32))
    except AssertionError:  # 스텝 도중 창에서 정지(■)·창 닫기 → 물리 텐서 무효
        if not args.gui:
            raise
        stopped_at = t
        print(f"GUI: f{t} 스텝 도중 타임라인 정지/창 닫힘 → 재생 중단", flush=True)
        break
    sim_state.append(st)
    if hw is not None:
        hw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb is not None else np.zeros((360, 640, 3), np.uint8))
    p, qq = cans.get_world_poses(); can_pos.append(p.numpy().copy()); can_quat.append(qq.numpy().copy())
    if vw is not None:
        ok, real = cap.read()
        real = real if ok else np.zeros((360, 640, 3), np.uint8)
        head = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb is not None else np.zeros_like(real)
        d, _ = ov_sensor.get_data("rgb")
        ov = cv2.cvtColor(np.asarray(d.numpy())[..., :3], cv2.COLOR_RGB2BGR) if d is not None else np.zeros_like(real)
        fr = np.hstack([real, head, ov]).copy()
        for x, txt in ((0, "real"), (640, "sim head"), (1280, "sim overview")):
            cv2.putText(fr, f"{txt}  f{t}", (x + 8, 22), 0, 0.6, (0, 0, 255), 2)
        gr, gs = S[t, NAMES.index("r_gripper")], st[7]
        cv2.putText(fr, f"grip real {gr:+.3f} sim {gs:+.3f}", (648, 350), 0, 0.5, (0, 255, 255), 1)
        vw.write(fr)
    if t % 100 == 0:
        print(f"t={t}/{T} {time.time() - t0:.0f}s", flush=True)
if vw is not None:
    vw.release()
if hw is not None:
    hw.release()

T = len(sim_state)  # 중단됐으면 실제 재생한 프레임 수
SS = np.array(sim_state); RS = S[:T, PI]; CP = np.array(can_pos)
err = SS - RS
names9 = E.POLICY_JOINTS
# 집기 판정: 캔이 처음보다 3 cm 이상 들린 프레임 구간
lift = {}
for i, nm in enumerate(NAMES_CAN):
    z0 = place_z.get(i, cp0[i, 2]) if i in INHAND else cp0[i, 2]
    up = np.flatnonzero((CP[:, i, 2] > z0 + 0.03) & (CP[:, i, 2] < 5)) if i not in INHAND else \
        np.flatnonzero((CP[:, i, 2] > z0 + 0.03) & (np.abs(CP[:, i, 0]) < 5) & (np.arange(len(CP)) >= INHAND[i]))
    lift[nm] = None if len(up) == 0 else [int(up[0]), int(up[-1])]
final_in_box = {nm: bool(inner[0] < p[0] < inner[2] and inner[1] < p[1] < inner[3] and p[2] < b["height"])
                for nm, p in zip(NAMES_CAN, CP[-1])}
moved = {nm: round(float(np.linalg.norm(CP[-1, i, :2] - cp0[i, :2])), 3) for i, nm in enumerate(NAMES_CAN)}
# 실물 그리퍼 파지 구간 (열림값의 절반보다 닫힌 쪽 = 닫힘)
gi = names9.index("r_gripper")
_closed = lambda g: g * np.sign(GRIP_OPEN) < 0.39
res = dict(
    episode=ep, frames=T, layout=args.layout, physics=PHYS, args=vars(args), table_size_y=E.CFG["table"]["size_y"],
    joint_err_rad={n: dict(rmse=round(float(np.sqrt((err[:, i] ** 2).mean())), 4), max=round(float(np.abs(err[:, i]).max()), 4))
                   for i, n in enumerate(names9)},
    gripper_closed_state={"real_mean": round(float(RS[_closed(RS[:, gi]), gi].mean()), 4),
                          "sim_mean": round(float(SS[_closed(SS[:, gi]), gi].mean()), 4) if _closed(SS[:, gi]).any() else None},
    can_initial_after_settle=dict(zip(NAMES_CAN, np.round(cp0, 3).tolist())),
    can_final=dict(zip(NAMES_CAN, np.round(CP[-1], 3).tolist())),
    stopped_at=stopped_at,
    in_hand_place_frames={NAMES_CAN[i]: t for i, t in INHAND.items()},
    can_lifted_frames=lift, can_final_in_box=final_in_box, can_xy_moved_m=moved,
    picked_in_real=[c["name"] for c in LAY["cans"] if c.get("picked_frame") is not None],
    n_in_box=int(sum(final_in_box.values())), wall_s=round(time.time() - t0, 1))
(out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
np.savez(out / "trace.npz", sim_state=SS, real_state=RS, real_action=A[:T, PI], can_pos=CP, can_quat=np.array(can_quat),
         can_names=np.array(NAMES_CAN), joint_names=np.array(names9))
print(json.dumps(res, ensure_ascii=False), flush=True)
print("saved", out, flush=True)
if args.gui and app.is_running():
    print("GUI: 재생 끝. 창을 닫으면 종료", flush=True)
    if env.timeline.is_playing():
        env.timeline.pause()
    while app.is_running():
        app.update()
app.close()
