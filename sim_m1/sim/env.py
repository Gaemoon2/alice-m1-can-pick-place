"""ALICE M1 캔 pick&place 시뮬 환경 (Isaac Sim 6.0 standalone).

반드시 ~/isaacsim/python.sh 로 실행하는 스크립트 안에서 SimulationApp 생성 후 import 한다.
좌표: 원점 = 테이블 상판 앞-왼쪽 모서리, +x 오른쪽, +y 안쪽, +z 위 (m).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "tools")]

import assets_gen as AG  # noqa: E402
from placement import CanPose, PlacementParams, sample  # noqa: E402
from project_overlay import base_pose  # noqa: E402
from urdf_fk import Robot as FK  # noqa: E402

CFG = json.loads((ROOT / "config/scene.json").read_text())
FIT = json.loads((ROOT / "config/base_placement.json").read_text())  # fit_base_multi.py 생성
FIT_1204 = json.loads((ROOT / "config/base_placement_1204.json").read_text())  # fit_base_1204.py, 1204 녹화 날 배치
# 2026-12-08: 양팔 CRGP_v1 (실물 1204 이후 왼팔도 초록 새 그리퍼). 오른팔만 = alice_m1_left_old_right_crgp_v1
ROBOT_USD = ROOT / "robot/usd/alice_m1_both_crgp_v1/alice_m1_both_crgp_v1.usda"
TEX = ROOT / "assets/textures"

# 정책 9차원 관절 순서 (학습과 동일)
POLICY_JOINTS = ["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper", "waist_y"]
# cococo 2026-12-02판 그리퍼 (robot/source/cococo_urdf_20261202, 2026-12-03 교체):
# URDF 의 구동 관절은 input_bevel_joint(모터 → 1:1 베벨기어)이고 나머지 6개가 그것을 <mimic> 한다.
# 시뮬 구동(leader)은 left_crank_joint 로 둔다 (2026-12-03, 옛 v2 와 같은 방식):
#   input_bevel 을 구동하면 캔 접촉 반발에 PhysX mimic 구속이 0.1~0.14 rad 밀려서(diag_close.py)
#   모터 각이 목표(-0.08)까지 가버리고 상태값에 파지가 안 나타났다. crank 를 구동하면 반발이 상태값에 바로 보인다.
#   1:1 이라 각도 의미는 같다 (left_crank = input_bevel). input_bevel 은 mimic 종속(보이는 기어 회전용).
# 부호 = left_crank 기준 배율 (URDF multiplier 를 left_crank(+1) 로 나눈 값).
GRIP_LEADER = "left_crank_joint"
GRIP_FOLLOW = {"input_bevel_joint": 1,
               "left_crank_joint": 1, "left_guide_joint": 1, "left_jaw_joint": -1,
               "right_crank_joint": -1, "right_guide_joint": -1, "right_jaw_joint": 1}
GRIP_LIMIT = (-0.175894282016, 0.930260491313)  # left_crank(= input_bevel) 한계 (손가락 면 간격 34.0 ~ 112.1 mm)
# cococo 그리퍼 = 실물처럼 모터 1개: crank 만 PD 구동, 종속 5개는 PhysX mimic 구속(드라이브 0).
# 게인은 실물 ROS 응답(ep10/11/13) 재생 맞춤 결과: 1차 지연 τ = kd/kp ≈ 0.27 s
# (results/grip_sysid, nMAE 0.025 — kd/kp 비만 맞으면 kp 크기와 무관).
# kp 크기는 캔 파지 정지각으로 결정: kp 20 → -0.237, kp 500 → -0.107 (실물 캔 쥔 상태 -0.105).
# 주의: 시뮬 캔은 강체라 이 일치는 패드 관입으로 얻은 것 (실물 파지력 재현 아님). grasp_test.py 참고.
GRIP_KP, GRIP_KD, GRIP_MAX_F = 500.0, 135.0, 100.0
# 1204 규약(2026-12-08, CRGP_v1): 1204 녹화의 그리퍼 action 은 AAM 필터 뒤 q_d 라 실물 state 가 약 1 프레임 늦게 그대로 따라간다.
# 1204 ep2·10·15 재생 (tools/grip_sysid/replay_1204.py, results/grip_sysid/out_1204_crgp.json): 캔 안 닿은 구간 RMSE
#   kd 135 → 0.066 rad (시뮬 6 프레임 늦음) / kd 15 → 0.006 rad (지연 0). kd/kp = 0.03 s 가 최적 (kp 2000·kd 60 도 같음).
# kp 는 500 유지 (캔 쥐는 힘·정지각을 1127 맞춤과 같게). 1127 규약 정책(필터 전 VR 명령)은 기존 게인 그대로.
# 2026-12-11: 1204 규약 그리퍼 kp 10, kd 1 로 변경 (kd 3 거쳐서) (이전 500·15, 위 sysid 근거). 최대 힘 100 유지
GRIP_GAINS = {"1127": (GRIP_KP, GRIP_KD, GRIP_MAX_F), "1204": (10.0, 1.0, 100.0)}

# 팔·허리·머리 위치 드라이브 = 라이브 Isaac(SLAM Manager, position 모드) 로봇 USD 값
#.
# USD 는 deg 단위 (kp Nm/deg, kd Nm·s/deg) — Articulation API 는 rad 단위라 ×180/π 로 변환해 적용.
# 이 값은 실물 측정값이 아니라 URDF→USD 임포터가 만든 값 (전 관절 kd/kp = 0.0004 s).
ISAAC_USD_DRIVE_DEG = {  # name: (kp [Nm/deg], kd [Nm·s/deg])
    "waist_lower_pitch": (5789.115, 2.315646), "waist_upper_pitch": (6979.503, 2.791801),
    "waist_y": (2593.881, 1.037552), "head_y": (38.32070, 0.01532828), "head_p": (15.83739, 0.006334955),
    "l_sh_p": (920.0530, 0.3680212), "l_sh_r": (601.2492, 0.2404997), "l_sh_y": (583.7802, 0.2335121),
    "l_el_p": (517.1669, 0.2068668), "l_wr_y": (121.6989, 0.04867957), "l_wr_p": (8.192955, 0.003277182),
    "l_wr_r": (7.462414, 0.002984965),
    "r_sh_p": (920.1906, 0.3680762), "r_sh_r": (601.3777, 0.2405511), "r_sh_y": (583.9091, 0.2335636),
    "r_el_p": (517.2957, 0.2069183), "r_wr_y": (121.7752, 0.04871010), "r_wr_p": (8.197803, 0.003279121),
    "r_wr_r": (7.466364, 0.002986546),
}
# 최대 토크: USD 는 전부 1000 Nm. 라이브 Isaac position 모드는 init 때 framework json torque_max 로 팔을 캡
# (alice_m1_profile.yaml 주석, alice_m1_upper_sim.json: sh_p/sh_r 120, sh_y/el_p 60, wr_* 36). 허리·머리는 1000.
ISAAC_TORQUE_MAX = {"sh_p": 120.0, "sh_r": 120.0, "sh_y": 60.0, "el_p": 60.0, "wr_y": 36.0, "wr_p": 36.0, "wr_r": 36.0}

# ---- 실물 명령 경로 재현 (정책 action = VR 목표 /aeirobot/teleop/unity_to_robot, 필터 이전 값) ----
# 실물: action → (전달 지연) → AAM OneEuro 필터 → framework csp 위치 한계 클램프 → 모터.
# 1) 지연: 처음엔 ep10·11·13 적합값 5 프레임(0.17 s) → 17 ep 재생 비교로 6 프레임(0.20 s)으로 수정. 설정 근거 없음 — 경로 누적 지연으로 추정.
CMD_DELAY_FRAMES = int(__import__("os").environ.get("SIM_CMD_DELAY", 6))  # 6 (0.20 s): 17 ep 재생 비교에서 5·7보다 오차 최소 (2026-12-03). 환경변수로 덮어쓰기 가능
# 2) AAM OneEuro (alice_parameters/config/alice_m1/common/joint_command_one_euro_param.yaml):
#    beta=0 → 1차 저역통과, τ = 1/(2π·min_cutoff). 팔 0.6 Hz(τ 0.265 s), 허리·머리 0.8 Hz(τ 0.199 s).
CMD_CUTOFF_HZ = {**{f"{s}_{j}": 0.6 for s in "lr" for j in ("sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r")},
                 **{j: 0.8 for j in ("head_p", "head_y", "waist_y", "waist_upper_pitch", "waist_lower_pitch")}}
# 3) 위치 한계: aeirobot_framework/config/json/robots/alice_m1_revo2_csp.json csp_params (rad).
#    wr_r 만 예외 (json 값이 녹화와 안 맞음, 출처 미확인 → 녹화 관측값 사용):
#      r_wr_r: json [-0.262, 0.785] / 녹화 state 하한 -0.135 에서 잘림, 상한은 0.812 까지 감 → (-0.135, 제한 없음)
#      l_wr_r: json [-0.785, 0.262] / 녹화 state 상한 +0.132 에서 잘림, 하한은 -1.268 까지 감 → (제한 없음, 0.132)
CMD_POS_LIMIT = {
    "l_sh_p": (-1.92, 0.873), "l_sh_r": (-0.175, 3.142), "l_sh_y": (-1.222, 1.222), "l_el_p": (-1.396, 0.0),
    "l_wr_y": (-1.309, 1.309), "l_wr_p": (-0.611, 0.611), "l_wr_r": (-3.142, 0.132),
    "r_sh_p": (-1.92, 0.873), "r_sh_r": (-3.142, 0.175), "r_sh_y": (-1.222, 1.222), "r_el_p": (-1.396, 0.0),
    "r_wr_y": (-1.309, 1.309), "r_wr_p": (-0.611, 0.611), "r_wr_r": (-0.135, 3.142),
    "head_y": (-0.785, 0.785), "head_p": (-0.873, 0.873), "waist_y": (-0.785, 0.785),
    "waist_upper_pitch": (-1.484, 0.0), "waist_lower_pitch": (-1.484, 0.0),
}
# 그리퍼(r_gripper)는 대상 아님 — 응답은 crank PD(GRIP_KP/KD)로 따로 맞춤.

# ---- 마스크 안 물체 겉모습 (실물 head 카메라 색에 맞춤, 2026-12-03) ----
# 실물 ep10·11·13 첫 프레임(SAM2 마스크) vs 같은 자세 시뮬(semantic 마스크)의 물체별 RGB 중앙값을
# 선형광 비율로 반복 보정한 값 (sim_m1/tools/color_match/tune.py, results/color_match/).
# 상자 노랑은 diffuse 1.0 에서 R 채널이 모자라 약한 발광으로 보충.
APPEARANCE = {
    "/World/Looks/yellow/PBR": {"diffuseColor": (1.0, 0.667, 0.001), "emissiveColor": (0.12, 0.03, 0.0)},
    # 파랑이 높은 건 노란 상자 반사광 상쇄용 (중립색 (0.06,0.05,0.05)은 갈색 (31,19,7)로 뜸). 윗면 모서리만 약간 푸르게 보임
    "/World/Looks/foam/PBR": {"diffuseColor": (0.054, 0.062, 0.1676)},
    "/World/Looks/alu/PBR": {"diffuseColor": (0.5904, 0.6031, 0.6282)},  # 2026-12-10부터 캔은 /World/Looks/can(유광, scene.json can_look) 사용 → 이 값은 캔에 안 쓰임
    "/World/Looks/wood/tex": {"scale": (0.8045, 0.7835, 0.7686, 1.0)},
}
# 로봇 USD 재질 (payloads/materials.usda) — 파일은 그대로, 실행 시 레이어 메모리에서만 바꿈
ROBOT_APPEARANCE = {
    "/Materials/r_new_PLA_Green": {"diffuseColor": (0.0205, 0.1079, 0.0963)},  # 실물 손가락: 어두운 청록
    "/Materials/l_new_PLA_Green": {"diffuseColor": (0.0205, 0.1079, 0.0963)},  # 양팔 모델: 임포터가 같은 색 재질을 하나(l_new_)로 합침
    "/Materials/gripper_black": {"diffuseColor": (0.0046, 0.0046, 0.0049)},
}


# 정책 r_gripper 단위별 실물 → 시뮬 crank 변환 (crank = a*g + b)
#   1127: _grip 데이터, revert:true, 열림 −0.70 ~ 닫힘 −0.08 → 부호 반전 (기존 기본값)
#   1204: pickplace_1204 데이터, revert:false, 열림 +0.70 ~ 닫힘 0.0 → 반전 없음
GRIP_MAPS = {"1127": {"a": -1.0, "b": 0.0}, "1204": {"a": 1.0, "b": 0.0}}


def _grip_map(cfg, grip):
    return GRIP_MAPS[grip] if grip is not None else cfg.get("gripper_map", GRIP_MAPS["1127"])


def real_grip_to_crank(g_real: float, cfg=CFG, grip: str | None = None) -> float:
    """실물 r_gripper(rad) → 시뮬 crank(rad). grip=None 이면 scene.json gripper_map, 없으면 1127 규약."""
    m = _grip_map(cfg, grip)
    return float(np.clip(m["a"] * g_real + m["b"], *GRIP_LIMIT))


def initial_pose_1204(grip: str | None = "1204") -> dict:
    """1204 학습 데이터(ep2~23) 첫 프레임 중앙값 초기 자세 (scene.json robot.initial_pose_1204_rad, 2026-12-08).
    팔 양쪽·허리 3축·머리 전부. grip 이 "1204" 면 오른 그리퍼 시작값(0.695=열림)도 넣는다 (다른 규약이면 env 기본 열림)."""
    r = CFG["robot"]
    q = dict(r["initial_pose_1204_rad"])
    if grip == "1204" and "initial_r_gripper_1204" in r:
        q["r_gripper"] = r["initial_r_gripper_1204"]
        q["l_gripper"] = r.get("initial_l_gripper_1204", r["initial_r_gripper_1204"])
    return q


def crank_to_real_grip(q: float, cfg=CFG, grip: str | None = None) -> float:
    m = _grip_map(cfg, grip)
    return float((q - m["b"]) / m["a"])


# ---------------------------------------------------------------- USD 헬퍼 (pxr)
def _mat(stage, path, color, rough=0.6, metal=0.0, tex: Path | None = None, emissive_tex: Path | None = None, opacity=1.0):
    from pxr import Sdf, UsdShade
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/PBR"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if opacity < 1:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    t = tex or emissive_tex
    if t is not None:
        rd = UsdShade.Shader.Define(stage, path + "/st"); rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, path + "/tex"); tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(t))
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat"); tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        out = tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        if emissive_tex is not None:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0, 0, 0))
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(color))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def _bind(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _mesh(stage, path, V, F, uv=None, mat=None, double=True):
    from pxr import Sdf, UsdGeom, Vt
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(V, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(F, np.int32).ravel().tolist()))
    m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(double)
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, np.float32)))
    if mat is not None:
        _bind(m.GetPrim(), mat)
    return m


def _cube(stage, path, size_xyz, pos, mat=None, collide=False, visible=True, yaw=0.0):
    from pxr import Gf, UsdGeom, UsdPhysics
    c = UsdGeom.Cube.Define(stage, path); c.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(c); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    if yaw:
        x.AddRotateZOp().Set(float(np.degrees(yaw)))
    x.AddScaleOp().Set(Gf.Vec3f(*map(float, size_xyz)))
    if mat is not None:
        _bind(c.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    if not visible:
        c.CreatePurposeAttr("guide")
    return c


def _xform(stage, path, pos=(0, 0, 0), quat_wxyz=(1, 0, 0, 0)):
    from pxr import Gf, UsdGeom
    x = UsdGeom.Xform.Define(stage, path); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    x.AddOrientOp().Set(Gf.Quatf(*map(float, quat_wxyz)))
    return x


def _quat_from_R(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return (w, x, y, z)


def _quat_axis_yaw(lying: bool, yaw: float):
    from scipy.spatial.transform import Rotation
    r = Rotation.from_euler("z", yaw)
    if lying:  # 캔 축(+z)을 수평(+x)으로 눕힌 뒤 yaw
        r = r * Rotation.from_euler("y", np.pi / 2)
    x, y, z, w = r.as_quat()
    return (w, x, y, z)


# ---------------------------------------------------------------- 환경
class AliceCanEnv:
    def __init__(self, sim_app, placement: str = "measured", physics_dt=1 / 120, control_hz=30.0, headless=True,
                 real_cmd_path: bool = True, grip: str | None = None):
        self.app = sim_app
        assert grip is None or grip in GRIP_MAPS, grip
        self.grip = grip  # 정책 r_gripper 단위 ("1127" | "1204"), None = 기존 동작(1127)
        self.placement = placement
        self.contact_report = False  # True면 reset 때 캔에 PhysX 접촉 보고 API를 붙임 (진단용)
        # 캔 강체 PhysX 설정 (None = PhysX 기본값). 캔 튐 시험용 (2026-12-03):
        # {"pos_iters": 32, "vel_iters": 4, "ccd": True, "max_depen_vel": 1.0}
        self.can_physx: dict | None = None  # 키: pos_iters, vel_iters, ccd, max_depen_vel, sleep(sleepThreshold)
        self.can_mass: float | None = None  # None = scene.json can.mass
        self.can_friction: tuple | None = None  # None = 재질 없음(PhysX 기본 0.5/0.5)
        # 캔 마찰 합치기 방식 (2026-12-08): None = PhysX 기본 average(상대가 재질 없으면 0.5 와 평균 → 캔 값을 낮춰도 0.25 아래로 못 감).
        # "min" = 둘 중 작은 값 → 캔–테이블·캔–손가락 마찰이 캔 값 그대로.
        self.can_friction_combine: str | None = None
        self.real_cmd_path = real_cmd_path  # True: 실물 명령 경로(지연+AAM 필터+위치 한계) 재현
        self.dt = physics_dt; self.control_hz = control_hz
        self.substeps = int(round(1 / (control_hz * physics_dt)))
        self.fk = FK()
        self.cans: list[str] = []
        self._build()

    # ---------- 씬 구성
    def _build(self):
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
        ctx = omni.usd.get_context(); ctx.new_stage(); self.app.update()
        st = self.stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
        UsdGeom.Xform.Define(st, "/World")
        scene = UsdPhysics.Scene.Define(st, "/World/physicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateTimeStepsPerSecondAttr(int(round(1 / self.dt)))
        px.CreateEnableCCDAttr(True)

        c = CFG; t = c["table"]; fz = c["floor_z"]
        M = {}
        M["wood"] = _mat(st, "/World/Looks/wood", (0.78, 0.68, 0.55), 0.55, tex=TEX / "wood.png")
        M["black_metal"] = _mat(st, "/World/Looks/black_metal", (0.03, 0.03, 0.03), 0.4, 0.3)
        M["yellow"] = _mat(st, "/World/Looks/yellow", (0.95, 0.68, 0.02), 0.45)
        M["foam"] = _mat(st, "/World/Looks/foam", (0.025, 0.025, 0.025), 0.9)
        M["alu"] = _mat(st, "/World/Looks/alu", (0.80, 0.81, 0.83), 0.32, 0.85)
        # 캔 전용 재질 (2026-12-10): scene.json "can_look" {color, rough, metal}. 없으면 기존 alu 값과 같음
        _cl = {"color": (0.80, 0.81, 0.83), "rough": 0.32, "metal": 0.85, **CFG.get("can_look", {})}
        M["can"] = _mat(st, "/World/Looks/can", tuple(_cl["color"]), float(_cl["rough"]), float(_cl["metal"]))
        M["bg"] = _mat(st, "/World/Looks/background", (1, 1, 1), 1.0, emissive_tex=TEX / "background.png")
        self.M = M

        # 2026-12-03 정책이 다루는 관절: 씬에는 테이블·컨베이어·박스·캔·로봇과 조명만 둔다(바닥·배경 없음).
        # 로봇 베이스는 고정이라 바닥이 없어도 된다.

        # 테이블 (상판 + 다리 4개 + 앞뒤 프레임). 다리: 사진 3·영상 기준 검은 각관 4 cm, 모서리에서 안쪽
        th = t["top_thickness"]; X, Y = t["size_x"], t["size_y"]
        top = _mesh(st, "/World/Table/Top", *self._box_uv(X, Y, th, (X / 2, Y / 2, -th / 2), uv_scale=(X / 0.9, 1.0)), mat=M["wood"])
        UsdPhysics.CollisionAPI.Apply(top.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(top.GetPrim()).CreateApproximationAttr("boundingCube")
        ls, lx, ly = t["leg_size"], t["leg_inset_x"], t["leg_inset_y"]; lh = -fz - th
        for i, (x, y) in enumerate([(lx, ly), (X - lx, ly), (lx, Y - ly), (X - lx, Y - ly)]):
            _cube(st, f"/World/Table/Leg{i}", (ls, ls, lh), (x, y, fz + lh / 2), M["black_metal"])
        for i, y in enumerate([ly, Y - ly]):
            _cube(st, f"/World/Table/Rail{i}", (X - 2 * lx, 0.03, 0.06), (X / 2, y, -th - 0.03), M["black_metal"])

        # 노란 박스 (리지드, 870 g). 시각 메쉬 + 단순 박스 충돌체
        b = c["box"]; bx, by = b["corner_xy"][0] + b["outer_x"] / 2, b["corner_xy"][1] + b["outer_y"] / 2
        box = _xform(st, "/World/Box", (bx, by, 0.0))
        V, F, _ = AG.yellow_box(c); _mesh(st, "/World/Box/Visual", V, F, mat=M["yellow"])
        H = b["height"]; ix, iy = b["inner_x"], b["inner_y"]
        _cube(st, "/World/Box/ColFloor", (ix, iy, 0.012), (0, 0, 0.006), collide=True, visible=False)
        wt_x, wt_y = (b["outer_x"] - ix) / 2, (b["outer_y"] - iy) / 2
        for i, (sx, sy, px_, py_) in enumerate([(b["outer_x"], wt_y, 0, (iy + wt_y) / 2), (b["outer_x"], wt_y, 0, -(iy + wt_y) / 2),
                                                 (wt_x, iy, (ix + wt_x) / 2, 0), (wt_x, iy, -(ix + wt_x) / 2, 0)]):
            _cube(st, f"/World/Box/ColWall{i}", (sx, sy, H), (px_, py_, H / 2), collide=True, visible=False)
        d = b["divider"]; dh = H - 0.012
        _cube(st, "/World/Box/DividerLong", (ix, d, dh), (0, 0, 0.012 + dh / 2), M["foam"], collide=True)
        x1 = -ix / 2 + b["slot_x"][0] + d / 2; x2 = x1 + b["slot_x"][1] + d
        for i, x in enumerate([x1, x2]):
            _cube(st, f"/World/Box/DividerShort{i}", (d, iy, dh), (x, 0, 0.012 + dh / 2), M["foam"], collide=True)
        UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
        UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(b["mass"])

        # 롤러 컨베이어: 독립 USD 오브젝트(assets/conveyor/conveyor.usda, kinematic rigid body)를 참조
        cv = c["conveyor"]
        conv = st.DefinePrim("/World/Conveyor", "Xform")
        conv.GetReferences().AddReference(str(ROOT / cv["usd"]))
        xf = UsdGeom.Xformable(conv); xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, cv["pos"]))); xf.AddRotateZOp().Set(float(cv.get("yaw_deg", 0.0)))

        # 배경 물체는 만들지 않는다(scene_objects_only). _background()는 이전 버전 기록용으로 남겨 둠
        if not c.get("scene_objects_only", True):
            self._background(st)

        # 조명: 천장 형광등(직사각 광원 2개) + 실내 백색 돔
        dome = UsdLux.DomeLight.Define(st, "/World/Lights/Dome"); dome.CreateIntensityAttr(650.0); dome.CreateColorAttr((1.0, 0.98, 0.95))
        for i, (x, y) in enumerate([(0.3, 0.4), (1.2, 0.2)]):
            rl = UsdLux.RectLight.Define(st, f"/World/Lights/Ceiling{i}")
            rl.CreateWidthAttr(1.2); rl.CreateHeightAttr(0.3); rl.CreateIntensityAttr(9000.0); rl.CreateColorAttr((0.97, 0.98, 1.0))
            UsdGeom.Xformable(rl).AddTranslateOp().Set(Gf.Vec3d(x, y, 1.9))

        # 로봇
        rp = st.DefinePrim("/World/robot", "Xform")
        rp.GetReferences().AddReference(str(ROBOT_USD))
        Tb = self.base_T()
        xf = UsdGeom.Xformable(rp); xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*Tb[:3, 3])); xf.AddOrientOp().Set(Gf.Quatf(*_quat_from_R(Tb[:3, :3])))
        self.Tb = Tb
        root = st.GetPrimAtPath("/World/robot/Geometry/base_footprint")
        art = PhysxSchema.PhysxArticulationAPI.Apply(root)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(32); art.CreateSolverVelocityIterationCountAttr(4)
        # 머리 외피(HEAD_YAW/HEAD_PITCH 메쉬)는 카메라가 안쪽에 있어 시야를 가림 → 시각 형상만 숨김
        for p in st.Traverse():
            sp = str(p.GetPath())
            if sp.startswith("/World/robot/Geometry") and p.GetName() in ("head_yaw", "head_pitch"):
                for ch in p.GetChildren():
                    if "link" not in ch.GetName() and "frame" not in ch.GetName() and "center" not in ch.GetName():
                        UsdGeom.Imageable(ch).MakeInvisible()
        self._add_grip_mimic(st)
        self._wedge_jaw_collision(st)
        self._apply_appearance(st)
        self._camera(st)
        self.app.update()

    @staticmethod
    def _apply_appearance(st):
        """APPEARANCE / ROBOT_APPEARANCE 적용 (실물 색 맞춤 값)."""
        from pxr import Gf, Sdf
        for path, ins in APPEARANCE.items():
            prim = st.GetPrimAtPath(path)
            if not prim:
                continue
            for k, v in ins.items():
                if len(v) == 4:
                    a = prim.GetAttribute("inputs:" + k) or prim.CreateAttribute("inputs:" + k, Sdf.ValueTypeNames.Float4)
                    a.Set(Gf.Vec4f(*v))
                else:
                    a = prim.GetAttribute("inputs:" + k) or prim.CreateAttribute("inputs:" + k, Sdf.ValueTypeNames.Color3f)
                    a.Set(Gf.Vec3f(*v))
        layer = Sdf.Layer.FindOrOpen(str(ROBOT_USD.parent / "payloads/materials.usda"))
        for path, ins in ROBOT_APPEARANCE.items():
            for k, v in ins.items():
                spec = layer.GetAttributeAtPath(f"{path}.inputs:{k}")
                if spec:
                    spec.default = Gf.Vec3f(*v)

    @staticmethod
    def _wedge_jaw_collision(st):
        """cococo 손가락 충돌 형상을 보이는 쐐기 메쉬(et_1)의 볼록 껍질로 바꾼다 (2026-12-03).
        URDF 임포트 형상은 패드(4 mm) + 뒷판 상자(17 mm)라 손가락 끝에서 바깥면이 보이는 것보다 최대 17 mm 튀어나와
        화면상 안 닿았는데 캔을 밀어 쓰러뜨렸다. 안쪽 잡는 면(y=24 mm)은 패드와 같은 위치라 파지 면은 그대로."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        xc = UsdGeom.XformCache()
        robot = st.GetPrimAtPath("/World/robot")
        for pfx, side in [(a, b) for a in ("r_new_", "l_new_") for b in ("left", "right")]:  # 양팔 그리퍼 (2026-12-08)
            jaw = next((p for p in Usd.PrimRange(robot) if p.GetName() == f"{pfx}{side}_jaw"), None)
            if jaw is None:
                continue
            for nm in (f"{side}_jaw_pad", "simple_tip_backing"):
                c = jaw.GetChild(nm)
                if c and c.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
            vis = next(q for q in Usd.PrimRange(jaw, Usd.TraverseInstanceProxies())
                       if q.IsA(UsdGeom.Mesh) and q.GetName() == "et_1" and not q.HasAPI(UsdPhysics.CollisionAPI))
            M = xc.GetLocalToWorldTransform(vis) * xc.GetLocalToWorldTransform(jaw).GetInverse()
            src = UsdGeom.Mesh(vis)
            m = UsdGeom.Mesh.Define(st, jaw.GetPath().AppendChild("wedge_collision"))
            m.CreatePointsAttr([Gf.Vec3f(M.Transform(Gf.Vec3d(v))) for v in src.GetPointsAttr().Get()])
            m.CreateFaceVertexCountsAttr(src.GetFaceVertexCountsAttr().Get())
            m.CreateFaceVertexIndicesAttr(src.GetFaceVertexIndicesAttr().Get())
            m.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")

    @staticmethod
    def _add_grip_mimic(st):
        """URDF <mimic>(follower = s * crank)을 PhysxMimicJointAPI로 건다.
        Isaac 6.0 URDF 임포터는 mimic을 NewtonMimicAPI로만 기록해 PhysX가 무시함.
        PhysX 구속식 q_f + gearing*q_ref + offset = 0 → gearing = -s."""
        from pxr import PhysxSchema, UsdPhysics
        jp = {p.GetName(): p for p in st.Traverse()
              if p.IsA(UsdPhysics.RevoluteJoint) and str(p.GetPath()).startswith("/World/robot/")}
        for side in ("r", "l"):
            crank = jp.get(f"{side}_new_{GRIP_LEADER}")
            if crank is None:
                continue
            cax = UsdPhysics.RevoluteJoint(crank).GetAxisAttr().Get()
            for j, s in GRIP_FOLLOW.items():
                if j == GRIP_LEADER:
                    continue
                p = jp[f"{side}_new_{j}"]
                ax = UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get()
                m = PhysxSchema.PhysxMimicJointAPI.Apply(p, "rot" + ax)
                m.CreateReferenceJointRel().SetTargets([crank.GetPath()])
                m.CreateReferenceJointAxisAttr().Set("rot" + cax)
                m.CreateGearingAttr().Set(-float(s))
                m.CreateOffsetAttr().Set(0.0)

    def base_T(self):
        # 기본 = 현장 실측 베이스 (scene.json robot.corner_xy, 2026-12-04). "fitted" = 옛 영상 피팅(base_placement.json) —
        # 옛 녹화의 박스가 실측 위치에 없어서 베이스가 y +12 cm 밀린 값으로 판단 (테이블 윤곽은 실측 쪽이 맞음).
        # "fit1204" = 1204 녹화(테스트 ep0·1) 첫 프레임 박스 피팅 (2026-12-08): 실측보다 (−3.4, −3.6) cm, +3.9°.
        if self.placement == "measured":
            return base_pose(CFG)
        if self.placement == "fit1204":
            return base_pose(CFG, FIT_1204["yaw_deg"], corner_xy=FIT_1204["corner_xy_m"])
        assert self.placement == "fitted", self.placement
        return base_pose(CFG, FIT["yaw_deg"], corner_xy=FIT["corner_xy_m"])

    @staticmethod
    def _box_uv(X, Y, Z, ctr, uv_scale=(1, 1)):
        hx, hy, hz = X / 2, Y / 2, Z / 2; cx, cy, cz = ctr
        V, F, U = [], [], []
        faces = [((0, 0, 1), [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])]
        for n, quad in faces:
            base = len(V)
            for (a, bb), (u, v) in zip(quad, [(0, 0), (1, 0), (1, 1), (0, 1)]):
                V.append((cx + a, cy + bb, cz + hz)); U.append((u * uv_scale[0], v * uv_scale[1]))
            F += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        # 옆면/아랫면 (UV 단순)
        corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        for i in range(4):
            (a0, b0), (a1, b1) = corners[i], corners[(i + 1) % 4]
            base = len(V)
            for (a, bb, s), (u, v) in zip([(a0, b0, -1), (a1, b1, -1), (a1, b1, 1), (a0, b0, 1)], [(0, 0), (1, 0), (1, .03), (0, .03)]):
                V.append((cx + a, cy + bb, cz + s * hz)); U.append((u * uv_scale[0], v))
            F += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        base = len(V)
        for (a, bb), (u, v) in zip(corners, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            V.append((cx + a, cy + bb, cz - hz)); U.append((u, v))
        F += [[base, base + 2, base + 1], [base, base + 3, base + 2]]
        return np.array(V), np.array(F), np.array(U)

    def _background(self, st):
        """배경 3D 물체 (config/background_geom.json): 벽·서랍장·칸 선반·뒤 테이블·흰 테이블·에어컨·드릴프레스·창문.
        head 카메라에 보이는 면은 시연 영상에서 구운 텍스처(발광 재질, background_baked.json),
        나머지 면은 사진 기준 색의 무광 재질. 뒤 테이블 위 물건은 만들지 않음."""
        from pxr import Gf, UsdGeom
        geom = json.loads((ROOT / "config/background_geom.json").read_text())
        # 텍스처 세트: CFG["background_baked"] (기본 1127 영상판). 1204 판 = background_baked_1204.json (2026-12-08)
        baked_json = CFG.get("background_baked", "background_baked.json")
        baked = {(f["box"], f["face"]): f for f in json.loads((ROOT / "config" / baked_json).read_text())["faces"]}
        AXN = {"x": 0, "y": 1, "z": 2}
        for bi, bx in enumerate(geom["boxes"]):
            lo, hi = np.array(bx["min"]), np.array(bx["max"])
            lit = _mat(st, f"/World/Looks/bgbox{bi}", tuple(bx["color"]), 0.85)
            for face in ("+x", "-x", "+y", "-y", "+z", "-z"):
                a = AXN[face[1]]; val = hi[a] if face[0] == "+" else lo[a]
                u, v = ((0, 1) if a == 2 else ([i for i in range(3) if i != a][0], 2))
                P = np.zeros((4, 3)); P[:, a] = val
                for i, (uu, vv) in enumerate([(lo[u], lo[v]), (hi[u], lo[v]), (hi[u], hi[v]), (lo[u], hi[v])]):
                    P[i, u], P[i, v] = uu, vv
                UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
                f = baked.get((bx["name"], face))
                mat = _mat(st, f"/World/Looks/bg{bi}_{face[0] == '+'}{face[1]}", (1, 1, 1), 1.0, emissive_tex=TEX / f["texture"]) if f else lit
                _mesh(st, f"/World/Background/{bx['name']}/{'p' if face[0] == '+' else 'm'}{face[1]}", P, np.array([[0, 1, 2], [0, 2, 3]]), uv=UV, mat=mat)
        # 창문 (사진 6 크롭, 왼쪽 벽 안쪽 3 mm)
        w = geom["window"]; x = w["wall_x"] + 0.003
        P = np.array([[x, w["y"][0], w["z"][0]], [x, w["y"][1], w["z"][0]], [x, w["y"][1], w["z"][1]], [x, w["y"][0], w["z"][1]]])
        _mesh(st, "/World/Background/window", P, np.array([[0, 1, 2], [0, 2, 3]]), uv=np.array([[1, 0], [0, 0], [0, 1], [1, 1]], float),
              mat=_mat(st, "/World/Looks/window", (1, 1, 1), 1.0, emissive_tex=TEX / "window.png"))
        # 드릴프레스 (사진 4·6: 바닥 받침, 기둥, 둥근 작업대, 머리)
        d = geom["drill_press"]; bx_, by_ = d["base_xy"]; fz = CFG["floor_z"]
        metal = _mat(st, "/World/Looks/drill_metal", (0.42, 0.42, 0.40), 0.5, 0.6)
        rust = _mat(st, "/World/Looks/drill_table", (0.30, 0.22, 0.17), 0.7, 0.3)
        _cube(st, "/World/Background/drill/base", (0.40, 0.30, 0.08), (bx_, by_, fz + 0.04), metal)
        col = UsdGeom.Cylinder.Define(st, "/World/Background/drill/column"); col.CreateRadiusAttr(d["column_r"])
        h = d["column_top_z"] - fz; col.CreateHeightAttr(h); col.CreateAxisAttr("Z")
        UsdGeom.Xformable(col).AddTranslateOp().Set(Gf.Vec3d(bx_, by_ + 0.08, fz + h / 2)); _bind(col.GetPrim(), metal)
        tab = UsdGeom.Cylinder.Define(st, "/World/Background/drill/table"); tab.CreateRadiusAttr(d["table_r"]); tab.CreateHeightAttr(0.03); tab.CreateAxisAttr("Z")
        UsdGeom.Xformable(tab).AddTranslateOp().Set(Gf.Vec3d(bx_, by_ - 0.12, d["table_z"])); _bind(tab.GetPrim(), rust)
        hs = d["head_size"]
        _cube(st, "/World/Background/drill/head", hs, (bx_, by_ - 0.02, d["column_top_z"] - hs[2] / 2 + 0.1), metal)

    def _camera(self, st):
        """URDF zed_left_camera_optical_frame 아래에 USD 카메라 부착. 광학(+z 전방, +y 아래) → USD(-z 전방, +y 위): x축 180°."""
        from pxr import Gf, Sdf, UsdGeom
        link = None
        for p in st.Traverse():
            if p.GetName() == CFG["camera"]["link"] and str(p.GetPath()).startswith("/World/robot"):
                link = p.GetPath(); break
        assert link is not None, "camera link prim not found"
        cam_path = str(link) + "/HeadCam"
        c = CFG["camera"]; W, Hh = c["width"], c["height"]
        from isaacsim.sensors.experimental.rtx import RtxCamera
        self.rtx_cam = RtxCamera(cam_path)  # OmniSensorAPI 적용된 Camera prim 생성
        cam = UsdGeom.Camera(st.GetPrimAtPath(cam_path))
        xf = UsdGeom.Xformable(cam); xf.ClearXformOpOrder()
        for nm in list(cam.GetPrim().GetPropertyNames()):
            if nm.startswith("xformOp:"):
                cam.GetPrim().RemoveProperty(nm)
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0, 1, 0, 0))
        # 핀홀: 픽셀 크기 p를 임의로 두고 aperture/focal 계산 (mm 단위 관례, 비율만 중요)
        pix = 0.004  # mm
        cam.CreateHorizontalApertureAttr(W * pix); cam.CreateVerticalApertureAttr(Hh * pix)
        cam.CreateFocalLengthAttr(c["fx"] * pix)
        # 부호: RTX 렌더에서 마커 구로 실측 확인 (debug_projection.py). 반대 부호면 2×(중심-주점)만큼 밀림
        cam.CreateHorizontalApertureOffsetAttr(-(c["cx"] - W / 2) * pix)
        cam.CreateVerticalApertureOffsetAttr((c["cy"] - Hh / 2) * pix)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 30.0))
        self.cam_path = cam_path
        if abs(c["fx"] - c["fy"]) > 1e-3:
            print("[warn] fx != fy; USD 카메라는 정사각 픽셀만 지원 — fx 사용")

    # ---------- 런타임
    def start(self):
        import omni.timeline
        from isaacsim.sensors.experimental.rtx import CameraSensor
        self.timeline = omni.timeline.get_timeline_interface()
        c = CFG["camera"]
        self.sensor = CameraSensor(self.rtx_cam, resolution=(c["height"], c["width"]), annotators=["rgb"])
        self.timeline.play(); self.app.update()
        self._wrap_robot()

    def _wrap_robot(self):
        """타임라인 play 직후마다 호출: 물리 뷰가 새로 만들어지므로 Articulation 래핑·게인을 다시 적용."""
        from isaacsim.core.experimental.prims import Articulation
        self.robot = Articulation("/World/robot")
        self.dof_names = list(self.robot.dof_names)
        n = len(self.dof_names)
        kp = np.full(n, 4.0e4); kd = np.full(n, 4.0e2); mf = np.full(n, 5.0e3)
        mv = self.robot.get_dof_max_velocities().numpy()[0].copy()
        for i, nm in enumerate(self.dof_names):
            if nm.endswith(f"_new_{GRIP_LEADER}"):  # cococo 모터 (실물 응답 맞춤)
                kp[i], kd[i], mf[i] = GRIP_GAINS["1204" if self.grip == "1204" else "1127"]
                mv[i] = 1.0e3
            elif "_new_" in nm:                    # 수동 링크: mimic 구속만, 드라이브·속도 제한 없음
                kp[i], kd[i] = 0.0, 0.0            # (USD 1 rad/s 제한이 mimic과 충돌해 링키지가 꼬였음)
                mv[i] = 1.0e3
            elif "gripper" in nm:
                kp[i], kd[i] = 2.0e3, 2.0e1
            elif nm in ISAAC_USD_DRIVE_DEG:            # 라이브 Isaac USD 게인 (deg → rad)
                kp_deg, kd_deg = ISAAC_USD_DRIVE_DEG[nm]
                kp[i], kd[i] = kp_deg * 180.0 / np.pi, kd_deg * 180.0 / np.pi
                mf[i] = ISAAC_TORQUE_MAX.get(nm[2:], 1.0e3)
            if "wheel" in nm:
                kp[i], kd[i] = 0.0, 1.0e2
        self.robot.set_dof_gains(stiffnesses=kp[None], dampings=kd[None])
        self.robot.set_dof_max_efforts(mf[None])
        self.robot.set_dof_max_velocities(mv[None])

    def full_targets(self, q_named: dict) -> np.ndarray:
        """관절 dict(rad, URDF 이름; r_gripper/l_gripper는 실물 단위) → 전체 DOF 목표 (mimic·그리퍼 종속 포함)."""
        q = dict(q_named)
        for side in ("r", "l"):
            key = f"{side}_gripper"
            if key in q and f"{side}_new_{GRIP_LEADER}" in self.fk.joints:
                lead = real_grip_to_crank(q.pop(key), grip=self.grip)
                for j, s in GRIP_FOLLOW.items():
                    q[f"{side}_new_{j}"] = s * lead
            elif key in q:
                q.pop(key)
        if "l_gripper_input" in self.fk.joints:
            q.setdefault("l_gripper_input", CFG["robot"].get("left_old_gripper_input", 0.0))
        out = np.zeros(len(self.dof_names))
        for i, nm in enumerate(self.dof_names):
            out[i] = self.fk.value(nm, q) if nm in self.fk.joints else 0.0
        return out

    def reset(self, can_params: PlacementParams | None = None, q_init: dict | None = None, settle_steps=60):
        from pxr import Gf, UsdGeom, UsdPhysics
        q0 = dict(CFG["robot"]["initial_pose_rad"]); q0.pop(f"r_new_{GRIP_LEADER}", None); q0.pop("r_new_left_crank_joint", None)
        # 시작 그리퍼 = 열림. initial_r_gripper 는 1127 규약 값(−0.689 = crank +0.689)이라 crank 로 바꾼 뒤
        # 이 env 의 규약(self.grip)으로 다시 변환한다. (2026-12-08 수정: 1204 규약에서 −0.689 가 그대로 들어가
        # crank 하한 −0.176 으로 잘려 완전히 닫힌 채 시작했고, 정책이 90 s 내내 닫힘만 출력했다)
        open_crank = real_grip_to_crank(CFG["robot"].get("initial_r_gripper", -0.689), grip="1127")
        q0["r_gripper"] = crank_to_real_grip(open_crank, grip=self.grip)
        q0["l_gripper"] = q0["r_gripper"]  # 왼 그리퍼(양팔 CRGP 모델)도 열림 시작. 정책 밖이라 이 값으로 고정
        if q_init:
            q0.update(q_init)
        self.q_hold = q0
        self._cmd_reset(q0)
        tgt = self.full_targets(self._clamp(q0) if self.real_cmd_path else q0)
        # 캔 다시 만들기 (정지 상태에서 교체)
        poses = sample(can_params or PlacementParams())
        self.timeline.stop(); self.app.update()
        st = self.stage
        for pth in self.cans:
            st.RemovePrim(pth)
        self.cans = []
        mesh_cache = {}
        R = CFG["can"]["body_d"] / 2
        for i, p in enumerate(poses):
            key = (p.kind, p.variant)
            if key not in mesh_cache:
                mesh_cache[key] = AG.can_mesh(CFG, None if p.kind == "normal" else p.variant, seed=7)
            V, F, _ = mesh_cache[key]
            V = V - np.array([0, 0, CFG["can"]["height"] / 2])  # 원점 = 캔 중심
            z = CFG["can"]["height"] / 2 + 0.002 if p.standing else R + 0.004
            path = f"/World/Cans/can{i}_{p.kind}{p.variant}"
            x = _xform(st, path, (p.x, p.y, z), _quat_axis_yaw(not p.standing, p.yaw))
            m = _mesh(st, path + "/mesh", V, F, mat=self.M["can"])
            UsdPhysics.CollisionAPI.Apply(m.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
            UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()); UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(CFG["can"]["mass"])
            if self.contact_report:
                from pxr import PhysxSchema
                PhysxSchema.PhysxContactReportAPI.Apply(x.GetPrim()).CreateThresholdAttr(0.0)
            if self.can_physx:
                from pxr import PhysxSchema
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(x.GetPrim()); cp = self.can_physx
                if "pos_iters" in cp: rb.CreateSolverPositionIterationCountAttr(int(cp["pos_iters"]))
                if "vel_iters" in cp: rb.CreateSolverVelocityIterationCountAttr(int(cp["vel_iters"]))
                if "ccd" in cp: rb.CreateEnableCCDAttr(bool(cp["ccd"]))
                if "max_depen_vel" in cp: rb.CreateMaxDepenetrationVelocityAttr(float(cp["max_depen_vel"]))
                if "sleep" in cp: rb.CreateSleepThresholdAttr(float(cp["sleep"]))
            if self.can_mass is not None:
                UsdPhysics.MassAPI(x.GetPrim()).GetMassAttr().Set(float(self.can_mass))
            if self.can_friction is not None:  # (정지, 운동) — 캔 전용 물리 재질
                from pxr import UsdShade
                mp = "/World/Looks/can_physics"
                if not st.GetPrimAtPath(mp):
                    mat = UsdShade.Material.Define(st, mp); ma = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                    ma.CreateStaticFrictionAttr(float(self.can_friction[0])); ma.CreateDynamicFrictionAttr(float(self.can_friction[1]))
                    ma.CreateRestitutionAttr(0.0)
                    if self.can_friction_combine:
                        from pxr import PhysxSchema
                        pm = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
                        pm.CreateFrictionCombineModeAttr().Set(self.can_friction_combine)
                UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(
                    UsdShade.Material(st.GetPrimAtPath(mp)), UsdShade.Tokens.weakerThanDescendants, "physics")
            self.cans.append(path)
        self.can_poses = poses
        self.timeline.play(); self.app.update()
        self._wrap_robot()
        self.robot.set_dof_positions(tgt[None]); self.robot.set_dof_position_targets(tgt[None])
        self.robot.set_dof_velocities(np.zeros((1, len(tgt))))
        for _ in range(settle_steps):
            self.app.update()
        return self.observe()

    def observe(self):
        data, _ = self.sensor.get_data("rgb")
        rgb = None if data is None else np.asarray(data.numpy())[..., :3].copy()
        q = self.robot.get_dof_positions().numpy()[0]
        named = dict(zip(self.dof_names, q))
        state = np.array([named.get(j, 0.0) for j in POLICY_JOINTS[:7]] +
                         [crank_to_real_grip(named.get(f"r_new_{GRIP_LEADER}", 0.0), grip=self.grip)] + [named.get("waist_y", 0.0)], np.float32)
        return rgb, state

    # ---------- 실물 명령 경로 (지연 → AAM 1차 필터 → 위치 한계)
    @staticmethod
    def _clamp(q: dict) -> dict:
        q = dict(q)
        for j, (lo, hi) in CMD_POS_LIMIT.items():
            if j in q:
                q[j] = min(max(q[j], lo), hi)
        return q

    def _cmd_reset(self, q0: dict):
        """필터 상태·지연 버퍼를 q0(정지)로 초기화."""
        from collections import deque
        self._filt = {j: float(q0[j]) for j in CMD_CUTOFF_HZ if j in q0}
        self._delay = deque([dict(q0)] * CMD_DELAY_FRAMES, maxlen=CMD_DELAY_FRAMES + 1)

    def _cmd_process(self, q: dict) -> dict:
        if not self.real_cmd_path:
            return q
        self._delay.append(dict(q))
        qd = dict(self._delay[0]) if len(self._delay) > CMD_DELAY_FRAMES else dict(q)
        if len(self._delay) > CMD_DELAY_FRAMES:
            self._delay.popleft()
        dt = 1.0 / self.control_hz
        for j, fc in CMD_CUTOFF_HZ.items():
            if j in qd and j in self._filt:
                a = 1.0 - np.exp(-2.0 * np.pi * fc * dt)
                self._filt[j] += a * (qd[j] - self._filt[j])
                qd[j] = self._filt[j]
        qd["r_gripper"] = q.get("r_gripper", qd.get("r_gripper"))  # 그리퍼는 지연·필터 없음
        return self._clamp(qd)

    def step(self, action9: np.ndarray):
        q = dict(self.q_hold)
        q.update({j: float(v) for j, v in zip(POLICY_JOINTS, action9)})
        tgt = self.full_targets(self._cmd_process(q))
        self.robot.set_dof_position_targets(tgt[None])
        # 제어 1 스텝 = 1/control_hz s 시뮬 시간. app.update() 1회가 진행하는 시간은 앱 설정에 따라 다르므로
        # (현재 1/60 s → 30 Hz 제어에 2회) 타임라인 시간으로 직접 맞춘다.
        t_end = self.timeline.get_current_time() + 1.0 / self.control_hz - 1e-4
        for _ in range(16):
            self.app.update()
            if self.timeline.get_current_time() >= t_end:
                break
        return self.observe()

    def can_world_poses(self):
        from pxr import UsdGeom
        out = []
        for pth in self.cans:
            M = UsdGeom.Xformable(self.stage.GetPrimAtPath(pth)).ComputeLocalToWorldTransform(0)
            out.append(np.array(M.ExtractTranslation()))
        return np.array(out)
