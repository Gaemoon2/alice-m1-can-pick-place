"""캔 파지 테스트: 수정된 env.py 그리퍼(모터 1개 + mimic)로 캔을 쥐었을 때
(1) 닫힘 정지 각도가 실물(캔 쥔 상태 약 -0.107)과 맞는지, (2) 중력·팔 움직임에서 캔이 미끄러지지 않는지.

~/isaacsim/python.sh sim_m1/tools/grip_sysid/grasp_test.py <out.json> [--configs cfg.json] [--offset 0.0]
절차 (설정마다):
  1. ep10 시작 자세, 그리퍼 열림(-0.70)으로 정착.
  2. 캔 하나를 두 패드 중점에 놓음 (캔 축은 닫힘 방향과 수직, 월드 z에 최대한 가깝게). 나머지 캔은 멀리 치움.
  3. 중력 끈 채로 닫힘 명령(-0.08) 1.5 s → 접촉 후 정지.
  4. 중력 켜고 3 s 유지 → 미끄러짐(패드 중점 대비 캔 중심 이동) 측정.
  5. 팔(r_sh_p) +0.3 rad 를 2 s 동안 움직이고 1 s 유지 → 미끄러짐 측정.
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("out")
ap.add_argument("--configs", default=None); ap.add_argument("--offset", type=float, default=0.0,
                                                           help="캔 중심을 손 바깥(접근 방향)으로 이동 [m]")
args, _ = ap.parse_known_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 640, "height": 360})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
import numpy as np  # noqa: E402
from env import GRIP_KD, GRIP_KP, GRIP_MAX_F, POLICY_JOINTS, AliceCanEnv, _quat_from_R  # noqa: E402
from placement import PlacementParams  # noqa: E402

REAL = json.loads((ROOT / "results/grip_sysid/real_grip.json").read_text())
CONFIGS = json.loads(Path(args.configs).read_text()) if args.configs else [
    {"name": "env_default", "kp": GRIP_KP, "kd": GRIP_KD, "max_f": GRIP_MAX_F}]

env = AliceCanEnv(app); env.stage.SetTimeCodesPerSecond(30); env.start()
CR = env.dof_names.index("r_new_left_crank_joint")
pads = {p.GetName(): p for p in env.stage.Traverse()
        if "/r_new_" in p.GetPath().pathString and p.GetName() in ("left_jaw_pad", "right_jaw_pad")}
base = [p for p in env.stage.Traverse() if p.GetName() == "r_new_base_link"][0]


def wpos(prim):
    from omni.usd import get_world_transform_matrix
    return np.array(get_world_transform_matrix(prim).ExtractTranslation())


def pad_frame():
    a, b = wpos(pads["left_jaw_pad"]), wpos(pads["right_jaw_pad"])
    return (a + b) / 2, b - a


def real_close_post():
    """실물: 닫힘 명령 구간(cmd > -0.4)에서 안정된 state 값의 중앙값 (캔 쥔 상태)."""
    v = []
    for d in REAL.values():
        c, s = np.asarray(d["cmd"]), np.asarray(d["state"])
        m = c > -0.4
        for k in np.where(np.diff(m.astype(int)) == 1)[0] + 1:
            seg = s[k + 30:k + 60][m[k + 30:k + 60]]
            if len(seg):
                v.append(np.median(seg))
    return float(np.median(v)), len(v)


def step_n(a, n):
    for _ in range(n):
        env.step(a)


results = []
real_post, n_real = real_close_post()
print(f"REAL closed-on-can r_gripper median {real_post:.3f} (n={n_real})", flush=True)
for c in CONFIGS:
    from isaacsim.core.experimental.prims import RigidPrim
    q0 = dict(REAL["ep10"]["q0"]); q0["r_gripper"] = -0.70
    env.reset(PlacementParams(seed=3, n_standing=6), q_init=q0, settle_steps=10)
    kp, kd = [g.numpy().copy() for g in env.robot.get_dof_gains()]
    mf = env.robot.get_dof_max_efforts().numpy().copy()
    kp[0, CR], kd[0, CR], mf[0, CR] = c["kp"], c["kd"], c["max_f"]
    env.robot.set_dof_gains(stiffnesses=kp, dampings=kd); env.robot.set_dof_max_efforts(mf)
    a = np.array([q0.get(j, 0.0) for j in POLICY_JOINTS], np.float32)
    step_n(a, 20)
    open_w = float(np.linalg.norm(pad_frame()[1]))

    cans = RigidPrim(env.cans)
    n = len(env.cans)
    far = np.array([[30.0 + i, 30.0, 0.5] for i in range(n)])
    mid, d = pad_frame(); u = d / np.linalg.norm(d)
    appr = mid - wpos(base); appr -= appr.dot(u) * u; appr /= np.linalg.norm(appr)
    z = np.array([0, 0, 1.0]); ax = z - z.dot(u) * u
    if np.linalg.norm(ax) < 0.2:  # 닫힘 방향이 거의 수직이면 접근 방향에 수직인 축 사용
        ax = np.cross(u, appr)
    ax /= np.linalg.norm(ax)
    R = np.stack([u, np.cross(ax, u), ax], 1)
    pos = far.copy(); pos[0] = mid + args.offset * appr
    ori = np.tile([1.0, 0, 0, 0], (n, 1)); ori[0] = _quat_from_R(R)
    cans.set_enabled_gravities([[False]] * n)
    cans.set_world_poses(pos, ori); cans.set_velocities(np.zeros((n, 3)), np.zeros((n, 3)))

    # 닫기 (중력 끔)
    a[7] = -0.08
    step_n(a, 45)

    def rel():
        m, _ = pad_frame()
        p = cans.get_world_poses()[0].numpy()[0]
        return p - m

    r_close = rel()
    mid_close = pad_frame()[0]; can_close = cans.get_world_poses()[0].numpy()[0].copy()
    g_close = float(env.observe()[1][7])
    w_close = float(np.linalg.norm(pad_frame()[1]))
    # 중력 켜고 3 s 유지
    cans.set_enabled_gravities([[True]] * n)
    trace = []
    for _ in range(90):
        env.step(a); trace.append(float(env.observe()[1][7]))
    r_hold = rel(); g_hold = float(np.median(trace[-30:]))
    # 팔 움직임: r_sh_p +0.3 rad / 2 s, 1 s 유지
    i_sh = POLICY_JOINTS.index("r_sh_p"); s0 = a[i_sh]
    for k in range(60):
        a[i_sh] = s0 + 0.3 * (k + 1) / 60; env.step(a)
    step_n(a, 30)
    r_move = rel(); mid_move = pad_frame()[0]; can_move = cans.get_world_poses()[0].numpy()[0]
    g_move = float(env.observe()[1][7])
    can_z = float(cans.get_world_poses()[0].numpy()[0][2])
    slip_hold = float(np.linalg.norm(r_hold - r_close)) * 1000
    slip_move = float(np.linalg.norm(r_move - r_close)) * 1000
    rec = dict(cfg=c, open_width_mm=open_w * 1000, close_width_mm=w_close * 1000,
               grip_closed=g_close, grip_hold=g_hold, grip_after_move=g_move,
               slip_hold_mm=slip_hold, slip_move_mm=slip_move, can_z=can_z,
               hand_move_mm=float(np.linalg.norm(mid_move - mid_close)) * 1000,
               can_move_mm=float(np.linalg.norm(can_move - can_close)) * 1000,
               hand_dz_mm=float(mid_move[2] - mid_close[2]) * 1000, can_dz_mm=float(can_move[2] - can_close[2]) * 1000,
               held=bool(slip_move < 10), real_closed=real_post)
    results.append(rec)
    print("GRASP", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
app.close()
