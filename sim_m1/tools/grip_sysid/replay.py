"""실물 ROS 그리퍼 명령(ep10·11·13)을 sim_m1에 재생해 실측 응답과 비교 + 게인 탐색.

~/isaacsim/python.sh sim_m1/tools/grip_sysid/replay.py <configs.json> <out.json> [--frames N] [--eps ep10,ep13] [--mimic]
configs.json: [{"name":..., "kp":..., "kd":..., "max_f":..., "max_v": rad/s or null}, ...]
- 팔/허리/머리는 각 에피소드 첫 프레임 실측 자세로 고정, r_gripper만 명령 재생.
- 실물 1 프레임(1/30 s) = app.update() 2회 (sim_m1은 update당 1/60 s, physics 120 Hz).
- 기본(env.py 구조): 그리퍼 6개 DOF(r_new_*) 모두 같은 게인으로 각자 구동.
- --mimic: 실물처럼 모터 1개. r_new_left_crank_joint 만 구동하고(env.py GRIP_LEADER), 나머지 6개는 URDF <mimic> 관계를
  PhysxMimicJointAPI 로 걸어 드라이브 0 (임포터는 mimic을 NewtonMimicAPI로만 넣어 PhysX가 무시함).
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("configs"); ap.add_argument("out")
ap.add_argument("--frames", type=int, default=None)
ap.add_argument("--eps", default=None)
ap.add_argument("--mimic", action="store_true")
ap.add_argument("--trace", action="store_true", help="프레임별 6관절 값 출력 (진단)")
ap.add_argument("--real", default=None, help="실측 대신 쓸 JSON (합성 명령 진단)")
ap.add_argument("--free-followers", action="store_true", help="mimic 종속 관절 속도 제한 해제")
ap.add_argument("--nocollide", action="store_true", help="진단: 오른쪽 그리퍼 충돌 끔")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 640, "height": 360})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
import numpy as np  # noqa: E402
from env import GRIP_FOLLOW, AliceCanEnv, crank_to_real_grip  # noqa: E402
from placement import PlacementParams  # noqa: E402

REAL = json.loads(Path(args.real).read_text() if args.real else (ROOT / "results/grip_sysid/real_grip.json").read_text())
if args.eps:
    REAL = {k: REAL[k] for k in args.eps.split(",")}
CONFIGS = json.loads(Path(args.configs).read_text())
OUT = Path(args.out)
UPD_PER_FRAME = 2

env = AliceCanEnv(app)
env.stage.SetTimeCodesPerSecond(30)
env.start()


def add_mimic():
    """URDF mimic(follower = s * crank) → PhysX mimic 구속: q_f + gearing*q_ref + offset = 0 → gearing = -s."""
    from pxr import PhysxSchema, UsdPhysics
    env.timeline.stop(); env.app.update()
    jp = {p.GetName(): p for p in env.stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName().startswith("r_new_")}
    crank = jp["r_new_left_crank_joint"]
    cax = UsdPhysics.RevoluteJoint(crank).GetAxisAttr().Get()
    for j, s in GRIP_FOLLOW.items():
        if j == "left_crank_joint":
            continue
        p = jp["r_new_" + j]
        ax = UsdPhysics.RevoluteJoint(p).GetAxisAttr().Get()
        m = PhysxSchema.PhysxMimicJointAPI.Apply(p, "rot" + ax)
        m.CreateReferenceJointRel().SetTargets([crank.GetPath()])
        m.CreateReferenceJointAxisAttr().Set("rot" + cax)
        m.CreateGearingAttr().Set(-float(s))
        m.CreateOffsetAttr().Set(0.0)
        print("MIMIC", p.GetName(), "axis", ax, "ref", crank.GetName(), cax, "gearing", -float(s), flush=True)


def gripper_colliders():
    from pxr import UsdPhysics
    return [p for p in env.stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
            and "/r_new_" in p.GetPath().pathString]


if args.mimic:
    add_mimic()
if args.nocollide:
    # 진단: 오른쪽 그리퍼 충돌 형상 전부 끔
    from pxr import UsdPhysics
    env.timeline.stop(); env.app.update()
    cs = gripper_colliders()
    for p in cs:
        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
    print("NOCOLLIDE", len(cs), flush=True)
if args.mimic or args.nocollide:
    env.timeline.play(); env.app.update(); env._wrap_robot()

GI = [i for i, n in enumerate(env.dof_names) if n.startswith("r_new_") and n.endswith("_joint")]
CRANK = env.dof_names.index("r_new_left_crank_joint")
SGN = np.array([GRIP_FOLLOW[env.dof_names[i].replace("r_new_", "")] for i in GI])
print("GRIP_IDX", [(i, env.dof_names[i]) for i in GI], "mimic", args.mimic, flush=True)


def apply_cfg(c):
    r = env.robot
    kp, kd = [g.numpy().copy() for g in r.get_dof_gains()]
    mf = r.get_dof_max_efforts().numpy().copy()
    if args.mimic:
        kp[0, GI], kd[0, GI] = 0.0, 0.0          # 종속 5개: 구동 없음 (mimic 구속으로만 따라감)
        kp[0, CRANK], kd[0, CRANK] = c["kp"], c["kd"]
        mf[0, CRANK] = c["max_f"]
    else:
        kp[0, GI], kd[0, GI] = c["kp"], c["kd"]
        mf[0, GI] = c["max_f"]
    r.set_dof_gains(stiffnesses=kp, dampings=kd)
    r.set_dof_max_efforts(mf)
    mv = r.get_dof_max_velocities().numpy().copy()
    if args.mimic and args.free_followers:
        # 수동 핀(종속 5개)은 속도 제한 없음 — USD의 1 rad/s(URDF velocity)가 mimic 구속과 충돌
        mv[0, [i for i in GI if i != CRANK]] = 1.0e3
    if c.get("max_v") is not None:
        mv[0, [CRANK] if args.mimic else GI] = c["max_v"]
    r.set_dof_max_velocities(mv)
    if not getattr(apply_cfg, "_printed", False):
        print("MAXVEL", np.round(r.get_dof_max_velocities().numpy()[0, GI], 2).tolist(), flush=True)
        apply_cfg._printed = True


results = []
for c in CONFIGS:
    rec = {"cfg": c, "mimic": args.mimic, "eps": {}}
    for ep, d in REAL.items():
        q0 = dict(d["q0"]); q0["r_gripper"] = d["cmd"][0]
        env.reset(PlacementParams(seed=3, n_standing=6), q_init=q0, settle_steps=10)
        apply_cfg(c)
        # 초기 상태: 실물 state[0] 위치에서 정지 출발
        env.q_hold = dict(q0)
        tgt = env.full_targets(dict(q0, r_gripper=d["state"][0]))
        env.robot.set_dof_positions(tgt[None]); env.robot.set_dof_velocities(np.zeros((1, len(tgt))))
        t0 = env.timeline.get_current_time()
        sim = []; link_err = 0.0
        if args.trace:
            p0 = env.robot.get_dof_positions().numpy()[0, GI]
            print("TRACE start", np.round(p0, 3).tolist(), "expect", np.round(SGN * p0[0], 3).tolist(), flush=True)
        for fi, g in enumerate(d["cmd"][:args.frames]):
            q = dict(env.q_hold); q["r_gripper"] = g
            env.robot.set_dof_position_targets(env.full_targets(q)[None])
            for _ in range(UPD_PER_FRAME):
                env.app.update()
            pos = env.robot.get_dof_positions().numpy()[0]
            sim.append(crank_to_real_grip(float(pos[CRANK])))
            link_err = max(link_err, float(np.max(np.abs(pos[GI] - SGN * pos[CRANK]))))
            if args.trace and (fi % 10 == 0 or 222 <= fi <= 262):
                print(f"TRACE f{fi} cmd {g:+.3f} " + " ".join(f"{v:+.3f}" for v in pos[GI]), flush=True)
        dt = (env.timeline.get_current_time() - t0) / len(sim)
        rec["eps"][ep] = {"sim": np.round(sim, 5).tolist(), "frame_dt": dt, "link_err": link_err}
        print(c["name"], ep, "frame_dt=%.4f link_err=%.3f" % (dt, link_err), flush=True)
    results.append(rec)
    OUT.write_text(json.dumps(results))
app.close()
