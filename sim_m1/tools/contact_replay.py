"""ACT 실행 기록(ep*_trace.npy)의 action을 그대로 재생하면서 캔이 무엇과 닿았는지 PhysX 접촉 보고로 기록.
~/isaacsim/python.sh sim_m1/tools/contact_replay.py <run_dir> [--ep 0]
- run_dir/result.json 의 seed·n_standing 으로 같은 배치를 만든다 (배경 없음 — 물리에는 영향 없음).
- 재생이 원래 실행을 재현하는지: 매 스텝 state 를 trace state 와 비교해 최대 차이를 출력.
출력: run_dir/contacts_ep<k>.json  (캔별 첫 로봇 접촉, 로봇 부위별 접촉 프레임 수, 캔 이동/쓰러짐 시점)
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--ep", type=int, default=0)
args, _ = ap.parse_known_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 640, "height": 360})
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import numpy as np  # noqa: E402
from env import AliceCanEnv  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import PhysicsSchemaTools  # noqa: E402
from placement import PlacementParams  # noqa: E402

run = Path(args.run_dir)
res = json.loads((run / "result.json").read_text()); epr = res["episodes"][args.ep]
trace = np.load(run / f"ep{args.ep}_trace.npy"); S, A = trace[:, :9], trace[:, 9:]
env = AliceCanEnv(app, control_hz=30.0); env.stage.SetTimeCodesPerSecond(30); env.start()
env.contact_report = True

cur_t = [-1]; events = []


def on_contact(headers, data):
    for h in headers:
        a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)); a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        c0 = str(PhysicsSchemaTools.intToSdfPath(h.collider0)); c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider1))
        imp = 0.0
        for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
            imp += float(np.linalg.norm(np.asarray(data[k].impulse)))
        events.append((cur_t[0], a0, a1, c0, c1, imp))


sub = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
env.reset(PlacementParams(seed=epr["seed"], n_standing=epr["n_standing"]), settle_steps=30)
P0 = np.array(env.can_world_poses()); can_paths = list(env.cans)
traj = [P0]; dmax = 0.0
GI = [i for i, n in enumerate(env.dof_names) if n.startswith("r_new_")]
gq, sts = [], []
for t in range(len(A)):
    cur_t[0] = t
    _, st = env.step(A[t])
    dmax = max(dmax, float(np.abs(np.asarray(st) - S[t]).max()))
    traj.append(np.array(env.can_world_poses()))
    gq.append(env.robot.get_dof_positions().numpy()[0, GI]); sts.append(np.asarray(st))
traj = np.array(traj)
# 프레임별 상세 (캔 궤적, 그리퍼 관절, 접촉 임펄스) — 순간이동 같은 사건 분석용
np.savez(run / f"replay_ep{args.ep}.npz", can_traj=traj, can_paths=np.array(can_paths), grip_q=np.array(gq),
         grip_names=np.array([env.dof_names[i] for i in GI]), state=np.array(sts),
         events=np.array([(e[0], e[3], e[4], e[5]) for e in events], dtype=object))


def short(p):
    return p.split("/")[-1] if "/World/robot" not in p else "/".join(p.split("/")[-2:])


out = {"replay_state_maxdiff_rad": dmax, "cans": []}
for i, cp in enumerate(can_paths):
    ev = [e for e in events if e[0] >= 0 and (e[1].startswith(cp) or e[2].startswith(cp))]
    rob = [e for e in ev if "/World/robot" in e[1] or "/World/robot" in e[2]]
    other = [e for e in ev if not ("/World/robot" in e[1] or "/World/robot" in e[2])]
    xy = traj[:, i, :2]; z = traj[:, i, 2]
    mv = np.where(np.linalg.norm(xy - xy[0], axis=1) > 0.005)[0]
    standing0 = z[0] > 0.06; fell = np.where(z < 0.06)[0] if standing0 else np.array([])
    parts = {}
    for e in rob:
        rc = e[3] if "/World/robot" in e[3] else e[4]
        parts.setdefault(short(rc), set()).add(e[0])
    others = {}
    for e in other:
        oc = e[2] if e[1].startswith(cp) else e[1]
        if not oc.startswith("/World/Table") and "Floor" not in oc:
            others.setdefault(short(oc), set()).add(e[0])
    first = min(rob, key=lambda e: e[0]) if rob else None
    out["cans"].append({
        "can": cp.split("/")[-1], "standing0": bool(standing0),
        "first_move_frame": int(mv[0]) - 1 if len(mv) else None,
        "fell_frame": int(fell[0]) - 1 if len(fell) else None,
        "moved_cm": round(float(np.linalg.norm(xy[-1] - xy[0])) * 100, 1),
        "first_robot_contact": None if first is None else {"frame": first[0], "robot_collider": short(first[3] if "/World/robot" in first[3] else first[4])},
        "robot_parts_frames": {k: [min(v), max(v), len(v)] for k, v in sorted(parts.items(), key=lambda kv: min(kv[1]))},
        "other_contacts_frames": {k: [min(v), max(v), len(v)] for k, v in others.items()},
    })
(run / f"contacts_ep{args.ep}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)
app.close()
