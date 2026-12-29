"""기준 에피소드(scene.json reference_episode) 첫 프레임 vs 시뮬 head 카메라 렌더 비교 이미지.
~/isaacsim/python.sh sim_m1/scripts/render_compare.py [--placement measured|fitted] [--out sim_m1/results/compare_ref_frame0.png]
"""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--placement", default="measured", choices=["measured", "fitted", "fit1204"],
                help="베이스 배치: measured = 12-04 실측, fit1204 = 1204 녹화 프레임 피팅, fitted = 옛 1127 영상 피팅")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results/compare_ref_frame0.png"))
ap.add_argument("--no-cans", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--n-standing", type=int, default=4)
ap.add_argument("--real", help="비교할 실제 프레임(기본 기준 에피소드 첫 프레임)")
ap.add_argument("--q-json", help="해당 프레임 관절값 dict(rad). 없으면 scene.json 초기 자세")
ap.add_argument("--layout", default=None, help="고정 캔 배치 json (replay_layout_*.json, 실측). 없으면 무작위")
ap.add_argument("--grip", default=None, choices=["1127", "1204"], help="q-json r_gripper 단위 (없으면 1127)")
ap.add_argument("--background", action="store_true", help="배경 물체 켜기 (fit1204 배치면 1204 텍스처)")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 640, "height": 360})
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from env import AliceCanEnv, ROOT  # noqa: E402
from placement import PlacementParams  # noqa: E402
if args.layout:  # 실측 고정 배치 (run_act_sim.py --layout 과 같음)
    import json as _j
    import env as _E
    from placement import CanPose
    _lp = Path(args.layout); _lp = _lp if _lp.is_absolute() else ROOT.parent / _lp
    _poses = [CanPose(kind=c["kind"], variant=c["variant"], standing=c["standing"], x=c["x"], y=c["y"],
                      yaw=float(np.radians(c["yaw_deg"])), extra={"name": c["name"]}) for c in _j.loads(_lp.read_text())["cans"]]
    _E.sample = lambda *_a, **_k: _poses

if args.background:
    import env as _E2
    _E2.CFG["scene_objects_only"] = False
    if args.placement == "fit1204":
        _E2.CFG["background_baked"] = "background_baked_1204.json"
env = AliceCanEnv(app, placement=args.placement, grip=args.grip)
env.stage.SetTimeCodesPerSecond(30)
env.start()
import json  # noqa: E402
q_init = json.loads(Path(args.q_json).read_text()) if args.q_json else None
rgb, state = env.reset(PlacementParams(seed=args.seed, n_standing=args.n_standing), q_init=q_init)
ap_steps = int(__import__("os").environ.get("WARM", "20"))
for _ in range(ap_steps):
    rgb, state = env.step(np.array([env.q_hold[j] if j != "r_gripper" else (q_init or {}).get("r_gripper", env.q_hold["r_gripper"]) for j in
                                     ["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r", "r_gripper", "waist_y"]]))
real = cv2.imread(args.real or str(ROOT / "assets/textures/ref_frame0.png"))
assert rgb is not None, "no rgb"
sim = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out.with_name(out.stem + "_sim.png")), sim)
blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
edges = cv2.Canny(cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY), 60, 140)
ov = real.copy(); ov[edges > 0] = (0, 0, 255)
top = np.hstack([real, sim]); bot = np.hstack([blend, ov])
for img, txt in [(top[:, :640], "real"), (top[:, 640:], "sim"), (bot[:, :640], "50/50 blend"), (bot[:, 640:], "sim edges on real")]:
    cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(out), np.vstack([top, bot]))
print("state9", np.round(state, 3)); print("saved", out)
app.close()
