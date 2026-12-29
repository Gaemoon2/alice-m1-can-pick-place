"""1204 녹화(테스트·학습) 첫 프레임으로 로봇 베이스 배치(dx, dy, yaw)를 박스 실루엣 IoU 로 피팅 (2026-12-08).

fit_base_multi.py 의 방법(노란 박스 실루엣 vs 박스 투영)을 그대로 쓰고, 데이터 읽기만 1204 형식으로 바꾼다.
- 1204 state 19축에는 머리가 없다 → head_p 38°(녹화 설정값), head_y 0 을 넣는다.
- 그리퍼 1204 규약(+ = 열림): r_new/l_new_input_bevel_joint = +r/l_gripper.
- 박스 위치는 scene.json box.corner_xy (실측) 고정. 결과 = "박스 대비 로봇 위치".
- 파일을 덮어쓰지 않는다 (base_placement.json 그대로). 결과: results/base_fit_1204.json, .jpg

.venv/bin/python sim_m1/tools/fit_base_1204.py [--test-episodes 0 1] [--train-episodes 2 ... 23]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import fit_base_multi as F  # noqa: E402
from project_overlay import CFG, camera  # noqa: E402
from urdf_fk import Robot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "gyeongmun/data"
SETS = {"test": DATA / "pickplace_1204_test", "train": DATA / "pickplace_1204_real_trim"}
HEAD_P_DEG = 38.0


def make_frame0(ds: Path):
    names = json.loads((ds / "meta/info.json").read_text())["features"]["observation.state"]["names"][0]

    def frame0(ep):
        cap = cv2.VideoCapture(str(ds / f"videos/chunk-000/observation.images.left_view/episode_{ep:06d}.mp4"))
        ok, f = cap.read(); cap.release(); assert ok, (ds, ep)
        s = pd.read_parquet(ds / f"data/chunk-000/episode_{ep:06d}.parquet")["observation.state"].iloc[0]
        q = dict(zip(names, map(float, s)))
        q["head_p"] = np.radians(HEAD_P_DEG); q["head_y"] = 0.0
        q["r_new_input_bevel_joint"] = q["r_gripper"]
        if "l_gripper" in q:
            q["l_new_input_bevel_joint"] = q["l_gripper"]
        return f, q
    return frame0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-episodes", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--train-episodes", type=int, nargs="*", default=list(range(2, 24)))
    a = ap.parse_args()
    robot = Robot(); K = camera(CFG); P = F.box_corners()
    meas = np.array(CFG["robot"]["corner_xy"]) * 100
    out, tiles = {}, []
    for key, eps in (("test", a.test_episodes), ("train", a.train_episodes)):
        if not eps:
            continue
        F.frame0 = make_frame0(SETS[key])  # fit() 가 모듈 전역 frame0 을 부른다
        rows = []
        for ep in eps:
            r, vis = F.fit(ep, robot, K, P); r["set"] = key; rows.append(r)
            cv2.putText(vis, key, (8, 44), 0, 0.55, (0, 0, 255), 2)
            tiles.append(cv2.resize(vis, (480, 270)))
            print(json.dumps(r, ensure_ascii=False), flush=True)
        C = np.array([r["corner_cm"] for r in rows]); Y = np.array([r["yaw_deg"] for r in rows])
        out[key] = dict(episodes=rows, corner_mean_cm=C.mean(0).round(1).tolist(), corner_std_cm=C.std(0).round(1).tolist(),
                        yaw_mean_deg=round(float(Y.mean()), 2), yaw_std_deg=round(float(Y.std()), 2),
                        iou_mean=round(float(np.mean([r["iou"] for r in rows])), 3),
                        diff_mean_minus_measured_cm=(C.mean(0) - meas).round(1).tolist())
        print(key, json.dumps({k: v for k, v in out[key].items() if k != "episodes"}, ensure_ascii=False), flush=True)
    out["measured_corner_cm"] = meas.round(1).tolist(); out["measured_yaw_deg"] = CFG["robot"]["yaw_deg"]
    (ROOT / "results/base_fit_1204.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(ROOT / "results/base_fit_1204.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main()
