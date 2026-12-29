"""FK + 핀홀 투영으로 테이블·박스 윤곽을 실제 head 프레임 위에 그려 카메라/로봇 배치를 검증한다.

Usage: .venv/bin/python sim_m1/tools/project_overlay.py <frame.jpg> <out.jpg> [--yaw-deg 90] [--dx 0] [--dy 0] [--dz 0]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from urdf_fk import Robot, rpy_to_R, tf  # noqa: E402

CFG = json.loads((Path(__file__).resolve().parents[1] / "config/scene.json").read_text())


def base_pose(cfg, yaw_deg=None, dx=0, dy=0, dz=0, corner_xy=None):
    """베이스 외곽의 +y(테이블 쪽) 왼쪽 모서리 = corner_xy (기본 scene.json robot.corner_xy = 2026-12-04 실측).
    base_link 외곽 사각형은 URDF collision에서 계산.
    옛 영상 피팅(base_placement.json)은 corner_xy=FIT["corner_xy_m"] 로 직접 넘길 것 — base_dx_m/base_dy_m 은
    옛 scene.json 값 (0.40, -0.04) 기준 오프셋이라 scene.json 을 바꾼 뒤로는 쓰면 안 된다."""
    r = cfg["robot"]
    yaw = np.radians(r["yaw_deg"] if yaw_deg is None else yaw_deg)
    fx, bx, hy = r["base_front_x"], r["base_back_x"], r["base_half_y"]  # base_link 좌표 외곽
    # 로봇 정면(+x_base)이 world yaw 방향. 정면 쪽 왼쪽(+y_base) 모서리
    corner_local = np.array([fx, hy, 0.0])
    R = rpy_to_R(0, 0, yaw)
    origin_xy = np.array(r["corner_xy"] if corner_xy is None else corner_xy) - (R @ corner_local)[:2]
    # 반환값은 URDF 루트(base_footprint) 포즈. base_link = footprint + base_joint(z -0.127)
    z = cfg["floor_z"] + r["base_link_height"] - r["base_joint_z"]
    return tf(R, [origin_xy[0] + dx, origin_xy[1] + dy, z + dz])


def camera(cfg):
    c = cfg["camera"]
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    return K


def project(K, T_world_cam, P):
    P = np.c_[P, np.ones(len(P))]
    pc = (np.linalg.inv(T_world_cam) @ P.T)[:3]
    ok = pc[2] > 0.01
    uv = (K @ pc)[:2] / pc[2]
    return uv.T, ok


def lines(cfg):
    t = cfg["table"]; b = cfg["box"]
    X, Y = t["size_x"], t["size_y"]
    segs = {"table": [((0, 0, 0), (X, 0, 0)), ((X, 0, 0), (X, Y, 0)), ((X, Y, 0), (0, Y, 0)), ((0, Y, 0), (0, 0, 0))]}
    x0, y0 = b["corner_xy"]; L, W, H = b["outer_x"], b["outer_y"], b["height"]
    top = [(x0, y0, H), (x0 + L, y0, H), (x0 + L, y0 + W, H), (x0, y0 + W, H)]
    segs["box"] = [(top[i], top[(i + 1) % 4]) for i in range(4)]
    # 칸막이 (위에서 본 중심선)
    m = (b["outer_x"] - b["inner_x"]) / 2; ix0 = x0 + m; iy0 = y0 + (b["outer_y"] - b["inner_y"]) / 2
    xs = [ix0 + b["slot_x"][0], ix0 + b["slot_x"][0] + b["slot_x"][1] + b["divider"]]
    segs["box"] += [((x + b["divider"] / 2, iy0, H), (x + b["divider"] / 2, iy0 + b["inner_y"], H)) for x in xs]
    segs["box"] += [((ix0, iy0 + b["inner_y"] / 2, H), (ix0 + b["inner_x"], iy0 + b["inner_y"] / 2, H))]
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame"); ap.add_argument("out")
    ap.add_argument("--state-json", help="관절값 dict(rad). 없으면 config의 initial_pose")
    ap.add_argument("--yaw-deg", type=float); ap.add_argument("--dx", type=float, default=0)
    ap.add_argument("--dy", type=float, default=0); ap.add_argument("--dz", type=float, default=0)
    a = ap.parse_args()
    q = json.loads(Path(a.state_json).read_text()) if a.state_json else CFG["robot"]["initial_pose_rad"]
    robot = Robot()
    Tb = base_pose(CFG, a.yaw_deg, a.dx, a.dy, a.dz)
    Tc = robot.link_pose(CFG["camera"]["link"], q, Tb)
    K = camera(CFG)
    img = cv2.imread(a.frame)
    colors = {"table": (0, 0, 255), "box": (255, 0, 255)}
    for name, segs in lines(CFG).items():
        for p0, p1 in segs:
            P = np.linspace(p0, p1, 50)
            uv, ok = project(K, Tc, P)
            pts = uv[ok].round().astype(int)
            for i in range(len(pts) - 1):
                cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), colors[name], 1, cv2.LINE_AA)
    cv2.imwrite(a.out, img)
    print("camera pos (world, m)", Tc[:3, 3].round(4), "base", Tb[:3, 3].round(4))


if __name__ == "__main__":
    main()
