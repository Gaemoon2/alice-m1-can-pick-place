"""간단한 URDF 순기구학 (numpy). mimic 관절 지원. 단위 m, rad."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF = Path(__file__).resolve().parents[1] / "robot/alice_m1_both_crgp_v1.urdf"


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, a):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def tf(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T


class Robot:
    def __init__(self, path=URDF):
        root = ET.parse(path).getroot()
        self.root = root
        self.joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis"); mim = j.find("mimic"); lim = j.find("limit")
            self.joints[j.get("name")] = dict(
                type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                T0=tf(rpy_to_R(*rpy), xyz), axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [1, 0, 0],
                mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))) if mim is not None else None,
                limit=(float(lim.get("lower", -np.pi)), float(lim.get("upper", np.pi))) if lim is not None else None)
        self.child_of = {j["child"]: n for n, j in self.joints.items()}
        links = {l.get("name") for l in root.findall("link")}
        self.base = (links - set(self.child_of)).pop()

    def value(self, name, q):
        j = self.joints[name]
        if j["mimic"]:
            src, m, off = j["mimic"]; return m * self.value(src, q) + off
        return q.get(name, 0.0)

    def link_pose_batch(self, link, q, T_world_base=np.eye(4)):
        """q: {관절: 스칼라 또는 (N,) 배열} → (N,4,4)."""
        n = max([np.size(v) for v in q.values()] + [1])
        chain = []
        l = link
        while l != self.base:
            jn = self.child_of[l]; chain.append(jn); l = self.joints[jn]["parent"]
        T = np.broadcast_to(T_world_base, (n, 4, 4)).copy()
        for jn in reversed(chain):
            j = self.joints[jn]; T = T @ j["T0"]
            if j["type"] in ("revolute", "continuous"):
                a = np.broadcast_to(np.asarray(self.value_batch(jn, q), float), (n,))
                ax = np.asarray(j["axis"], float); ax = ax / np.linalg.norm(ax)
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R = np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)
                M = np.zeros((n, 4, 4)); M[:, :3, :3] = R; M[:, 3, 3] = 1
                T = T @ M
        return T

    def value_batch(self, name, q):
        j = self.joints[name]
        if j["mimic"]:
            src, m, off = j["mimic"]; return m * np.asarray(self.value_batch(src, q)) + off
        return q.get(name, 0.0)

    def link_pose(self, link, q, T_world_base=np.eye(4)):
        chain = []
        while link != self.base:
            n = self.child_of[link]; chain.append(n); link = self.joints[n]["parent"]
        T = T_world_base.copy()
        for n in reversed(chain):
            j = self.joints[n]; T = T @ j["T0"]
            if j["type"] in ("revolute", "continuous"):
                T = T @ tf(axis_angle(j["axis"], self.value(n, q)))
            elif j["type"] == "prismatic":
                T = T @ tf(t=np.asarray(j["axis"]) * self.value(n, q))
        return T
