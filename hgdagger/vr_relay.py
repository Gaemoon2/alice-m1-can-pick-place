"""Quest 앱(Aeirobot Teleop Lite) ↔ Isaac 시뮬 중계 — 벤더 컨테이너(sim-ros, ROS jazzy)에서 돈다.

경로: Quest 앱 --TCP 10000--> ros_tcp_endpoint --ROS(도메인 77)--> 이 노드 --TCP 127.0.0.1:10101--> run_hgdagger_sim.py --vr
벤더 VR IK 노드(aeirobot_vr)는 이 PC 라이선스(crash_lab)로 실행이 막혀 있어 쓰지 않는다. 손 pose → 관절은 시뮬 쪽 IK(sim_m1/sim/arm_ik.py).

앱이 보내는 것 (2026-12-15 실측, 앱 0.0.5 · Quest 2 · 맨손 추적):
- /aeirobot/teleop/human_pose (tf2_msgs/TFMessage) root→pelvis→chest→head, chest→{left,right}_shoulder→elbow→wrist→hand.
  root 좌표 = x 앞, y 왼쪽, z 위 (로봇 base_footprint 와 같은 규약). ~115 Hz (status 를 받아야 이 속도, 없으면 ~5 Hz).
- /aeirobot/teleop/{left,right}_hand (Float32MultiArray 6개, 0 = 굽힘 ~ 1000 = 폄). [0,1] 엄지, [2] 검지, [3] 중지, [4] 약지, [5] 새끼.
  컨트롤러를 쥐면 값이 안 변한다 → 맨손으로 쓴다.
- /aeirobot/teleop/onoff (Bool) 는 등록만 되고 Y·메뉴로는 오지 않았다 → 왼손 주먹 0.5 s 를 켜기/끄기로 쓴다 (onoff 가 오면 그것도 센다).
앱이 받는 것: /aeirobot/teleop/status (Int32, 1 off · 2 켜는 중 · 3 on), /aeirobot/alice/vr/{left,right}_image (CompressedImage jpeg).

실행: hgdagger/run_vr_relay.sh (컨테이너로 복사 후 실행)
"""
import argparse
import threading
import time
from multiprocessing.connection import Listener

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, Float32MultiArray, Int32
from tf2_msgs.msg import TFMessage

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=10101)
ap.add_argument("--fist-close", type=float, default=250.0, help="왼손 네 손가락 평균이 이 값 아래면 주먹")
ap.add_argument("--fist-open", type=float, default=600.0, help="이 값 위로 펴야 다음 토글 가능")
ap.add_argument("--fist-hold", type=float, default=0.5, help="주먹 유지 시간 (s) → 토글 1회")
ap.add_argument("--fist-cooldown", type=float, default=1.0, help="토글 뒤 이 시간(s) 동안 다음 토글 무시 (연달아 켜졌다 꺼짐 방지)")
args = ap.parse_args()

BE = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Relay(Node):
    def __init__(self):
        super().__init__("hg_vr_relay")
        self.lock = threading.Lock()
        self.hand = None            # (p[3], R[3x3]) 오른손, root 좌표
        self.t_pose = 0.0
        self.n_pose = 0
        self.r_fing = None
        self.l_fing = None
        self.toggles = 0            # 왼손 주먹 토글 횟수
        self.app_onoff = 0          # 앱 onoff 메시지 수 (오면)
        self.app_onoff_last = None
        self._fist_t = None
        self._armed = True
        self._t_toggle = 0.0
        self.last_frame = None      # 시뮬이 보낸 마지막 영상 (BGR) — 10 Hz 로 주먹 표시를 덧그려 다시 보낸다
        self.status = 1
        self.sim_connected = False
        self.create_subscription(TFMessage, "/aeirobot/teleop/human_pose", self.on_pose, BE)
        self.create_subscription(Float32MultiArray, "/aeirobot/teleop/right_hand", lambda m: self.on_fing(m, "r"), BE)
        self.create_subscription(Float32MultiArray, "/aeirobot/teleop/left_hand", lambda m: self.on_fing(m, "l"), BE)
        self.create_subscription(Bool, "/aeirobot/teleop/onoff", self.on_onoff, 10)
        self.p_status = self.create_publisher(Int32, "/aeirobot/teleop/status", 10)
        self.p_img = [self.create_publisher(CompressedImage, f"/aeirobot/alice/vr/{s}_image", BE) for s in ("left", "right")]
        self.create_timer(0.1, self.tick_status)
        self.create_timer(0.1, self.tick_image)
        self._last_img_t = 0.0
        img = np.full((360, 640, 3), 60, np.uint8)
        cv2.putText(img, "waiting for sim (run_hgdagger_sim --vr)", (30, 190), 0, 0.8, (255, 255, 255), 2)
        self._idle_jpg = cv2.imencode(".jpg", img)[1].tobytes()

    def on_pose(self, m):
        d = {}
        for tf in m.transforms:
            tr, ro = tf.transform.translation, tf.transform.rotation
            T = np.eye(4); T[:3, :3] = quat_to_R(ro.x, ro.y, ro.z, ro.w); T[:3, 3] = (tr.x, tr.y, tr.z)
            d[tf.child_frame_id] = (tf.header.frame_id, T)
        if "right_hand" not in d:
            return
        T = np.eye(4); c = "right_hand"; n = 0
        while c in d and n < 20:
            p, Tl = d[c]; T = Tl @ T; c = p; n += 1
        if c != "root":
            return
        with self.lock:
            self.hand = (T[:3, 3].copy(), T[:3, :3].copy()); self.t_pose = time.time(); self.n_pose += 1

    def on_fing(self, m, side):
        v = list(m.data)
        if len(v) < 6:
            return
        now = time.time()
        with self.lock:
            if side == "r":
                self.r_fing = v
                return
            self.l_fing = v
            closed = float(np.mean(v[2:6]))
            if closed < args.fist_close and self._armed and now - self._t_toggle >= args.fist_cooldown:
                if self._fist_t is None:
                    self._fist_t = now
                elif now - self._fist_t >= args.fist_hold:
                    self.toggles += 1; self._armed = False; self._fist_t = None; self._t_toggle = now
                    self.get_logger().info(f"left fist → toggle #{self.toggles}")
            else:
                self._fist_t = None
                if closed > args.fist_open:
                    self._armed = True

    def on_onoff(self, m):
        with self.lock:
            self.app_onoff += 1; self.app_onoff_last = bool(m.data)
        self.get_logger().info(f"app onoff {m.data}")

    def tick_status(self):
        with self.lock:
            s = self.status if self.sim_connected else 1
        self.p_status.publish(Int32(data=int(s)))

    def tick_image(self):
        """10 Hz: 마지막 시뮬 영상 + 주먹 진행 막대·토글 알림 (시뮬이 느려도 즉시 보이게)."""
        now = time.time()
        with self.lock:
            frame = self.last_frame if (self.sim_connected and now - self._last_img_t < 3.0) else None
            fist_t, t_tog, n = self._fist_t, self._t_toggle, self.toggles
        if frame is None:
            self.publish_jpeg(self._idle_jpg)
            return
        img = frame.copy()
        if fist_t is not None:                       # 주먹 쥐는 중: 막대가 차면 토글
            r = min(1.0, (now - fist_t) / args.fist_hold)
            cv2.rectangle(img, (170, 300), (470, 325), (255, 255, 255), 2)
            cv2.rectangle(img, (172, 302), (172 + int(296 * r), 323), (0, 200, 255), -1)
            cv2.putText(img, "LEFT FIST", (250, 292), 0, 0.7, (0, 200, 255), 2)
        if now - t_tog < 1.0 and n > 0:               # 방금 토글됨
            cv2.putText(img, f"TOGGLE #{n}", (190, 200), 0, 1.6, (0, 0, 0), 8)
            cv2.putText(img, f"TOGGLE #{n}", (190, 200), 0, 1.6, (0, 220, 255), 3)
        self.publish_jpeg(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())

    def publish_jpeg(self, jpg):
        m = CompressedImage(format="jpeg", data=jpg); m.header.stamp = self.get_clock().now().to_msg()
        for p in self.p_img:
            p.publish(m)

    def state(self):
        now = time.time()
        with self.lock:
            h = self.hand
            return dict(t=now, pose_age=(now - self.t_pose) if h is not None else 1e9, n_pose=self.n_pose,
                        p=(h[0].tolist() if h else None), R=(h[1].tolist() if h else None),
                        r_fing=self.r_fing, l_fing=self.l_fing, toggles=self.toggles,
                        app_onoff=self.app_onoff, app_onoff_last=self.app_onoff_last)


def serve(node: Relay):
    lis = Listener(("127.0.0.1", args.port), authkey=b"hgvr")
    node.get_logger().info(f"sim 연결 대기 127.0.0.1:{args.port}")
    while rclpy.ok():
        conn = lis.accept()
        with node.lock:
            node.sim_connected = True
        node.get_logger().info("sim 연결됨")
        try:
            while True:
                msg = conn.recv()               # ("tick", jpeg bytes | None, status int)
                if msg[0] == "close":
                    break
                _, jpg, status = msg
                with node.lock:
                    node.status = int(status)
                if jpg:
                    f = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if f is not None:
                        with node.lock:
                            node.last_frame = f; node._last_img_t = time.time()
                conn.send(node.state())
        except (EOFError, ConnectionResetError, BrokenPipeError):
            pass
        with node.lock:
            node.sim_connected = False
        node.get_logger().info("sim 연결 끊김")
        conn.close()


def main():
    rclpy.init()
    node = Relay()
    threading.Thread(target=serve, args=(node,), daemon=True).start()
    rclpy.spin(node)


if __name__ == "__main__":
    main()
