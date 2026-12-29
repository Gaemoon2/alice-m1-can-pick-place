"""SAM 화면: 왼쪽 카메라 원본 | 오른쪽 정책 입력(마스크) — 노드와 별도 프로세스 (12/11). 명령 발행 없음, GPU 안 씀.

  Orin 모니터:  ~/hgdagger/run_viewer.sh            (DISPLAY 기본 :0, VNC 는 DISPLAY=:2)
  직접:         python3 sam_viewer.py [--scale 1.0] [--hz 15]

구독: /aeirobot/alice/vr/left_image (원본), /crashlab/hgdagger/policy_image (노드 마스커 스레드가 마스크마다 발행,
header.stamp = 원본 촬영 시각, frame_id = 상태 JSON). 둘 다 로봇 시계라 '마스크 지연' = 최신 원본 stamp − 마스크 stamp.
노드가 SAM 모델 + 실행(③) 단계일 때만 오른쪽이 갱신된다 (그 전에는 '마스크 없음').
키: q / Esc = 종료 (이 창만; 노드는 그대로).
"""
import argparse
import json
import time

import cv2
import numpy as np

RAW = "/aeirobot/alice/vr/left_image"
VIEW = "/crashlab/hgdagger/policy_image"


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def put(img, text, y, color=(0, 255, 255)):
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    rclpy.init()
    node = Node("crashlab_sam_viewer")
    st = dict(raw=None, raw_t=None, raw_rx=None, view=None, view_t=None, view_rx=None, info={}, n_view=0, last_ev="")

    def on_raw(m):
        st["raw"], st["raw_t"], st["raw_rx"] = bytes(m.data), stamp(m), time.time()

    def on_view(m):
        st["view"], st["view_t"], st["view_rx"] = bytes(m.data), stamp(m), time.time()
        st["n_view"] += 1
        try:
            st["info"] = json.loads(m.header.frame_id or "{}")
        except ValueError:
            st["info"] = {}
        if st["info"].get("event"):
            st["last_ev"] = st["info"]["event"]

    node.create_subscription(CompressedImage, RAW, on_raw, qos_profile_sensor_data)
    node.create_subscription(CompressedImage, VIEW, on_view, 5)
    win = "SAM view: raw | policy input (q = close)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, int(1280 * a.scale), int(360 * a.scale))
    H, W = 360, 640
    blank = np.zeros((H, W, 3), np.uint8)
    last = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.005)
            now = time.time()
            if now - last < 1.0 / a.hz:
                continue
            last = now
            raw = cv2.imdecode(np.frombuffer(st["raw"], np.uint8), 1) if st["raw"] else None
            view = cv2.imdecode(np.frombuffer(st["view"], np.uint8), 1) if st["view"] else None
            L = raw if raw is not None and raw.shape[:2] == (H, W) else (cv2.resize(raw, (W, H)) if raw is not None else blank.copy())
            R = view if view is not None else blank.copy()
            L, R = L.copy(), R.copy()
            info = st["info"]
            sel = info.get("sel")
            if view is not None:
                for p in info.get("pts") or []:                                          # 후보 캔(가장 아래 점) 노랑
                    cv2.circle(L, (int(p[0]), int(p[1])), 4, (0, 255, 255), -1)
                if sel:
                    cv2.circle(L, (int(sel[0]), int(sel[1])), 6, (0, 0, 255), -1)      # 고른 캔 빨강
            put(L, "RAW" + ("" if raw is not None else "  (no image)"), 18)
            if view is None:
                put(R, "no mask yet (SAM model + RUN only)", 18, (0, 200, 255))
            else:
                lag = (st["raw_t"] - st["view_t"]) if st["raw_t"] else float("nan")
                stale = now - st["view_rx"]
                col = (0, 255, 0) if info.get("masked") else (0, 255, 255)
                put(R, ("CHECK DETECTION (not tracking yet) " if info.get("probe") else "POLICY INPUT ")
                       + f"{info.get('phase', '?')}{' [MASK]' if info.get('masked') else ' [raw]'}"
                       + (" DENT(red)" if info.get("dent") else "") + "  "
                       f"masker {info.get('ms', '?')} ms", 18, col)
                put(R, f"mask lag {lag * 1e3:.0f} ms  (no update {stale:.1f} s)  n={st['n_view']}", 38,
                    (0, 0, 255) if stale > 1.0 else (255, 255, 255))
                if st["last_ev"]:
                    put(R, st["last_ev"][:70], H - 10)
            img = np.hstack([L, R])
            if a.scale != 1.0:
                img = cv2.resize(img, None, fx=a.scale, fy=a.scale)
            cv2.imshow(win, img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    except Exception as e:                       # 터미널이 끊겨 rclpy 가 먼저 종료된 경우 (ExternalShutdownException)
        if type(e).__name__ != "ExternalShutdownException":
            raise
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
