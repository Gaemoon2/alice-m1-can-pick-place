"""Data Studio 카메라 스트리밍 자동 켜기 (12/11).

Data Studio 의 '카메라 스트리밍' = `camera` 기록기(camera_recorder: ZED + 좌/우 프리뷰 발행 = /aeirobot/alice/vr/left_image).
웹 화면과 같은 API (Data Studio 프런트 assets/index-*.js 에서 확인):
  GET  /api/collection/recorders            → recorders[key=camera].running, camera 사용 중이면 camera_busy
  POST /api/collection/recorders/camera/start
  POST /api/collection/camera/takeover      ← 다른 프로그램(SLAM 등)의 카메라를 끊는다. **여기서는 절대 부르지 않음**
노드 시작 후 영상이 wait_s(0.5 s) 안에 안 들어오면 camera 기록기만 켠다. 카메라를 다른 프로그램이 쓰고 있으면 알리기만 한다.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


def _http(method, url, timeout):
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def base_from_status_url(status_url: str) -> str:
    """http://127.0.0.1:8000/api/collection/status → http://127.0.0.1:8000/api/collection"""
    return status_url.rsplit("/", 1)[0]


def ensure_camera_stream(base, image_ok, wait_s=0.5, settle_s=10.0, say=print, http=_http, sleep=time.sleep, clock=time.time):
    """image_ok(): 최근 영상이 들어오는지. → 결과 문자열 ('already' | 'started' | 'started_no_image' | 'busy' | 'error: …')"""
    t0 = clock()
    while clock() - t0 < wait_s:
        if image_ok():
            return "already"
        sleep(0.2)
    try:
        code, body = http("GET", f"{base}/recorders", 40.0)       # 이 응답이 느릴 때가 있음(12/4 기록: 30–40 s)
        rec = {r.get("key"): r for r in json.loads(body).get("recorders", [])} if code == 200 else {}
    except Exception as e:
        say(f"[DS] 기록기 목록 못 읽음: {type(e).__name__}: {e} → Data Studio 에서 카메라 스트리밍을 직접 켜세요")
        return f"error: {e}"
    cam = rec.get("camera")
    if cam is None:
        say(f"[DS] camera 기록기 없음 (HTTP {code}) → 직접 켜세요")
        return "error: no camera recorder"
    if not cam.get("running"):
        say("[DS] 영상 없음 → Data Studio 카메라 기록기(스트리밍) 켬")
        try:
            code, body = http("POST", f"{base}/recorders/camera/start", 30.0)
        except Exception as e:
            say(f"[DS] 켜기 실패: {type(e).__name__}: {e}")
            return f"error: {e}"
        if code != 200:
            detail = body
            try:
                detail = json.loads(body).get("detail", body)
            except ValueError:
                pass
            if isinstance(detail, dict) and detail.get("code") == "camera_busy":
                say(f"[DS] 카메라를 다른 프로그램이 쓰는 중: {detail.get('message') or detail.get('owner_label')} "
                    "— 자동으로 넘겨받지 않음(그쪽 SLAM 등이 멈춤). 필요하면 Data Studio 화면에서 직접")
                return "busy"
            say(f"[DS] 켜기 실패 HTTP {code}: {str(detail)[:200]}")
            return f"error: HTTP {code}"
    else:
        say("[DS] camera 기록기는 켜져 있는데 영상이 안 들어옴 — 잠시 기다림")
    t1 = clock()
    while clock() - t1 < settle_s:
        if image_ok():
            say(f"[DS] 영상 들어옴 ({clock() - t1:.1f} s)")
            return "started"
        sleep(0.2)
    say(f"[DS] {settle_s:.0f} s 지나도 영상 없음 → Data Studio 화면 확인")
    return "started_no_image"
