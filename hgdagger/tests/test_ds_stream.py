"""Data Studio 카메라 스트리밍 자동 켜기 — 가짜 HTTP·시계."""
import json
import unittest

from hgdagger.ds_stream import base_from_status_url, ensure_camera_stream


class Clock:
    def __init__(self): self.t = 0.0
    def now(self): return self.t
    def sleep(self, d): self.t += d


def recs(running):
    return json.dumps({"recorders": [{"key": "motion", "running": False}, {"key": "camera", "running": running}]})


class TestDsStream(unittest.TestCase):
    def run_case(self, image_after=None, running=False, start_resp=(200, "{}")):
        c = Clock(); calls = []; msgs = []

        def http(m, url, timeout):
            calls.append((m, url))
            if m == "GET":
                return 200, recs(running)
            return start_resp
        img = lambda: image_after is not None and c.t >= image_after
        r = ensure_camera_stream("B", img, say=msgs.append, http=http, sleep=c.sleep, clock=c.now)
        return r, calls, msgs

    def test_base_url(self):
        self.assertEqual(base_from_status_url("http://127.0.0.1:8000/api/collection/status"), "http://127.0.0.1:8000/api/collection")

    def test_image_already_no_http(self):
        r, calls, _ = self.run_case(image_after=0.0)
        self.assertEqual(r, "already"); self.assertEqual(calls, [])

    def test_starts_camera_recorder_only(self):
        r, calls, _ = self.run_case(image_after=5.0)
        self.assertEqual(r, "started")
        self.assertEqual(calls, [("GET", "B/recorders"), ("POST", "B/recorders/camera/start")])
        self.assertFalse(any("takeover" in u for _, u in calls))

    def test_busy_never_takeover(self):
        busy = (409, json.dumps({"detail": {"code": "camera_busy", "message": "SLAM 이 카메라 사용 중", "can_takeover": True}}))
        r, calls, msgs = self.run_case(start_resp=busy)
        self.assertEqual(r, "busy")
        self.assertFalse(any("takeover" in u for _, u in calls))
        self.assertTrue(any("넘겨받지 않음" in m for m in msgs))

    def test_running_but_no_image_waits_no_post(self):
        r, calls, _ = self.run_case(running=True)
        self.assertEqual(r, "started_no_image")
        self.assertEqual([m for m, _ in calls], ["GET"])
