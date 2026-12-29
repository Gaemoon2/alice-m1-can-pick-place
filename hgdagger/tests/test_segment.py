import unittest

import numpy as np

from hgdagger.segment import SegParams, segment_episode
from hgdagger.tests.test_loop import run

DT = 1 / 30


class TestSegment(unittest.TestCase):
    def test_trim_and_lengths(self):
        # 3 s on → 8 s off(사람). status=3 은 6 s. 앞 트림 → 6.3 s, 뒤 트림 0.2 s
        _, L = run([(3.0, "on", None), (8.0, "off", None)], seconds=10)
        n = sum(1 for l in L if l["k"] == "tick")
        segs = segment_episode(L, n, SegParams())
        self.assertEqual(len(segs), 1)
        s, e, info = segs[0]
        self.assertAlmostEqual(s * DT, 6.3, delta=0.12)
        self.assertAlmostEqual(e * DT, 8.0 - 0.2, delta=0.07)
        on = SegParams(front="on", front_s=0.5)
        s2, _, _ = segment_episode(L, n, on)[0]
        self.assertAlmostEqual(s2 * DT, 3.5, delta=0.07)

    def test_short_dropped(self):
        _, L = run([(3.0, "on", None), (6.5, "off", None)], seconds=8)   # status3 6 s → 6.3–6.3 s: 너무 짧음
        n = sum(1 for l in L if l["k"] == "tick")
        self.assertEqual(segment_episode(L, n, SegParams()), [])

    def test_autooff_segment_split_at_stop(self):
        # 개입 중 자동 off → 그 이후 프레임은 human=False; 구간은 off 직전까지, 뒤 트림 적용
        _, L = run([(1.0, "on", None), (7.0, "autooff", None)], seconds=9)
        n = sum(1 for l in L if l["k"] == "tick")
        segs = segment_episode(L, n, SegParams())
        self.assertEqual(len(segs), 1)
        self.assertLessEqual(segs[0][1] * DT, 7.0)


if __name__ == "__main__":
    unittest.main()
