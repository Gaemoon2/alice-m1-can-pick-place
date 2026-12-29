"""붙은 두 캔(12/11): 높은 검출 자르기 + 추적 중 번짐 자르기. GPU·ROS 없음."""
import types
import unittest

import numpy as np

from hgdagger.sam_input import SamInput, crop_tall, install_can_filters


def can(x, y0, y1, w=40, H=360, W=640):
    m = np.zeros((H, W), bool); m[y0:y1, x - w // 2:x + w // 2] = True; return m


RM = types.SimpleNamespace(centroid=lambda m: np.array([np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()]))


class TestCrop(unittest.TestCase):
    def test_single_can_untouched(self):
        m = can(450, 200, 261)                     # 61 px
        out, cut = crop_tall(m, 75, 62)
        self.assertFalse(cut); self.assertIs(out, m)

    def test_two_cans_keep_bottom(self):
        m = can(460, 183, 266)                     # 83 px (실기 5번째)
        out, cut = crop_tall(m, 75, 62)
        ys = np.nonzero(out.any(1))[0]
        self.assertTrue(cut); self.assertEqual(ys[-1], 265); self.assertEqual(ys[-1] - ys[0] + 1, 62)

    def test_lying_can_untouched(self):
        m = can(450, 230, 270, w=70)
        self.assertFalse(crop_tall(m, 75, 62)[1])

    def test_filters_on_pick_can(self):
        rm = types.SimpleNamespace(centroid=RM.centroid, pick_can=lambda dets, *a, **k: list(dets))
        st = install_can_filters(rm, left_x=250, max_h=75, keep_h=62)
        dets = [dict(mask=can(80, 200, 260), cls="can_stand"), dict(mask=can(460, 183, 266), cls="can_stand"),
                dict(mask=can(400, 200, 258), cls="can_stand")]
        out = rm.pick_can(dets, None, None, [], "all", "free")
        self.assertEqual(len(out), 2)                          # 왼쪽 것 빠짐
        self.assertEqual(int(np.nonzero(out[0]["mask"].any(1))[0][0]), 266 - 62)
        self.assertIs(out[1]["mask"], dets[2]["mask"])
        self.assertEqual(st["n_crop"], 1)
        install_can_filters(rm, left_x=250, max_h=75)           # 두 번 설치해도 한 번만 걸림
        self.assertEqual(len(rm.pick_can(dets, None, None, [], "all", "free")), 2)


class FakeMasker:
    def __init__(self, seq):
        self.seq, self.i, self.masks = seq, 0, (None, None)

    def reset(self):
        pass

    def step(self, bgr, s):
        jaw, c, ev = self.seq[self.i]; self.i += 1
        self.masks = (jaw, c)
        out = np.zeros_like(bgr)
        for m in self.masks:
            out[m] = bgr[m]
        return out, dict(event=ev, masked=True, phase="tracking")


class TestGrow(unittest.TestCase):
    def test_leak_clipped_and_normal_kept(self):
        jaw = can(560, 280, 340, w=30)
        c0 = can(460, 205, 266)
        leak = c0 | can(470, 140, 205)                         # 위쪽 캔으로 번짐 (면적 2배)
        moved = can(463, 205, 266)                             # 조금 움직임 (정상)
        sam = SamInput(".", masker=FakeMasker([(jaw, c0, "base: x"), (jaw, moved, None), (jaw, leak, None)]))
        rgb = np.full((360, 640, 3), 200, np.uint8)
        sam.step(rgb, np.zeros(19), 0.0)
        o2, i2 = sam.step(rgb, np.zeros(19), 0.1)
        self.assertNotIn("grow_clip", i2)
        self.assertTrue((o2.max(2) > 0)[moved].all())
        o3, i3 = sam.step(rgb, np.zeros(19), 0.2)
        self.assertIn("grow_clip", i3)
        vis = o3.max(2) > 0
        self.assertTrue(vis[c0].all())                          # 원래 캔은 보임
        self.assertFalse(vis[150:180].any())                    # 번진 위쪽은 검정
        self.assertTrue(vis[jaw].all())                         # 집게는 그대로
        self.assertEqual(sam.fix_stats["n_grow_clip"], 1)


if __name__ == "__main__":
    unittest.main()
