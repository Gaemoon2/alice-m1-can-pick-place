import unittest

import numpy as np

from hgdagger.arbiter import AdaptiveWindowConfig, TemporalEnsembler

C = 50


def chunk_at(t, close_at=None, open_v=0.7, decide=15):
    """t 에 만든 묶음: 팔 관절 0 은 t 값(새 묶음일수록 다름).
    그리퍼: close_at-decide 이전에 만든 묶음은 계속 벌림(아직 '잡자'는 판단 전), 이후 묶음은 close_at 부터 0."""
    a = np.zeros((C, 9))
    a[:, 0] = t
    g = np.full(C, open_v)
    if close_at is not None and t >= close_at - decide:
        g[np.arange(t, t + C) >= close_at] = 0.0
    a[:, 7] = g
    return a


def run(adaptive, T=200, close_at=100):
    e = TemporalEnsembler(C, 0.01, adaptive)
    out, wins = [], []
    for t in range(T):
        e.add(chunk_at(t, close_at))
        out.append(e.current()); wins.append(e.window)
        e.advance()
    return np.array(out), np.array(wins)


class TestAdaptiveWindow(unittest.TestCase):
    def test_off_is_unchanged(self):
        a, _ = run(None)
        e = TemporalEnsembler(C, 0.01)
        ref = []
        for t in range(200):
            e.add(chunk_at(t, 100)); ref.append(e.current()); e.advance()
        np.testing.assert_allclose(a, np.array(ref))

    def test_shrinks_before_grip_and_recovers(self):
        cfg = AdaptiveWindowConfig()
        _, w = run(cfg)
        self.assertEqual(w[60], C)                       # 먼 구간: 원래 창
        first_small = C + int(np.argmax(w[C:] < C))   # 처음 C 스텝은 묶음이 덜 쌓여 창이 작음
        self.assertTrue(100 - cfg.lookahead - 2 <= first_small <= 100)   # 파지 약 0.5 s 전부터 줄어듦
        self.assertEqual(w[110], cfg.w_small)
        self.assertEqual(w[-1], C)                       # 그리퍼 멈추고 hold 지나면 복귀

    def test_ramp_limits_step(self):
        _, w = run(AdaptiveWindowConfig(ramp=4))
        d = np.diff(w[C:])
        self.assertGreaterEqual(d.min(), -4)   # 줄 때 스텝당 4 이하
        self.assertLessEqual(d.max(), 1)       # 늘 때 스텝당 1 (새 묶음만)

    def test_no_backward_on_recover(self):
        # 팔 관절 0 은 새 묶음일수록 커지는 값: 복귀할 때 옛 묶음을 다시 섞으면 줄어든다
        a, _ = run(AdaptiveWindowConfig())
        self.assertGreaterEqual(np.diff(a[C:, 0]).min(), -1e-9)

    def test_grip_follows_faster(self):
        a0, _ = run(None); a1, _ = run(AdaptiveWindowConfig())
        # 그리퍼가 절반(0.35) 아래로 내려가는 시점: 적응 창이 더 빠름
        t0 = int(np.argmax(a0[:, 7] < 0.35)); t1 = int(np.argmax(a1[:, 7] < 0.35))
        self.assertLess(t1, t0)

    def test_hold_flicker_does_not_trigger(self):
        # 12/10 sim: 캔을 든 채 최신 묶음의 그리퍼가 0~0.12 로 흔들림 → 중간값(0.35)을 안 넘으니 창 유지
        e = TemporalEnsembler(C, 0.01, AdaptiveWindowConfig())
        rng = np.random.default_rng(0); ws = []
        for _ in range(300):
            a = np.zeros((C, 9)); a[:, 7] = rng.uniform(0, 0.12)
            e.add(a); e.current(); ws.append(e.window); e.advance()
        self.assertEqual(min(ws[C:]), C)


if __name__ == "__main__":
    unittest.main()
