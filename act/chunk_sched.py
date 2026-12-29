"""실물 조건(낮은 이미지 주기 + 추론 지연)에서 액션 청크를 쓰는 방식 (2026-12-11, 시뮬 비교용).

제어는 매 스텝(30 Hz), 청크는 이미지가 들어올 때만 생긴다.
- add(t_img, chunk, masked): 시각 t_img 이미지로 만든 청크. delay 스텝 뒤에야 쓸 수 있다 (추론·SAM 지연).
  청크 인덱스 i 는 시각 t_img + i 의 액션 → 지연 동안 지난 앞부분은 자연히 건너뛴다 (시각 기준 인덱싱).
- action(now): 지금 쓸 수 있는 청크들로 시각 now 의 액션.
  ensemble: ACT temporal ensembling (가장 오래된 것 가중치 큼, exp(-k·i)). 지금 기본 방식을 그대로 낮은 주기에 적용
  latest  : 가장 최신 청크만. 새 청크로 바뀐 뒤 xfade 스텝 동안 이전 청크 예측에서 선형 전환
  recent  : 최근 recent_n 개 청크를 최신 가중치로 평균 (exp(-lam·rank), rank 0 = 최신).
            가장 최신 청크와 SAM 화면 모드(마스크/원본)가 다른 청크는 뺀다
"""
import numpy as np


class ChunkScheduler:
    def __init__(self, C, mode="latest", delay=0, k=0.01, xfade=3, recent_n=3, lam=1.0):
        assert mode in ("ensemble", "latest", "recent")
        self.C, self.mode, self.delay, self.k, self.xfade, self.recent_n, self.lam = C, mode, delay, k, xfade, recent_n, lam
        self.pending, self.avail = [], []   # (t_avail, t_img, chunk, masked)

    def add(self, t_img, chunk, masked=None):
        self.pending.append((t_img + self.delay, t_img, np.asarray(chunk, np.float32), masked))

    def _pred(self, c, now):
        i = now - c[1]
        return c[2][i] if 0 <= i < self.C else None

    def action(self, now):
        for c in [c for c in self.pending if c[0] <= now]:
            self.pending.remove(c); self.avail.append(c)
        self.avail = [c for c in self.avail if now - c[1] < self.C]   # 다 쓴 청크 버림
        self.avail.sort(key=lambda c: c[1])
        if not self.avail:
            return None
        if self.mode == "ensemble":
            P = np.stack([self._pred(c, now) for c in self.avail])     # 오래된 순
            w = np.exp(-self.k * np.arange(len(P))); w /= w.sum()
            return (P * w[:, None]).sum(0)
        new = self.avail[-1]
        if self.mode == "latest":
            a = self._pred(new, now)
            if len(self.avail) >= 2 and now - new[0] < self.xfade:
                wb = (self.xfade - (now - new[0])) / (self.xfade + 1)
                a = wb * self._pred(self.avail[-2], now) + (1 - wb) * a
            return a
        same = [c for c in self.avail if c[3] is None or c[3] == new[3]][-self.recent_n:]   # recent
        P = np.stack([self._pred(c, now) for c in same[::-1]])          # 최신 순
        w = np.exp(-self.lam * np.arange(len(P))); w /= w.sum()
        return (P * w[:, None]).sum(0)


if __name__ == "__main__":   # 간단 검사: 이미지 3 스텝마다, 지연 4 스텝, t15 에 화면 모드 전환 (청크 값 = 0 → 1)
    for mode in ("ensemble", "latest", "recent"):
        s = ChunkScheduler(C=50, mode=mode, delay=4)
        out = []
        for t in range(40):
            if t % 3 == 0:
                m = t >= 15
                s.add(t, np.full((50, 1), 1.0 if m else 0.0), masked=m)
            a = s.action(t)
            out.append(None if a is None else round(float(a[0]), 2))
        print(f"{mode:8s}", out[:6], "...", out[15:32])
