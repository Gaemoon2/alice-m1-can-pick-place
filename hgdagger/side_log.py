"""사이드 로거 (jsonl). 실행 루프 명세 필드. sim·실기 공용.

한 줄 = {"t": 시각, "k": 종류, ...}. 종류:
  meta        round, ckpt, clock(sim|desktop) 등 (파일 첫 줄)
  onoff       d=bool, human=bool|None
  status      d=int
  c11 / c9    v=실제로 나간 Command 값, src=act|teleop
  tick        frame, loop_state, policy_action(AUTO 제한 전 출력 또는 HUMAN shadow 첫 스텝), sent(발행한 9차원|None),
              q(측정 9차원), ik(텔레옵 IK 목표 9차원), img_age
  event       상태 전환·시작 거부 등 Arbiter 이벤트
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _clean(x):
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return _clean(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return x


class SideLog:
    def __init__(self, path, **meta):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w")
        self.write(meta.pop("t", 0.0), "meta", **meta)
        self._n_events = 0

    def write(self, t: float, k: str, **fields):
        self.f.write(json.dumps({"t": round(float(t), 6), "k": k, **_clean(fields)}, ensure_ascii=False) + "\n")

    def flush_events(self, arbiter):
        new = arbiter.n_events - self._n_events
        if new > 0:
            for e in list(arbiter.events)[-min(new, len(arbiter.events)):]:
                self.write(e.t, "event", kind=e.kind, detail=e.detail)
        self._n_events = arbiter.n_events

    def close(self):
        self.f.close()


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f]
