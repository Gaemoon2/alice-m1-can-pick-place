"""HG-DAgger 한 주기 (sim·실기 공용, ROS·Isaac 무관).

    loop = HGDaggerLoop(policy_fn, chunk, side_log, teleop=FakeTeleop(...))   # 실기는 teleop=None (벤더 노드)
    for each 1/30 s:
        cmd = loop.step(now, rgb, q9, img_t)    # cmd = 이번 주기에 로봇에 걸린 정책 9차원 명령(None = 아무도 안 보냄)

명령 출처는 언제나 하나다: 텔레옵이 켜져 있으면 텔레옵, 아니면 Arbiter가 AUTO일 때 ACT.
실기에서는 teleop 메시지 대신 ROS 콜백이 arbiter.on_onoff/on_status 를 부르고, ACT 명령만 publish 한다.
"""
from __future__ import annotations

import numpy as np

from . import joint_map as jm
from .arbiter import AdaptiveWindowConfig, Arbiter, ArbiterConfig, Mode, TemporalEnsembler
from .fake_teleop import FakeTeleop


class HGDaggerLoop:
    def __init__(self, policy_fn, chunk: int, log=None, teleop: FakeTeleop | None = None,
                 cfg: ArbiterConfig | None = None, recording_ok=lambda: True, ensemble_k: float = 0.01,
                 grip: jm.GripperConvention = jm.GRIP_1204, adaptive: AdaptiveWindowConfig | None = None):
        self.policy_fn = policy_fn          # (rgb, q9) -> (chunk, 9) rad
        self.arb = Arbiter(cfg, recording_ok=recording_ok)
        self.ens = TemporalEnsembler(chunk, ensemble_k, adaptive)   # adaptive None = 원래 앙상블 그대로
        self.log, self.teleop, self.grip = log, teleop, grip
        self.frame = 0
        self.last_img_t = None
        self.last_cmd = None
        self.conflicts = 0
        # 12/11 SAM 비동기: True 면 새 영상(또는 버퍼가 빈 AUTO 진입)일 때만 추론하고, 영상 촬영 시각~지금 지연만큼
        # chunk 앞부분을 버린다(ens.add skip). False = 예전 그대로(매 주기 추론, skip 0).
        self.latency_comp = False
        self.hz = (cfg or ArbiterConfig()).control_hz
        self.last_infer_img_t = None
        self.last_skip = 0

    def step(self, now: float, rgb, q9, img_t: float | None, q_policy=None):
        """q_policy: 정책 입력 관절(None = q9). 비동기 영상이면 그 영상을 찍은 시점의 관절."""
        arb, log = self.arb, self.log
        q9 = np.asarray(q9, dtype=np.float64)
        # 1) 텔레옵 메시지 (실기: ROS 콜백)
        tele_cmd = None
        if self.teleop is not None:
            c11 = c9 = None
            for m in self.teleop.tick(now):
                if m.kind == "onoff":
                    arb.on_onoff(m.value, now, human=m.human)
                    log and log.write(now, "onoff", d=m.value, human=m.human)
                elif m.kind == "status":
                    arb.on_status(m.value, now)
                    log and log.write(now, "status", d=m.value)
                elif m.kind == "cmd11":
                    c11 = m.value
                elif m.kind == "cmd9":
                    c9 = m.value
            if c11 is not None:
                tele_cmd = jm.cmd_to_policy(c11, c9, self.grip)
                log and log.write(now, "c11", v=c11, src="teleop"); log and log.write(now, "c9", v=c9, src="teleop")
        # 2) 관측
        if img_t is not None and img_t != self.last_img_t:
            arb.on_image(img_t); self.last_img_t = img_t
        arb.on_joint_state(q9, now)
        # 3) 상태 전환 → 추론
        plan = arb.pre_tick(now)
        if plan.reset_buffer:
            self.ens.reset()
        shadow = None
        new_img = img_t is not None and img_t != self.last_infer_img_t
        do_infer = plan.infer and rgb is not None and (
            not self.latency_comp or new_img or plan.reset_buffer or (plan.mode is Mode.AUTO and not self.ens.buf))
        if do_infer:
            qp = q9 if q_policy is None else np.asarray(q_policy, dtype=np.float64)
            chunk = np.asarray(self.policy_fn(rgb, qp.astype(np.float32)))
            self.last_infer_img_t = img_t
            skip = max(0, int(round((now - img_t) * self.hz))) if (self.latency_comp and img_t is not None) else 0
            self.last_skip = skip
            if plan.mode is Mode.AUTO:
                self.ens.add(chunk, skip)
            else:
                shadow = chunk[min(skip, len(chunk) - 1)]
        out = arb.post_tick(now, self.ens.current() if plan.mode is Mode.AUTO else None)
        # 4) 명령 출처 하나
        act_cmd = out.action
        if act_cmd is not None:
            c11 = jm.policy_to_cmd11(act_cmd); c9 = jm.policy_to_cmd9(act_cmd, self.grip)
            log and log.write(now, "c11", v=c11, src="act"); log and log.write(now, "c9", v=c9, src="act")
        if act_cmd is not None and tele_cmd is not None:
            self.conflicts += 1
        cmd = tele_cmd if tele_cmd is not None else act_cmd
        if log:
            log.write(now, "tick", frame=self.frame, loop_state=out.mode.value,
                      policy_action=out.raw if out.raw is not None else shadow,
                      shadow=shadow is not None, sent=act_cmd, applied=cmd, src=("teleop" if tele_cmd is not None else
                                                                                   "act" if act_cmd is not None else None),
                      q=q9, ik=(self.teleop.ik_target() if self.teleop else None), img_age=min(plan.img_age, 99.0),
                      limited=out.limited, ens_w=(self.ens.window if self.ens.adaptive else None),
                      **({"skip": self.last_skip if do_infer else None} if self.latency_comp else {}))
            log.flush_events(arb)
        self.ens.advance()
        self.frame += 1
        if cmd is not None:
            self.last_cmd = cmd
        return cmd
