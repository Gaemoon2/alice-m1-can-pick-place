"""사이드 로그로 실행 루프 명세을 확인한다.

python3 hgdagger/check_side_log.py <ep_side.jsonl>
항목: ① onoff True 같은 주기 안에 ACT 명령 멈춤 ② (사람이) off 후 버퍼 비우고 새 chunk로 AUTO
      ③ 사람 조작 없는 off 에서 STOP ④ 명령 출처 충돌 없음 ⑤ 사이드 로그 필드
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgdagger import side_log  # noqa: E402

REQUIRED = {"meta", "onoff", "status", "c11", "c9", "tick", "event"}
TICK_FIELDS = {"frame", "loop_state", "policy_action", "sent", "applied", "src", "q", "ik", "img_age"}


def check(path):
    L = side_log.read(path)
    ticks = [l for l in L if l["k"] == "tick"]
    onoff = [l for l in L if l["k"] == "onoff"]
    ev = [l for l in L if l["k"] == "event"]
    res = {}
    # ① on 이벤트가 찍힌 주기: ACT 발행 없음
    ok1 = []
    for o in (x for x in onoff if x["d"]):
        tk = next((t for t in ticks if t["t"] >= o["t"]), None)
        ok1.append(tk is not None and tk["sent"] is None and tk["loop_state"] != "AUTO")
    res["on_stops_act_same_tick"] = (all(ok1) and bool(ok1), f"{sum(ok1)}/{len(ok1)}")
    # ② human off → AUTO, 대기 0.5 s
    waits = []
    for o in (x for x in onoff if not x["d"] and x.get("human")):
        a = next((e for e in ev if e["t"] >= o["t"] and e["kind"] in ("HUMAN->AUTO", "HUMAN->STOP")), None)
        waits.append(None if a is None or a["kind"] != "HUMAN->AUTO" else round(a["t"] - o["t"], 3))
    res["human_off_resumes_auto"] = (bool(waits) and all(w is not None and 0.49 <= w <= 0.6 for w in waits), waits)
    # ③ 신호 없는 off → STOP
    def state_before(t):   # off 직전 주기의 루프 상태 (STOP 중 off 는 해당 없음)
        prev = [x for x in ticks if x["t"] < t]
        return prev[-1]["loop_state"] if prev else None
    autos = [o for o in onoff if not o["d"] and not o.get("human") and state_before(o["t"]) == "HUMAN"]
    st = []
    for o in autos:
        e = next((e for e in ev if e["t"] >= o["t"] and "->" in e["kind"]), None)
        st.append(e is not None and e["kind"].endswith("STOP") and "without human" in e["detail"])
    res["auto_off_stops"] = (all(st) if autos else None, f"{sum(st)}/{len(autos)}")
    # ④ 충돌: AUTO 상태에서 teleop 출처, HUMAN 에서 act 발행
    bad = [t["frame"] for t in ticks if (t["loop_state"] == "AUTO" and t["src"] == "teleop") or
           (t["loop_state"] != "AUTO" and t["sent"] is not None)]
    res["single_command_source"] = (not bad, bad[:10])
    # ⑤ 필드
    kinds = {l["k"] for l in L}
    miss_t = TICK_FIELDS - set(ticks[0]) if ticks else TICK_FIELDS
    res["fields_present"] = (REQUIRED <= kinds and not miss_t, dict(missing_kinds=sorted(REQUIRED - kinds), missing_tick=sorted(miss_t)))
    # 참고: AUTO 재진입 첫 명령 = 측정값 근처
    first = []
    for e in (e for e in ev if e["kind"].endswith("->AUTO")):
        tk = next((t for t in ticks if t["t"] >= e["t"] and t["sent"] is not None), None)
        if tk:
            first.append(round(max(abs(a - b) for a, b in zip(tk["sent"], tk["q"])), 4))
    res["auto_entry_first_cmd_minus_q_max_rad"] = (None, first)
    res["shadow_ticks"] = (None, sum(1 for t in ticks if t.get("shadow")))
    res["mode_frames"] = (None, {m: sum(t["loop_state"] == m for t in ticks) for m in ("AUTO", "HUMAN", "STOP")})
    res["events"] = (None, [(e["t"], e["kind"], e["detail"]) for e in ev])
    return res


if __name__ == "__main__":
    r = check(sys.argv[1])
    for k, (ok, d) in r.items():
        print(f"{'PASS' if ok else 'FAIL' if ok is False else 'info'}  {k}: {d}")
    sys.exit(0 if all(ok is not False for ok, _ in r.values()) else 1)
