"""HG-DAgger sim 조작 팝업 (omni.ui). run_hgdagger_sim.py --gui 에서만 쓴다.

버튼은 키보드와 같은 이름을 KEYQ 에 넣는다(Y, U, X, ENTER, G, UP, DOWN, KEY_1..4) — 처리 코드는 하나.
조정 대상(손끝 X·Y·Z, waist_y)은 체크박스 하나만 선택된다. 손끝은 ±1 cm(IK), waist_y 는 ±2°.
좌표 = 테이블(world): X 테이블 긴 변(가로, + 로봇 오른쪽), Y 테이블 깊이(+ 로봇에서 먼 쪽), Z 위. 원점 = 테이블 왼쪽 앞 모서리. Kit 기본 폰트에 한글이 없어서 글자는 영어.
"""
import numpy as np
import omni.ui as ui

ROWS = [("x", "Hand X  (table width, +right)"), ("y", "Hand Y  (table depth, +far)"), ("z", "Hand Z  (up)"), ("waist_y", "waist_y")]
MODE_COLOR = {"AUTO": 0xFF4CAF50, "HUMAN": 0xFFF39621, "STOP": 0xFF3D3DE0}   # ABGR
DIM = 0xFF808080
WARN = 0xFF2E9BEF


class ControlPanel:
    def __init__(self, keyq: list, grip_idx: int, waist_idx: int, grip_open: float):
        self.keyq, self.grip_idx, self.waist_idx, self.grip_open = keyq, grip_idx, waist_idx, grip_open
        self.sel = "x"
        self._busy = False
        self.win = ui.Window("HG-DAgger control", width=440, height=500)
        btn = {"font_size": 16}
        with self.win.frame:
            with ui.VStack(spacing=8, style={"font_size": 16}):
                with ui.HStack(height=26):
                    ui.Label("Mode", width=50)
                    self.mode_lbl = {m: ui.Label(m, width=70) for m in ("AUTO", "HUMAN", "STOP")}
                    self.t_lbl = ui.Label("t = 0.0 s", alignment=ui.Alignment.RIGHT_CENTER)
                ui.Line(height=2)
                ui.Label("Intervention", height=20, style={"color": DIM})
                with ui.HStack(height=32, spacing=6):
                    ui.Button("Teleop on/off  [Y]", clicked_fn=lambda: self._push("Y"), style=btn)
                    ui.Button("Off, no signal  [U]", clicked_fn=lambda: self._push("U"), style=btn)
                with ui.HStack(height=32, spacing=6):
                    ui.Button("Stop  [X]", clicked_fn=lambda: self._push("X"), style=btn)
                    ui.Button("Start / resume  [Enter]", clicked_fn=lambda: self._push("ENTER"), style=btn)
                ui.Line(height=2)
                ui.Label("Move (one at a time)  hand: 1 cm, waist: 2 deg", height=20, style={"color": DIM})
                self.cb, self.val = {}, {}
                for n, (key, name) in enumerate(ROWS, start=1):
                    with ui.HStack(height=26):
                        m = ui.SimpleBoolModel(key == self.sel)
                        ui.CheckBox(m, width=26)
                        m.add_value_changed_fn(lambda mm, kk=key, i=n: self._on_check(kk, i, mm))
                        ui.Label(f"{n}  {name}", width=230)
                        self.val[key] = ui.Label("", alignment=ui.Alignment.RIGHT_CENTER)
                        self.cb[key] = m
                with ui.HStack(height=36, spacing=6):
                    ui.Button("+  [Up]", clicked_fn=lambda: self._push("UP"), style=btn)
                    ui.Button("-  [Down]", clicked_fn=lambda: self._push("DOWN"), style=btn)
                self.msg_lbl = ui.Label("", height=20, style={"color": WARN, "font_size": 14})
                ui.Line(height=2)
                with ui.HStack(height=32, spacing=6):
                    ui.Label("Gripper", width=70)
                    self.grip_lbl = ui.Label("", width=130)
                    ui.Button("Open / close  [G]", clicked_fn=lambda: self._push("G"), style=btn)

    def _push(self, name):
        self.keyq.append(name)

    def _on_check(self, key, n, model):
        if self._busy:
            return
        if model.get_value_as_bool():
            self._push(f"KEY_{n}")
            self._set_sel(key)
        elif key == self.sel:            # 선택된 것을 끄면 다시 켬 (항상 하나)
            self._busy = True; model.set_value(True); self._busy = False

    def _set_sel(self, key):
        self.sel = key
        self._busy = True
        for k, m in self.cb.items():
            if m.get_value_as_bool() != (k == key):
                m.set_value(k == key)
        self._busy = False

    def update(self, t: float, mode: str, target, sel: str, hand_xyz, msg: str = ""):
        if sel != self.sel:
            self._set_sel(sel)
        self.t_lbl.text = f"t = {t:.1f} s"
        for m, lbl in self.mode_lbl.items():
            lbl.style = {"color": MODE_COLOR[m] if m == mode else DIM}
        tg = np.asarray(target, float)
        for i, k in enumerate("xyz"):
            self.val[k].text = f"{hand_xyz[i] * 100:7.1f} cm"
        self.val["waist_y"].text = f"{np.degrees(tg[self.waist_idx]):7.1f} deg"
        self.msg_lbl.text = msg
        g = float(tg[self.grip_idx])
        self.grip_lbl.text = f"{g:.2f} ({'open' if abs(g - self.grip_open) < 0.2 else 'closed'})"
