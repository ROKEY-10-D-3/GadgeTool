"""음성 인식 상태와 결과를 창으로 보여 준다. listen_node를 안에서 함께 실행하므로 따로 켜지 않는다."""

import queue
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import ttk

import rclpy
from rclpy.logging import get_logger

from gt_voice.listen_node import ListenNode
from gt_voice.tool_db import ToolDB, ToolDBError

FONT = 'Noto Sans CJK KR'
BG, CARD, TEXT, MUTED = '#f4f5f7', '#ffffff', '#1f2933', '#6b7785'
GREEN, AMBER, RED, SLATE = '#1b7f4b', '#b45f06', '#b3261e', '#46566b'
STATES = {
    'loading': ('준비 중', '모델과 마이크를 여는 중입니다', SLATE),
    'waiting': ('대기 중', '버튼을 누르세요', SLATE),
    'listening': ('말씀하세요', '예: "망치 줘", "자 좀 잡아줘", "놔줘"', GREEN),
    'transcribing': ('글로 바꾸는 중', '잠시만 기다리세요', AMBER),
    'typed': ('판단하는 중', '잠시만 기다리세요', AMBER),
    'stopped': ('멈춤', '듣기가 끝났습니다. 창을 닫고 다시 실행하세요', RED),
}


class UiButton:
    """창의 버튼과 글 입력칸을 listen_node에 전한다."""

    def __init__(self):
        self._inputs = queue.Queue()
        self.muted = False

    def press(self, text=''):
        self._inputs.put(text)

    def read(self):
        try:
            return self._inputs.get_nowait()
        except queue.Empty:
            return None


class VoiceWindow:
    def __init__(self, root, aliases, button, events):
        self._root, self._button, self._events = root, button, events
        self._state, self._heard, self._phrase = '', '', None
        self._scores = deque(maxlen=38)  # 최근 3초
        self._tiles, self._counts = {}, {}
        root.title('가제툴 음성 확인')
        root.configure(bg=BG)
        root.geometry('900x820')
        root.minsize(760, 720)

        self._banner = tk.Frame(root, padx=24, pady=16)
        self._banner.pack(fill='x')
        self._title = tk.Label(self._banner, fg='white', font=(FONT, 26, 'bold'), anchor='w')
        self._title.pack(fill='x')
        self._hint = tk.Label(self._banner, fg='white', font=(FONT, 13), anchor='w')
        self._hint.pack(fill='x')

        body = tk.Frame(root, bg=BG, padx=24, pady=16)
        body.pack(fill='both', expand=True)

        row = tk.Frame(body, bg=BG)
        row.pack(fill='x')
        self._start = tk.Button(row, text='듣기 시작 (스페이스바)', font=(FONT, 13, 'bold'),
                                command=self.start, takefocus=0, padx=16, pady=6)
        self._start.pack(side='left')
        root.bind('<space>', self.on_space)
        self._meter = tk.Canvas(row, height=26, bg=CARD, highlightthickness=1,
                                highlightbackground='#d5dae0')
        self._meter.pack(side='left', fill='x', expand=True, padx=(16, 0))
        tk.Label(body, text='막대는 마이크 소리, 세로선은 말소리로 보는 기준입니다.', bg=BG,
                 fg=MUTED, font=(FONT, 10), anchor='e').pack(fill='x')

        typing = tk.Frame(body, bg=BG)
        typing.pack(fill='x', pady=(8, 8))
        tk.Label(typing, text='글로 입력', bg=BG, fg=TEXT, font=(FONT, 13)).pack(side='left')
        self._entry = tk.Entry(typing, font=(FONT, 14))
        self._entry.pack(side='left', fill='x', expand=True, padx=(12, 8), ipady=4)
        self._entry.bind('<Return>', self.send)
        self._entry.bind('<KP_Enter>', self.send)
        self._entry.bind('<Escape>', lambda event: root.focus_set())
        self._send = tk.Button(typing, text='보내기 (Enter)', font=(FONT, 12), takefocus=0,
                               command=self.send)
        self._send.pack(side='left')
        self._muted = tk.BooleanVar(value=False)
        self._mute = tk.Checkbutton(typing, text='마이크 끄기', variable=self._muted, bg=BG, fg=TEXT,
                                    font=(FONT, 12), takefocus=0, highlightthickness=0,
                                    command=self.mute)
        self._mute.pack(side='left', padx=(12, 0))

        wake = tk.Frame(body, bg=BG)
        wake.pack(fill='x')
        self._wake = tk.Label(wake, text='시동어: 확인 중', bg=BG, fg=TEXT, font=(FONT, 15, 'bold'))
        self._wake.pack(side='left')
        self._score = tk.Label(wake, bg=BG, fg=MUTED, font=(FONT, 12))
        self._score.pack(side='left', padx=(16, 0))

        result = tk.Frame(body, bg=CARD, padx=16, pady=12)
        result.pack(fill='x', pady=(8, 16))
        self._said = tk.Label(result, text='들은 말: -', bg=CARD, fg=TEXT, font=(FONT, 16),
                              anchor='w', justify='left', wraplength=700)
        self._said.pack(fill='x')
        self._result = tk.Label(result, text='결과: -', bg=CARD, fg=MUTED, font=(FONT, 16, 'bold'),
                                anchor='w', justify='left', wraplength=700)
        self._result.pack(fill='x')

        grid = tk.Frame(body, bg=BG)
        grid.pack(fill='x')
        tools = {}
        for alias, names in aliases.items():
            for name in names:
                tools.setdefault(name, []).append(alias)
        for index, name in enumerate(sorted(tools)):
            grid.columnconfigure(index % 5, weight=1, uniform='tool')
            self.add_tile(grid, index, name, sorted(tools[name]))

        self._log = ttk.Treeview(body, columns=('time', 'said', 'result'), show='headings', height=5)
        style = ttk.Style(root)
        style.configure('Treeview', font=(FONT, 11), rowheight=26)
        style.configure('Treeview.Heading', font=(FONT, 11, 'bold'))
        for column, label, width in (('time', '시각', 80), ('said', '들은 말', 300),
                                     ('result', '결과', 420)):
            self._log.heading(column, text=label, anchor='w')
            self._log.column(column, width=width, stretch=column != 'time')
        self._log.pack(fill='both', expand=True, pady=(16, 0))
        self.set_state('loading')

    def add_tile(self, grid, index, name, aliases):
        tile = tk.Frame(grid, bg=CARD, padx=10, pady=8)
        tile.grid(row=index // 5, column=index % 5, sticky='nsew', padx=4, pady=4)
        labels = [
            tk.Label(tile, text=name, bg=CARD, fg=TEXT, font=(FONT, 12, 'bold'), anchor='w'),
            tk.Label(tile, text=', '.join(aliases), bg=CARD, fg=MUTED, font=(FONT, 10),
                     anchor='nw', justify='left', wraplength=135, height=2),
            tk.Label(tile, text='0번', bg=CARD, fg=MUTED, font=(FONT, 10), anchor='w'),
        ]
        for label in labels:
            label.pack(fill='x')
        self._tiles[name], self._counts[name] = (tile, labels), 0

    def start(self):
        if self._state == 'waiting' and not self._muted.get():
            self._button.press()

    def on_space(self, event):
        if event.widget is not self._entry:  # 글을 치는 중의 띄어쓰기는 시작 버튼이 아니다
            self.start()

    def send(self, event=None):
        text = self._entry.get().strip()
        if text and self._state in ('waiting', 'listening'):
            self._entry.delete(0, 'end')
            self.set_state('typed')
            self._button.press(text)

    def mute(self):
        self._button.muted = self._muted.get()
        self._scores.clear()
        self._score.configure(text='')
        self.show_wake()
        if self._state == 'waiting':
            self.set_state('waiting')
        if self._muted.get():
            self._entry.focus_set()

    def set_state(self, state):
        self._state = state
        title, hint, color = STATES[state]
        if state == 'waiting' and self._muted.get():
            title, hint = '글 입력 대기 중', '마이크를 듣지 않습니다. 명령을 치고 Enter를 누르세요'
        elif state == 'waiting' and self._phrase:
            hint = f'"{self._phrase}"라고 부르거나 버튼을 누르세요'
        self._banner.configure(bg=color)
        self._title.configure(text=title, bg=color)
        self._hint.configure(text=hint, bg=color)
        self._start.configure(state='normal' if state == 'waiting' and not self._muted.get() else 'disabled')
        self._send.configure(state='normal' if state in ('waiting', 'listening') else 'disabled')

    def show_level(self, level, threshold):
        width, height = self._meter.winfo_width(), self._meter.winfo_height()
        mark = width * 0.6  # 기준값을 늘 같은 자리에 둔다
        bar = min(width, mark * level / threshold)
        self._meter.delete('all')
        self._meter.create_rectangle(0, 0, bar, height, width=0,
                                     fill=GREEN if level >= threshold else '#a9b4c0')
        self._meter.create_line(mark, 0, mark, height, fill=RED, width=2)

    def show_wake(self):
        if self._muted.get():
            text = '시동어: 듣지 않음 (마이크 꺼짐)'
        elif self._phrase:
            text = f'시동어: "{self._phrase}"'
        else:
            text = '시동어: 없음 (버튼으로 시작)'
        self._wake.configure(text=text)

    def show_score(self, score, threshold):
        self._scores.append(score)
        best = max(self._scores)
        self._score.configure(
            text=f'점수: 최근 3초 최고 {best:.2f} (기준 {threshold:.2f})',
            fg=GREEN if best >= threshold else MUTED)

    def show_result(self, text, color, tool=None):
        self._result.configure(text=f'결과: {text}', fg=color)
        self._log.insert('', 0, values=(time.strftime('%H:%M:%S'), self._heard or '-', text))
        for name, (tile, labels) in self._tiles.items():
            on = name == tool
            tile.configure(bg=GREEN if on else CARD)
            for index, label in enumerate(labels):
                label.configure(bg=GREEN if on else CARD,
                                fg='white' if on else TEXT if index == 0 else MUTED)
        if tool in self._tiles:
            self._counts[tool] += 1
            self._tiles[tool][1][2].configure(text=f'{self._counts[tool]}번')

    def handle(self, kind, value):
        if kind in STATES:
            if kind == 'waiting':
                self._phrase = value
                self.show_wake()
            self.set_state(kind)
            if kind == 'listening':
                self._heard = ''
        elif kind == 'no_mic':
            self._muted.set(True)
            self._mute.configure(state='disabled', text='마이크 없음')
            self.mute()
        elif kind == 'level':
            self.show_level(*value)
        elif kind == 'score':
            self.show_score(*value)
        elif kind == 'text':
            self._heard = value
            self._said.configure(text=f'들은 말: "{value}"')
            if not value:
                self.show_result('글로 바뀐 말이 없음', AMBER)
        elif kind == 'command':
            self.show_result(f'{" → ".join(filter(None, value))} (발행함)', GREEN, value[1])
        elif kind == 'ask':
            self.show_result(f'되묻기: {value}', AMBER)
        elif kind == 'no_speech':
            self._said.configure(text='들은 말: -')
            self.show_result('말소리를 듣지 못함', AMBER)
        elif kind == 'error':
            self.show_result(value, RED)

    def poll(self):
        if not rclpy.ok():  # Ctrl+C나 종료 신호
            self._root.destroy()
            return
        while True:
            try:
                kind, value = self._events.get_nowait()
            except queue.Empty:
                break
            self.handle(kind, value)
        self._root.after(40, self.poll)


def listen(button, notify):
    node = None
    try:
        node = ListenNode(button=button, on_event=notify)
        node.run()
    except Exception as error:  # 창은 남겨 두고 이유를 보여 준다
        if rclpy.ok():
            get_logger('voice_ui').error(f'듣기 중단: {error!r}')
            notify('error', f'듣기 중단: {error}')
    finally:
        if node:
            node.destroy_node()
        notify('stopped')


def main():
    rclpy.init()
    events, button = queue.Queue(), UiButton()

    def notify(kind, value=None):
        events.put((kind, value))

    try:
        aliases = ToolDB().tool_aliases()
    except ToolDBError as error:
        get_logger('voice_ui').error(f'공구 DB 조회 실패: {error}')
        notify('error', '공구 DB에 연결하지 못했습니다. Neo4j와 .env를 확인하세요.')
        aliases = {}

    root = tk.Tk()
    window = VoiceWindow(root, aliases, button, events)
    window.poll()
    worker = threading.Thread(target=listen, args=(button, notify), daemon=True)
    worker.start()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        worker.join(timeout=3.0)


if __name__ == '__main__':
    main()
