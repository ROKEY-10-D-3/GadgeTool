"""사용자 화면과 관리자(티치펜던트) 화면을 보여 주는 서버.

  gt-ui                    연습용. 로봇에 연결하지 않는다
  gt-ui --robot remote     마이크가 있는 노트북에서. 유선랜으로 로봇 노트북과 명령, 상태, 카메라만 주고받는다
  gt-ui --robot virtual    두산 가상 모드. 그리퍼는 흉내만 낸다
  gt-ui --robot real       로봇 노트북에서. 실제 로봇과 그리퍼. roboton을 먼저 켠다
  ... --no-mic             마이크를 쓰지 않고 글과 버튼만 받는다
  ... --lan                다른 기기에서도 사용자 화면을 연다

개발 화면은 http://localhost:8100, 걸이판 기록을 고치는 화면은 /talk, 관리자 화면은 http://localhost:8100/admin 이다.
관리자 화면은 --lan을 줘도 서버를 켠 노트북에서만 열린다(docs/ui.md).
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from gt_control.common import grip, settings
from gt_control.common.robot import STATE_NAMES, Stop
from rclpy.logging import get_logger

from gt_task.places import SCENE, PlaceError, Places
from gt_ui import graph, hooks, shell, tool_page
from gt_ui.links import FakeLink, RosLink
from gt_ui.moves import FAR, STEPS, TURN, Points, Refused
from gt_ui.pendant import Pendant
from gt_ui.robots import RECOVER, FakeGripper, FakeRobot, RealGripper, RosRobot
from gt_ui.shelf import Shelf
from gt_ui.space3d import Space3D, latest_parts, read_parts
from gt_ui.voice import TOOLS, Voice, understood
from gt_voice.command import SURE, SURE_WAIT
from gt_voice.say import Speaker, reply

ACTIONS = {"deliver": "가져다줘", "hold": "자 잡아줘", "catch": "든 자 잡아줘", "nut": "너트에 맞춰줘", "release": "놓아줘", "cancel": "취소", "stop": "멈춤"}
EDITS = ("hooks", "retry_hooks", "home", "hung", "lies", "stands", "gone", "empty", "number")
LOCAL = ("127.0.0.1", "::1")
HERE = ("localhost", "127.0.0.1", "[::1]")
EXPECTED = (Refused, Stop, grip.GripError, PlaceError)              # 이유를 화면에 그대로 보여 줄 실패
log = get_logger("ui")
NO_ADMIN = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>로봇 직접 조작</title><link rel="stylesheet" href="/static/common.css">
<main style="max-width:640px;margin:12vh auto;padding:0 20px"><h1>여기서는 로봇을 직접 조작할 수 없어요</h1>
<p style="margin:16px 0">관절을 움직이거나 그리퍼를 여닫는 화면이에요. 로봇과 바로 연결된 로봇 PC에서 <code>bin/gt-ui --robot real</code>로 켰을 때만 열려요.</p>
<a href="/">← 개발 화면</a></main></html>"""


class ShelfDesk:
    """걸기만 Shelf가 link.send를 바로 부른다. 전달과 같은 발행 검사를 거친다."""

    def __init__(self, desk):
        self.desk, self.link = desk, self

    def __getattr__(self, name):
        return getattr(self.desk, name)

    def send(self, action, tool, *hooks):
        if self.desk.voice.request.get(None) is None or self.desk.send(action, tool, *hooks) is None:
            raise PlaceError("취소해서 보내지 않았어요.")


class Desk:
    """로봇, 명령, 기록을 한데 모아 화면에 보낼 상태를 만든다."""

    def __init__(self, robot, link, mode, points, table, places=None):
        self.robot, self.link, self.mode = robot, link, mode
        self.events, self.number = deque(maxlen=200), 0
        self.pendant = Pendant(robot, points, table, self.say)
        self.points, self.table = points, table
        self.now, self.slow, self.width, self.fails, self.push = None, {}, None, 0, (0, None)
        self.admins, self.gripping, self.closing = 0, False, threading.Event()
        self.turns, self.voice = deque(maxlen=60), Voice(self)
        self.shelf = Shelf(ShelfDesk(self), places)
        hooks.FOLDER = Path(SCENE)
        self.space = Space3D(self)
        self.failed = None                                   # 마지막으로 실패한 공구 작업. 다음 작업이 끝날 때까지 남긴다
        link.other = self.others
        if isinstance(link, RosLink):
            link.news = self.task_news
            self.voice.keys.receipts = link

    def say(self, level, text):
        self.number += 1
        self.events.append({"id": self.number, "time": time.strftime("%H:%M:%S"), "level": level, "text": text})
        if level == "error":                                 # ROS Logger는 한 줄에서 심각도를 바꾸지 못한다
            log.error(text)
        elif level == "warn":
            log.warning(text)
        else:
            log.info(text)

    # 뒤에서 도는 일 ------------------------------------------------------------
    def run(self):
        works = [(self.pendant.watch, 0.05), (self.read, 0.15), (self.read_slow, 1.0), (self.read_push, 0.2), (self.read_width, 2.0), (self.shelf.look, 1.0), (self.shelf.renew, 5.0)]
        if isinstance(self.link, FakeLink):
            works.append((self.link.practice, 0.2))
        if isinstance(self.link, RosLink):
            works += [(self.check_reply, 0.2), (self.check_task, 0.5)]
        for work, every in works:
            threading.Thread(target=self.repeat, args=(work, every), daemon=True).start()

    def repeat(self, work, every):
        while not self.closing.wait(every):
            try:
                work()
            except Exception as error:                      # 한 번 실패해도 감시는 계속 돌아야 한다
                log.error(f"{work.__name__}: {error!r}", throttle_duration_sec=5.0)

    # 대화 --------------------------------------------------------------------
    def turn(self, how, heard, kind, answer, action="", tool="", hooks=(), speak=True):
        """한 번 말하고 답한 것. how: 말, 글, 다른 화면. kind: command, ask(되묻기), miss(못 들음), error"""
        self.number += 1
        self.turns.append({"id": self.number, "time": time.strftime("%H:%M"), "how": how, "heard": heard, "kind": kind,
                           "answer": answer, "action": action, "tool": tool, "hooks": list(hooks)})
        if speak and self.voice.speaker and how != "다른 화면" and kind != "miss":
            self.voice.speaker.say(answer.replace(understood(action, tool), reply(action, tool)) if action and kind == "command" else answer)

    def accepted(self, how, heard, action, tool):
        """음성 노드가 명령을 이미 보냈다. 이해한 뜻과 받을 노드가 있는지를 보여 준다."""
        if self.mode == "fake":
            self.link.send(action, tool)                     # 연습용은 작업을 글로 흉내 낸다
        self.answer(how, heard, action, tool, self.link.listeners())

    def answer(self, how, heard, action, tool, count):
        text = understood(action, tool)
        ready = self.link.ready(action) if count else False
        if count and ready is False and action != "stop":     # 이미 보냈으므로 움직이지 않는다고 잘라 말하지 않는다
            count = 0
            text += " 그런데 작업 노드의 상태가 오지 않아요. 꺼져 있으면 로봇은 움직이지 않아요."
        elif not count and action != "stop":
            text += " 그런데 받을 작업 노드가 꺼져 있어 로봇은 움직이지 않아요."
        elif ready is None:
            text += " 받을 작업 노드가 켜져 있는지는 이 화면에서 알 수 없어요."
        self.turn(how, heard, "command" if count or action == "stop" else "error", text, action, tool)
        self.say("info", f"{how}: {heard} -> {action} {tool}".rstrip())

    def say_command(self, how, heard, action, tool):
        if action == "stop":
            try:
                self.stop("사용자")
                self.answer(how, heard, action, tool, 1)
            except Refused as why:
                self.turn(how, heard, "error", str(why), action)
        else:
            count = self.send(action, tool)
            if count is not None:
                self.answer(how, heard, action, tool, count)

    def send(self, action, tool, *hooks):
        # DB 조회는 밖에서 한다. 마지막 확인과 발행 사이에는 stop이 나갈 수 없다.
        with self.voice.keys.publishing:
            current = self.voice.keys.generation
            if action != "cancel" and self.voice.request.get(current) is not current:
                return None
            return self.link.send(action, tool, *hooks)

    def check_reply(self):
        pending = self.link.pending
        while pending and time.monotonic() - pending[0][0] >= 3:
            _, before, action, tool = pending.popleft()
            if before is self.link.reply:
                self.turn("작업", "", "error", "작업 노드가 받지 않았어요. 담당자를 불러 주세요.", action, tool)

    def task_news(self, kind, words, before, seconds):
        """공구 작업의 단계를 기록에 남긴다. 중단과 거절은 10초 뒤 화면에서 사라지기 때문이다."""
        asked = kind == "완료" and words.endswith(SURE)      # 새 공구를 재고 물었다. "응"을 등록하라는 말로 듣는다
        if asked:
            self.voice.enroll = time.monotonic() + SURE_WAIT
        if kind == "완료" and "등록" in words:               # 상태는 5초 뒤에 사라지므로 대화에 남긴다. 소리로는 아래에서 한 번만 말한다
            self.turn("작업", "", "command" if "등록했어요" in words else "ask", words, speak=False)
        if self.voice.speaker:
            self.voice.speaker.task(kind, words)
        if kind == "대기":
            return
        took = f" (앞 단계 '{before}' {seconds:.0f}초)" if before and before != "대기" else ""
        self.say({"잠김": "error", "중단": "warn", "거절": "warn"}.get(kind, "info"), f"공구 작업 {kind}: {words}{took}")
        if kind in ("잠김", "중단", "거절"):
            self.failed = {"time": time.strftime("%H:%M:%S"), "kind": kind, "text": words}
        elif kind == "완료":
            self.failed = None

    def check_task(self):
        last = self.link.dropped()
        if last:
            self.say("warn", f"공구 작업 상태가 끊겼습니다. 마지막은 '{last[0]}: {last[1]}'")

    def others(self, action, tool):
        self.voice.enroll = 0.0                              # 다른 데서 시킨 일이 있으면 "등록할까요?"는 지난 물음이다
        if action in ("stop", "cancel"):
            self.voice.forget()
        if not self.voice.alive:                             # 이 서버의 음성 노드가 보낸 것은 accepted가 보여 준다
            self.turn("다른 화면", "", "command", understood(action, tool), action, tool)

    def read(self):
        if self.robot is None or isinstance(self.robot, RosRobot) and not self.robot.connect():
            return
        try:
            self.now, self.fails = self.robot.read(), 0
            self.pendant.settle()
        except EXPECTED:
            self.fails += 1
            if self.fails == 2:
                self.now = None
                self.say("error", "로봇 응답이 끊겼습니다. 드라이버와 랜선을 확인하세요.")

    def read_slow(self):
        if self.now:
            try:
                self.slow = self.robot.slow()
            except EXPECTED:
                pass                                         # 끊긴 것은 read가 알린다

    def read_push(self):
        """그래프에 그릴 외력 (번호, 값). 화면을 보는 동안만 읽는다. 원격이면 lan_bridge가 읽어 보낸다."""
        if self.robot is None:
            return
        values = None
        if self.now and self.link.watchers:
            try:
                values = [round(v, 2) for v in self.robot.push()]
            except EXPECTED:
                pass
        self.push = (self.push[0] + 1, values)

    def force(self):
        number, values = self.link.force() if self.robot is None else self.push
        return {"push": values, "push_no": number}

    def read_width(self):
        if self.robot and self.admins and not self.gripping:
            try:
                self.width = self.robot.gripper.width()
            except grip.GripError:
                self.width = None

    # 화면에 보낼 상태 ----------------------------------------------------------
    def common(self):
        kind, task = self.link.task_state()
        now = self.now
        if self.robot is None:
            ok = self.link.bridge()
            name = ("로봇 노트북과 연결됨" if ok else "카메라만 연결됨. 명령은 전해지지 않음" if self.link.camera_ok()
                    else "로봇 노트북과 연결 안 됨")
        else:
            ok = now is not None
            name = STATE_NAMES.get(now["state"], "알 수 없음") if now else "로봇 연결 안 됨"
        return {"mode": self.mode, "connected": ok, "state": now["state"] if now else None, "state_name": name,
                "task": task, "task_kind": kind, "listeners": self.link.listeners(), "camera": self.link.camera_ok(),
                "webcam": self.link.webcam.state(), "seen": self.link.seen_tools()}

    def user(self, after, event=0):
        return {**self.common(), "turns": [t for t in list(self.turns) if t["id"] > after],
                "events": [e for e in list(self.events) if e["id"] > event], "shelf": self.shelf.now, "tools": dict(TOOLS), "able": self.shelf.able(), "health": self.health(),
                "task_for": self.link.step_age(), "shelf_for": round(time.monotonic() - self.shelf.read_at), "failed": self.failed}

    def health(self):
        shelf, late = self.shelf.now, time.monotonic() - self.shelf.read_at > 12
        rows = [{"name": "DB", "why": "걸이판과 공구 기록", "ok": shelf["ok"] and not late,
                 "note": shelf.get("note", "") or ("DB 응답이 늦어 걸이판 기록이 옛것일 수 있어요" if late else ""), "fix": "로봇 PC와 랜선이 이어졌는지, .env의 주소가 맞는지 보세요"}]
        if self.mode in ("real", "virtual"):
            rows.append({"name": "로봇", "why": "관절각과 상태를 읽어요", "ok": self.now is not None, "fix": "로봇 PC에서 roboton을 켜세요"})
        return rows + self.link.health()

    def full(self, after):
        now = self.now or {}
        code = now.get("state")
        return {**self.common(), **self.slow, "posj": now.get("posj"), "posx": now.get("posx"), "width": self.width,
                "moving": self.pendant.moving, "gripping": self.gripping, "points": self.points.all(),
                "recover": RECOVER[code][1] if code in RECOVER else "", "nodes": self.link.topics(),
                "floor": self.table is not None, "events": [e for e in list(self.events) if e["id"] > after]}

    # 화면에서 온 명령 ----------------------------------------------------------
    def command(self, action, tool, who, request=None):
        if action == "stop":
            return self.stop(who)
        if action not in ACTIONS or (action == "deliver") != (tool in TOOLS):
            raise Refused("모르는 명령입니다.")
        if action == "cancel":
            self.voice.forget()
        elif request is None:
            request = self.voice.keys.generation
        elif request is not self.voice.keys.generation:
            return
        self.shelf.forget()
        with self.voice.keys.publishing:
            if action != "cancel" and request is not self.voice.keys.generation:
                return
            count = self.link.send(action, tool or "")
        text = f"{who}: {TOOLS[tool] + ' ' if tool else ''}{ACTIONS[action]}"
        if not count:
            self.say("warn", f"{text} (받을 작업 노드가 없음)")
            raise Refused("명령을 받을 작업 노드가 꺼져 있습니다. 관리자에게 알려 주세요.")
        if self.link.ready(action) is False:
            self.say("warn", f"{text} (작업 노드의 상태가 오지 않음)")
            raise Refused("명령은 보냈지만 작업 노드의 상태가 오지 않습니다. 꺼져 있으면 움직이지 않습니다.")
        self.say("info", text)

    def stop(self, who):
        """로봇을 바로 멈추고, 작업 노드에도 멈추라고 알린다."""
        self.voice.invalidate()
        if self.voice.speaker:
            self.voice.speaker.cut()
        count = None

        def publish():
            nonlocal count
            try:
                with self.voice.keys.publishing:
                    count = self.link.send("stop", "")
            except Exception as error:
                log.error(f"작업 노드 멈춤 실패: {error!r}")

        def clear():
            try:
                self.voice.forget()
            except Exception as error:
                log.error(f"멈춘 뒤 대화를 지우지 못했습니다: {error!r}")

        def stop_task():
            publish()
            clear()

        try:
            worker = threading.Thread(target=stop_task, daemon=True)
            worker.start()
        except RuntimeError:
            worker = None
            publish()
        try:
            done = self.robot is None or self.pendant.halt()
        except Exception as error:
            log.error(f"직접 정지 실패: {error!r}")
            done = False
        if worker:
            worker.join(timeout=2.0)
            if worker.is_alive():
                raise Refused("작업 노드에 멈춤이 전달됐는지 확인할 수 없습니다. 비상정지 버튼을 누르세요.")
        else:
            clear()
        if count is None:
            raise Refused("작업 노드에 멈춤을 보내지 못했습니다. 비상정지 버튼을 누르세요.")
        self.say("warn", f"{who}: 멈춤")
        if self.robot is None and not count:
            raise Refused("로봇 노트북과 연결되지 않아 멈춤을 보내지 못했습니다. 비상정지 버튼을 누르세요.")
        if not done:
            raise Refused("정지 명령이 로봇에 전달되지 않았습니다. 비상정지 버튼을 누르세요.")

    def grip(self, width, force, request):
        width, force = float(width), float(force)
        if not 0 <= width <= grip.MAX_WIDTH or not grip.MIN_FORCE <= force <= grip.MAX_FORCE:
            raise Refused(f"폭은 0~{grip.MAX_WIDTH}mm, 힘은 {grip.MIN_FORCE}~{grip.MAX_FORCE}N입니다.")
        other = self.robot.other_program()
        if other:
            raise Refused(f"다른 프로그램({other})이 로봇을 쓰고 있습니다.")
        if self.gripping:
            raise Refused("그리퍼가 이미 움직이는 중입니다.")
        self.gripping = True
        try:
            self.say("info", f"그리퍼: {width:g}mm, {force:g}N")
            if request is not self.voice.keys.generation:
                return
            self.robot.gripper.move(width, force)
            self.width = self.robot.gripper.width()
        finally:
            self.gripping = False

    def save(self, name, replace):
        now = self.robot.read()
        self.points.save(name, now["posj"], now["posx"], self.slow.get("tcp", ""), replace)
        self.say("info", f"위치 저장: {name}")

    def delete(self, name):
        self.points.delete(name)
        self.say("info", f"위치 지움: {name}")

    def recover(self):
        self.robot.recover()
        self.say("warn", "로봇 상태 풀기를 보냈습니다.")

    def close(self):
        if self.pendant.owner is not None:
            self.pendant.halt("서버를 끄면서 멈췄습니다.")
        self.closing.set()
        self.link.close()


def same_site(headers):
    """다른 웹사이트가 이 주소로 몰래 명령을 보내지 못하게 한다."""
    origin = headers.get("origin")
    return origin is None or urlsplit(origin).netloc == headers.get("host")


def is_local(connection):
    """서버를 켠 노트북에서 연 화면인지. SSH 포트 연결도 여기에 들어간다."""
    host = connection.headers.get("host", "").rsplit(":", 1)[0]
    return connection.client is not None and connection.client.host in LOCAL and host in HERE


def code():
    """지금 켜진 코드의 브랜치와 커밋. 고친 것이 남아 있으면 그것도 알린다."""
    def git(*words):
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *words], capture_output=True, text=True, timeout=3, check=True).stdout.strip()
    try:
        return f"{git('branch', '--show-current') or '브랜치 없음'} {git('rev-parse', '--short', 'HEAD')}" + (" + 커밋 안 한 수정" if git("status", "--porcelain", "-uno") else "")
    except (OSError, subprocess.SubprocessError):
        return ""


def static_dir():
    near = Path(__file__).resolve().parent.parent / "static"            # 소스에서 바로 켤 때
    if near.is_dir():
        return near
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("gt_ui")) / "static"


def edit(shelf, message):
    """화면에서 온 값의 종류만 검사한다. 자리 규칙은 걸이판에서 확인한다."""
    kind = message["type"]
    if "mark" in message:
        shelf.same(message["mark"])
    if kind in ("empty", "number"):
        hook = message["hook"]
        if not isinstance(hook, str):
            raise ValueError
        if kind == "empty":
            return shelf.empty(hook)
        if type(message["no"]) is not int:
            raise ValueError
        return shelf.number(hook, message["no"])

    tool = message["tool"]
    if not isinstance(tool, str):
        raise ValueError
    if kind == "lies":
        return shelf.lies(tool)
    if kind == "stands":
        return shelf.stands(tool)
    if kind == "gone":
        return shelf.gone(tool)
    hooks = message["hooks"]
    if not isinstance(hooks, list) or not all(isinstance(h, str) for h in hooks):
        raise ValueError
    if kind == "home":
        return shelf.home(tool, hooks)
    front = message.get("front", False)
    if kind != "hung" or not hooks or not isinstance(front, bool):
        raise ValueError
    return shelf.hung(tool, hooks, front=front)


def make_app(desk):
    version = code()                                          # 켠 뒤에 브랜치를 바꿔도 켤 때의 것을 보인다
    app, pages = FastAPI(docs_url=None, redoc_url=None, openapi_url=None), static_dir()

    @app.middleware("http")
    async def fresh(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")        # 고친 뒤 옛 화면과 섞이지 않게
        return response

    @app.get("/")
    async def user_page():
        return FileResponse(pages / "dev.html")

    @app.get("/talk")
    async def talk_page():
        return FileResponse(pages / "talk.html")

    @app.get("/admin")
    async def admin_page(request: Request):
        if not is_local(request):
            raise HTTPException(403, "관리자 화면은 서버를 켠 노트북에서만 열립니다. http://localhost:8100/admin")
        if desk.robot is None:
            return HTMLResponse(NO_ADMIN, 404)
        return FileResponse(pages / "admin.html")

    def video(request, feed):
        async def frames():
            feed.viewers += 1
            last = 0
            try:
                while not await request.is_disconnected() and not desk.closing.is_set():
                    if feed.count != last:
                        last, data = feed.count, feed.jpeg
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                    await asyncio.sleep(0.03)
            finally:
                feed.viewers -= 1
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/camera")
    async def camera(request: Request):
        return video(request, desk.link)

    @app.get("/webcam")
    async def webcam(request: Request):
        return video(request, desk.link.webcam)

    async def talk(socket, state, handle, every):
        """상태를 주기적으로 보내고 명령을 하나씩 처리한다. 거절한 이유도 화면에 돌려준다."""
        await socket.accept()
        sending = asyncio.Lock()

        async def send(data):
            async with sending:
                await socket.send_text(json.dumps(data, ensure_ascii=False))

        async def push():
            turn = 0
            while True:                                      # 마이크 소리 막대는 0.1초마다, 나머지는 every번마다
                news = []
                try:
                    if turn % every == 0:
                        news.append({"type": "state", **state()})
                    news.append({"type": "voice", **desk.voice.fast(), **desk.force()})
                except Exception as error:                   # 하나를 못 만들어도 화면이 소리 없이 멈추면 안 된다
                    log.error(f"화면에 보낼 상태를 만들지 못했습니다: {error!r}", throttle_duration_sec=5.0)
                for data in news:
                    await send(data)
                turn += 1
                await asyncio.sleep(0.1)

        editing = asyncio.Lock()

        async def answer(message):
            try:
                if message.get("type") in EDITS:
                    async with editing:                      # 고친 순서를 지키되 멈춤은 기다리지 않는다
                        note = await asyncio.to_thread(handle, message)
                else:
                    note = await asyncio.to_thread(handle, message)
                await send({"type": "done", "of": message.get("type"), **({"note": note} if note else {})})
            except EXPECTED as why:
                await send({"type": "refused", "of": message.get("type"), "text": str(why)})
            except (TypeError, ValueError, KeyError):
                await send({"type": "refused", "of": message.get("type"), "text": "잘못된 명령입니다."})

        desk.link.watchers += 1
        pushing, jobs = asyncio.create_task(push()), set()
        try:
            while True:
                raw = await socket.receive_text()
                request = desk.voice.keys.generation
                message = json.loads(raw)
                if not isinstance(message, dict):
                    message = {}
                if message.get("type") in ("write", "command", "grip", "move", "recover"):
                    message["request"] = request
                if message.get("type") == "beat":
                    desk.pendant.beat(id(socket))
                elif message.get("type") in ("stop", "grip", "command", "write", *EDITS):      # 앞의 명령을 기다리지 않는다
                    job = asyncio.create_task(answer(message))
                    jobs.add(job)
                    job.add_done_callback(jobs.discard)
                else:
                    await answer(message)
        except (WebSocketDisconnect, ValueError, AttributeError, RuntimeError):
            pass
        finally:
            desk.link.watchers -= 1
            pushing.cancel()

    @app.websocket("/ws/user")
    async def user_socket(socket: WebSocket):
        if not same_site(socket.headers):
            return await socket.close(1008)

        sent = {"turns": 0, "events": 0}

        def state():
            data = desk.user(sent["turns"], sent["events"])
            data["local"] = is_local(socket)
            for name in sent:                                # 둘을 따로 세야 그 사이에 생긴 것을 빠뜨리지 않는다
                if data[name]:
                    sent[name] = data[name][-1]["id"]
            return data

        def handle(message):
            kind = message["type"]
            if kind == "stop":
                desk.stop("사용자")
            elif kind == "write":
                desk.voice.write(message["text"], message["request"])
            elif kind == "talk":
                desk.voice.talk()
            elif kind in ("hooks", "retry_hooks"):
                if not is_local(socket):
                    raise PlaceError("후크는 서버를 켠 컴퓨터에서만 고칠 수 있어요.")
                if kind == "hooks":
                    return desk.shelf.edit_hooks(message["version"], message["hooks"])
                desk.shelf.look()
                return desk.shelf.now["note"]
            elif kind in EDITS:
                edit(desk.shelf, message)
            elif kind == "mute":
                desk.voice.mute(message["on"])
            elif kind == "wake":
                if not isinstance(message["on"], bool):
                    raise ValueError
                desk.voice.listen_for_wake(message["on"])
            else:
                raise ValueError
        await talk(socket, state, handle, 4)

    @app.websocket("/ws/admin")
    async def admin_socket(socket: WebSocket):
        if desk.robot is None or not is_local(socket) or not same_site(socket.headers):
            return await socket.close(1008)
        me, sent = id(socket), {"id": 0}

        def state():
            data = desk.full(sent["id"])
            if data["events"]:
                sent["id"] = data["events"][-1]["id"]
            return data

        def handle(message):
            kind = message["type"]
            if kind == "stop":
                desk.stop("관리자")
            elif kind in ("move", "grip", "recover") and message["request"] is not desk.voice.keys.generation:
                return
            elif kind == "move":
                desk.pendant.start(me, message)
            elif kind == "release":
                desk.pendant.release(me)
            elif kind == "command":
                desk.command(message.get("action"), message.get("tool"), "관리자", message["request"])
            elif kind == "grip":
                desk.grip(message["width"], message["force"], message["request"])
            elif kind == "save":
                desk.save(message["name"], bool(message.get("replace")))
            elif kind == "delete":
                desk.delete(message["name"])
            elif kind == "recover":
                desk.recover()
            else:
                raise ValueError
        desk.admins += 1
        try:
            await talk(socket, state, handle, 2)
        finally:
            desk.admins -= 1
            await asyncio.to_thread(desk.pendant.leave, me)

    @app.get("/robot")
    def robot_skin():
        """로봇 겉모양의 삼각형. 바뀌지 않으므로 3D를 처음 열 때 한 번만 받는다."""
        return Response(shell.skin(), media_type="application/octet-stream")

    @app.websocket("/ws/space")
    async def space_socket(socket: WebSocket):
        """3D 자료. 바뀐 것만 보낸다. 앞 4바이트는 0=저장한 맵 1=지금 보이는 점 2=로봇 공 3=후크 면 4=겉모양의 자리 5=작업장 면 6=쌓이는 지도 7=구분한 점"""
        if not same_site(socket.headers):
            return await socket.close(1008)
        await socket.accept()
        await asyncio.to_thread(desk.space.load)
        await asyncio.to_thread(shell.skin)

        async def push():
            sent, told = [b""] * 7, None
            check = 0
            while True:
                if time.monotonic() >= check:
                    file = await asyncio.to_thread(latest_parts)
                    check = time.monotonic() + 2
                parts, about = desk.space.parts()
                about = dict(about, classified=file is not None, folder=str(settings.DATA_DIR))
                if about != told or about["live"]:
                    told = about
                    await socket.send_text(json.dumps({**about, "floor": (desk.table or 0.0) / 1000}, ensure_ascii=False))
                for kind, data in enumerate(parts):
                    if data is not sent[kind] and data != sent[kind]:
                        sent[kind] = data
                        await socket.send_bytes(kind.to_bytes(4, "little") + data)
                await asyncio.sleep(0.1)

        desk.link.lookers += 1
        pushing = asyncio.create_task(push())
        try:
            while True:
                if await socket.receive_text() == "parts":
                    file = await asyncio.to_thread(latest_parts)
                    if not file:
                        await socket.send_text(json.dumps({"split": {"error": "구분한 스캔이 없음"}}))
                        continue
                    info, points = await asyncio.to_thread(read_parts, file)
                    await socket.send_text(json.dumps({"split": info}))
                    if points:
                        await socket.send_bytes((7).to_bytes(4, "little") + points)
        except (WebSocketDisconnect, RuntimeError, KeyError):
            pass
        finally:
            desk.link.lookers -= 1
            pushing.cancel()

    @app.get("/setup")
    async def setup():
        return {"code": version, "tools": dict(TOOLS), "able": desk.shelf.able(), "steps": STEPS, "far": FAR, "turn": TURN,
                "width": grip.MAX_WIDTH, "force": [grip.MIN_FORCE, grip.MAX_FORCE, grip.FORCE]}

    graph.mount(app, desk, same_site)
    tool_page.mount(app, desk, same_site, is_local, pages)
    app.mount("/static", StaticFiles(directory=pages), name="static")
    return app


def surface():
    """책상 면의 높이. table_z는 닫힌 손끝이 책상에 닿을 때의 TCP 높이다."""
    from gt_control.common.tool_shoot import TIP
    return float(settings.load()["table_z"]) - TIP


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=("fake", "remote", "virtual", "real"), default="fake")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--no-mic", action="store_true", help="마이크를 쓰지 않는다")
    parser.add_argument("--lan", action="store_true", help="다른 기기에서도 사용자 화면을 연다")
    args = parser.parse_args()
    if args.robot == "fake":                                 # 연습 중에 한 말이 켜져 있는 로봇에 가지 않게 떼어 놓는다
        os.environ.update(ROS_DOMAIN_ID="87", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)              # 끌 때 정지를 먼저 보내야 한다
    node = rclpy.create_node("gt_ui")
    if args.robot == "fake":
        robot, link = FakeRobot(), FakeLink()
    elif args.robot == "remote":
        robot, link = None, RosLink(node, lan=True)
    else:
        robot = RosRobot(node, RealGripper() if args.robot == "real" else FakeGripper())
        link = RosLink(node)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:                    # 서버를 끌 때
            pass
    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    points = Points(os.path.join(settings.DATA_DIR, f"ui_points{'' if args.robot == 'real' else '_' + args.robot}.json"))
    desk = Desk(robot, link, args.robot, points, surface(), Places())
    desk.voice.speaker = Speaker()
    desk.run()
    desk.say("info", {"fake": "연습용으로 켰습니다. 로봇에 연결하지 않습니다.", "virtual": "가상 모드로 켰습니다.",
                      "remote": "유선랜으로 로봇 노트북과 이어서 켰습니다.", "real": "실제 로봇으로 켰습니다."}[args.robot])
    time.sleep(1.0)                                          # 다른 노드를 찾을 시간
    if args.no_mic:
        desk.voice.off("마이크를 끄고 켰습니다. 글로 써 주세요.")
    elif "listen" in node.get_node_names():                  # 둘이 같이 들으면 명령이 두 번 나간다
        desk.voice.off("다른 음성 창이 마이크를 듣고 있습니다. 그 창을 닫고 화면을 다시 켜면 여기서 듣습니다.")
        log.warning(desk.voice.note)
    else:
        desk.voice.start()
    log.info(f"사용자 http://localhost:{args.port}" + ("" if robot is None else f"  관리자 http://localhost:{args.port}/admin"))
    try:
        uvicorn.run(make_app(desk), host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port, log_level="warning",
                    timeout_graceful_shutdown=2)
    except KeyboardInterrupt:
        pass
    finally:
        desk.close()
        rclpy.try_shutdown()                                 # 듣기는 이것을 보고 끝난다
        thread.join(timeout=3.0)
    sys.exit(0)


if __name__ == "__main__":
    main()
