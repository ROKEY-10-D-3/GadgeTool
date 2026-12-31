"""연습용 로봇으로 서버를 실제로 켜고 화면 대신 웹소켓으로 확인한다."""
import asyncio
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import uvicorn
import websockets
from fastapi import WebSocketDisconnect
from gt_task.places import PlaceError
from gt_ui import shell
from gt_ui.links import FakeLink
from gt_voice.tool_db import ToolDBError
from gt_ui.moves import Points
from gt_ui.robots import FakeRobot
from gt_ui.server import Desk, make_app, same_site


@pytest.fixture(autouse=True)
def graph(monkeypatch):
    graph = Mock()
    monkeypatch.setattr("gt_ui.server.graph", graph)
    return graph


@pytest.fixture
def site(tmp_path, monkeypatch):
    shelf = Mock(now={"ok": False}, read_at=time.monotonic())
    shelf.hear.return_value, shelf.able.return_value = False, ["hammer"]
    monkeypatch.setattr("gt_ui.server.Shelf", lambda *_: shelf)
    robot = FakeRobot()
    desk = Desk(robot, FakeLink(), "fake", Points(str(tmp_path / "p.json")), 11.6)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(make_app(desk), port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    desk.run()
    while not server.started:
        time.sleep(0.01)
    yield robot, desk, port
    desk.close()
    server.should_exit = True
    thread.join(5)


def talk(port, path, work, **options):
    async def run():
        async with websockets.connect(f"ws://127.0.0.1:{port}{path}", **options) as ws:
            async def ask(**message):
                await ws.send(json.dumps(message))
                while True:
                    reply = json.loads(await asyncio.wait_for(ws.recv(), 3))
                    if reply["type"] not in ("state", "voice") and reply["of"] == message["type"]:
                        return reply
            return await work(ws, ask)
    return asyncio.run(run())


MOVE = {"type": "move", "kind": "joint", "axis": 0, "way": 1, "speed": 100, "step": None}


def test_hold_and_release(site):
    robot, _, port = site

    async def work(ws, ask):
        assert (await ask(**MOVE))["type"] == "done"
        for _ in range(6):                                   # 신호를 보내는 동안은 계속 간다
            await asyncio.sleep(0.1)
            await ws.send('{"type": "beat"}')
        assert robot.busy()
        await ask(type="release")
        assert not robot.busy()
    talk(port, "/ws/admin", work)
    assert 8 < robot.read()["posj"][0] < 20


def test_stops_without_signal(site):
    robot, _, port = site

    async def work(ws, ask):
        await ask(**MOVE)
        await asyncio.sleep(0.7)
        assert not robot.busy()
    talk(port, "/ws/admin", work)


def test_stops_when_screen_closes(site):
    robot, _, port = site

    async def work(ws, ask):
        assert (await ask(**{**MOVE, "step": 10.0, "speed": 5}))["type"] == "done"
        assert robot.busy()
    talk(port, "/ws/admin", work)
    time.sleep(0.2)
    assert not robot.busy()


def test_user_can_stop_but_not_move(site):
    robot, desk, port = site

    async def admin(ws, ask):
        await ask(**{**MOVE, "step": 10.0, "speed": 5})

        async def user(_, tell):
            assert (await tell(**MOVE))["type"] == "refused"
            assert (await tell(type="grip", width=0, force=10))["type"] == "refused"
            assert robot.busy()
            assert (await tell(type="stop"))["type"] == "done"
        await asyncio.to_thread(talk, port, "/ws/user", user)
        assert not robot.busy()
    talk(port, "/ws/admin", admin)


def said(desk):
    return [(t["how"], t["heard"], t["kind"], t["action"], t["tool"]) for t in desk.turns]


@pytest.fixture(autouse=True)
def no_db(monkeypatch):
    def fail(self):
        raise ToolDBError("꺼짐")
    monkeypatch.setattr("gt_ui.voice.ToolDB.tool_aliases", fail)


def test_writing_without_microphone(site, no_db):
    robot, desk, port = site
    sent = []
    desk.link.send = lambda *command: sent.append(command) or 1

    async def work(_, ask):
        for text in ("망치 줘", "자 좀 잡아줘", "아무 말", "망치랑 톱 줘", "취소", "  "):
            assert (await ask(type="write", text=text))["type"] == "done"
        robot.start_joint([50, 0, 90, 0, 90, 0], 5)
        await ask(type="write", text="멈춰!")
        assert not robot.busy()
    talk(port, "/ws/user", work)
    assert sent == [("deliver", "hammer"), ("hold", ""), ("cancel", ""), ("stop", "")]
    assert [t[2] for t in said(desk)] == ["command", "command", "ask", "ask", "command", "command"]


def test_tells_when_nobody_listens(site, no_db):
    _, desk, port = site
    desk.link.send = lambda *_: 0

    async def work(_, ask):
        await ask(type="write", text="망치 줘")
    talk(port, "/ws/user", work)
    assert desk.turns[-1]["kind"] == "error" and "작업 노드" in desk.turns[-1]["answer"]


class Listener:
    """마이크 대신 정해진 순서로 알려 주는 ListenNode"""

    def __init__(self, button, on_event):
        self.button, self.tell, self.gone = button, on_event, threading.Event()

    def run(self):
        self.tell("waiting", "하이 가제툴")
        self.tell("level", (300.0, 200.0))
        self.tell("score", (0.4, 0.3))
        while not self.gone.wait(0.01):
            text = self.button.read()
            if text == "":                                    # 바로 말하기
                self.tell("listening")
                self.tell("transcribing")
                if self.tell("text", "멈춰") is not True:     # ListenNode는 이때 GPT에 물어 놓기로 알아들을 수 있다
                    self.tell("command", ("release", ""))
                self.tell("waiting", "하이 가제툴")
            elif text:
                self.tell("text", text)
                self.tell("command", ("deliver", "hammer"))
                self.tell("waiting", "하이 가제툴")

    def destroy_node(self):
        pass


def test_microphone(site, monkeypatch):
    robot, desk, port = site
    ears = []
    desk.voice.start(lambda **a: ears.append(Listener(**a)) or ears[0])

    async def work(ws, ask):
        await asyncio.sleep(0.3)
        while True:
            now = json.loads(await ws.recv())
            if now["type"] == "voice":
                break
        assert (now["ear"], now["phrase"], now["mic"], now["score"]) == ("waiting", "하이 가제툴", True, 0.4)
        await ask(type="write", text="망치 줘")
        await asyncio.sleep(0.1)
        robot.start_joint([50, 0, 90, 0, 90, 0], 5)
        await ask(type="talk")
        await asyncio.sleep(0.1)
        assert not robot.busy()                              # 말로 한 "멈춰"도 로봇을 멈춘다
        await ask(type="mute", on=True)
        assert ears[0].button.muted
    talk(port, "/ws/user", work)
    ears[0].gone.set()
    assert said(desk) == [("글", "망치 줘", "command", "deliver", "hammer"), ("말", "멈춰", "command", "stop", "")]


@pytest.mark.parametrize("text, action", [
    ("멈춰!", "stop"), ("멈추세요", "stop"), ("멈춰 주세요", "stop"), ("그만", "stop"), ("그만해 주세요", "stop"), ("빨리 멈춰", "stop"),
    ("멈춰 멈춰!", "stop"), ("잠깐만요", "stop"), ("취소할게", "cancel"), ("작업 취소", "cancel"), ("됐어요", "cancel"),
    ("망치 그만 줘", ""), ("멈추지 마", ""), ("그만 놔줘", ""), ("취소하지 마", "")])
def test_stop_and_cancel_words(site, no_db, text, action):
    _, desk, _ = site
    got = []
    desk.say_command = lambda how, said, action, tool: got.append(action)
    desk.shelf.hear = lambda *_: False
    assert desk.voice.event("text", text) is bool(action) and got == [action] * bool(action)


def test_microphone_failure_leaves_typing(site, no_db):
    _, desk, port = site

    def broken(**_):
        raise RuntimeError("마이크 없음")
    import rclpy
    rclpy.init()
    try:
        desk.voice.listen(broken)
    finally:
        rclpy.shutdown()
    assert desk.voice.state == "off" and "글로" in desk.voice.note
    desk.voice.write("망치 줘")
    assert desk.turns[-1]["tool"] == "hammer"


def test_typing_without_mic_recommends_hung_tool(site, no_db, monkeypatch):
    """마이크가 없어도 작업을 물으면 걸린 공구를 권하고, 좋다고 한 뒤에만 보낸다."""
    _, desk, _ = site
    rows = [dict(tool=t, present=None, absent=None, hooks=hooks, place=None) for t, hooks in (("monkey_wrench", []), ("wrench", [4]))]
    monkeypatch.setattr("gt_ui.voice.ToolDB.tools_for", lambda self, action, material: rows)
    sent = []
    monkeypatch.setattr(desk.link, "send", lambda *command: sent.append(command) or 1)
    desk.voice.write("볼트 조이려면 뭐 써?")
    assert desk.turns[-1]["kind"] == "ask" and "4번 렌치" in desk.turns[-1]["answer"] and not sent
    desk.voice.write("네")
    assert sent == [("deliver", "wrench")]
    desk.voice.write("볼트 조이려면 뭐 써?")
    desk.voice.write("취소")
    desk.voice.write("네")
    assert sent == [("deliver", "wrench"), ("cancel", "")]


def test_remote_has_no_admin(site):
    _, desk, port = site
    desk.robot = None
    desk.link.bridge = lambda: False
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/admin")
    with pytest.raises(websockets.exceptions.InvalidStatusCode):
        talk(port, "/ws/admin", None)
    desk.link.send = lambda *_: 0

    async def work(_, ask):
        assert "비상정지" in (await ask(type="stop"))["text"]
    talk(port, "/ws/user", work)


def test_strange_messages_do_not_close(site):
    _, _, port = site

    async def work(_, ask):
        for message in ({"type": "grip"}, {"type": "grip", "width": 500, "force": 10}, {"type": "grip", "width": "nan", "force": 10},
                        {"type": "nothing"}, {"type": "save", "name": None}, {**MOVE, "speed": "fast"}):
            assert (await ask(**message))["type"] == "refused", message
    talk(port, "/ws/admin", work)


@pytest.mark.parametrize("path,headers", [("/ws/admin", {"Host": "192.168.1.32:8100"}), ("/ws/admin", {"Host": "evil.example"}),
                                          ("/ws/admin", {"Origin": "http://evil.example"}), ("/ws/user", {"Origin": "http://evil.example"})])
def test_other_sites_are_refused(site, path, headers):
    _, _, port = site

    async def try_open():
        # Host를 바꾸려면 직접 말을 건다
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        lines = {"Host": f"127.0.0.1:{port}", "Upgrade": "websocket", "Connection": "Upgrade",
                 "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version": "13", **headers}
        writer.write((f"GET {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in lines.items()) + "\r\n").encode())
        first = await asyncio.wait_for(reader.readline(), 3)
        writer.close()
        return first
    assert b"403" in asyncio.run(try_open())


def test_pages(site):
    _, _, port = site

    def get(path, **headers):
        try:
            return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers)).status
        except urllib.error.HTTPError as error:
            return error.code
    assert [get(p) for p in ("/", "/talk", "/admin", "/setup", "/static/admin.js", "/static/dev.js")] == [200] * 6
    assert get("/admin", Host="192.168.1.32:8100") == 403 and get("/", Host="192.168.1.32:8100") == 200


def test_every_level_is_logged(site):
    _, desk, _ = site
    for level in ("info", "warn", "error", "info"):
        desk.say(level, level)
    assert [e["level"] for e in desk.events][-4:] == ["info", "warn", "error", "info"]


def test_space(tmp_path, monkeypatch):
    """웹소켓에 관절각과 점을 넣는다. 지도와 카메라가 따로 끊겨도 저장한 맵과 면은 한 번만 보낸다."""
    import numpy as np
    from gt_control.common.cloud_view import save_ply
    from gt_ui.links import Link
    from gt_ui.space3d import Space3D

    async def directly(work):
        return work()

    monkeypatch.setattr(asyncio, "to_thread", directly)

    desk = SimpleNamespace(robot=None, link=Link(), now=None, width=None, mode="remote",
                           shelf=Mock(now={"ok": False}, read_at=0), table=11.6)
    desk.space = Space3D(desk)
    save_ply(tmp_path / "cloud.ply", np.array([[100., 200., 300.]]), np.array([[1, 2, 3]], np.uint8))
    monkeypatch.setattr("gt_ui.hooks.FOLDER", Path(__file__).resolve().parents[2] / "gt_control/test/scene")
    monkeypatch.setattr("gt_ui.space3d.MAP", tmp_path / "cloud.ply")
    monkeypatch.setattr("gt_ui.server.settings.DATA_DIR", str(tmp_path))
    endpoint = next(r.endpoint for r in make_app(desk).routes if r.path == "/ws/space")
    scans = desk.link.scans
    scans["robot"] = time.monotonic(), bytes(20)
    scans["joints"] = time.monotonic(), [0, 0, 90, 0, 90, 0]

    async def work():
        sent, messages = [], asyncio.Queue()

        async def until(kind):
            while True:
                data = await asyncio.wait_for(messages.get(), 3)
                if isinstance(data, bytes):
                    number = int.from_bytes(data[:4], "little")
                    sent.append(number)
                    if number == kind:
                        return data[4:]
                elif kind == "text":
                    return json.loads(data)

        async def receive():
            about = await until("text")
            assert not about["classified"]
            assert "저장해 둔" in about["map"]["scan"] and "cloud_share" in about["map"]["live"]
            data = await until(0)
            assert np.allclose(np.frombuffer(data[:12], "<f4"), [.1, .2, .3]) and data[12:15] == bytes([1, 2, 3])
            assert await until(2) == bytes(20)
            assert await until(3) == desk.space.hooks
            if shell.skin():
                before = await until(4)
                assert len(before) == 13 * 64
            assert await until(5) == desk.space.clean
            scans["joints"] = time.monotonic(), [20, 0, 90, 0, 90, 0]
            scans["live"] = time.monotonic(), b"l" * 16
            scans["map"] = time.monotonic(), b"m" * 16
            assert (await until("text"))["live"]
            assert await until(1) == b"l" * 16
            if shell.skin():
                assert await until(4) != before
            assert await until(6) == b"m" * 16
            scans["live"] = time.monotonic() - 9, b"l" * 16
            assert await until(1) == b""
            assert desk.space.parts()[0][6] == b"m" * 16
            scans["map"] = time.monotonic() - 9, b"m" * 16
            assert await until(6) == b""
            assert all(sent.count(n) == 1 for n in (0, 3, 5))
            assert desk.link.lookers == 1
            raise WebSocketDisconnect()

        await endpoint(SimpleNamespace(headers={}, accept=AsyncMock(), receive_text=receive,
                                       send_text=messages.put, send_bytes=messages.put))
        assert desk.link.lookers == 0 and sent[-1] == 6
    asyncio.run(work())


def test_board_messages(graph, monkeypatch):
    async def directly(work, message):
        return work(message)

    monkeypatch.setattr(asyncio, "to_thread", directly)
    desk = Mock()
    desk.user.return_value = {"turns": [], "shelf": {"ok": True}}
    desk.voice.fast.return_value, desk.force.return_value, desk.link.watchers = {}, {}, 0
    desk.shelf.edit_hooks.return_value = ""
    desk.shelf.empty.side_effect = PlaceError("두 후크에 걸려 있어요.")
    app = make_app(desk)
    graph.mount.assert_called_once_with(app, desk, same_site)
    endpoint = next(r.endpoint for r in app.routes if r.path == "/ws/user")
    hung = {"type": "hung", "tool": "hammer", "hooks": ["a", "b"]}
    number = {"type": "number", "hook": "a", "no": 2}
    good = [hung, dict(hung, front=True), dict(hung, type="home"), number,
            {"type": "lies", "tool": "hammer"}, {"type": "gone", "tool": "hammer"}]
    bad = [dict(hung, tool=[]), dict(hung, hooks="a"), dict(hung, hooks=[1]), dict(hung, hooks=[]),
           dict(hung, front=1), dict(hung, front="false"), dict(number, no=True), dict(number, no="2"),
           {"type": "empty", "hook": 1}, {"type": "lies", "tool": None}, {"type": "gone"}]

    async def work():
        replies = asyncio.Queue()
        requests = asyncio.Queue()

        async def receive():
            message = await requests.get()
            if message is None:
                raise WebSocketDisconnect()
            return message

        socket = SimpleNamespace(headers={}, accept=AsyncMock(), receive_text=receive,
                                 send_text=AsyncMock(side_effect=lambda data: replies.put_nowait(json.loads(data))))
        job = asyncio.create_task(endpoint(socket))

        async def ask(message):
            await requests.put(json.dumps(message))
            while True:
                reply = await asyncio.wait_for(replies.get(), 2)
                if reply["type"] in ("refused", "done"):
                    return reply

        change = {"type": "hooks", "version": "v", "hooks": []}
        socket.headers["host"] = "localhost:8100"
        socket.client = SimpleNamespace(host="192.168.1.11")
        for message in (change, {"type": "retry_hooks"}):
            assert (await ask(message))["type"] == "refused"
        socket.client.host = "127.0.0.1"
        assert (await ask(change))["type"] == "done"
        for message in bad:
            assert (await ask(message))["type"] == "refused"
        for message in good:
            assert await ask(message) == {"type": "done", "of": message["type"]}
        assert await ask({"type": "empty", "hook": "a"}) == {
            "type": "refused", "of": "empty", "text": "두 후크에 걸려 있어요."}
        await requests.put(None)
        await job

    asyncio.run(work())
    assert desk.shelf.method_calls == [
        call.edit_hooks("v", []), call.hung("hammer", ["a", "b"], front=False), call.hung("hammer", ["a", "b"], front=True),
        call.home("hammer", ["a", "b"]), call.number("a", 2), call.lies("hammer"), call.gone("hammer"),
        call.empty("a")]


def test_space_parts(monkeypatch):
    async def directly(work, *args):
        return work(*args)

    monkeypatch.setattr(asyncio, "to_thread", directly)
    desk = Mock(table=0)
    desk.link.lookers = 0
    desk.space.parts.return_value = ([b""] * 7, {"live": False})
    monkeypatch.setattr(shell, "skin", Mock())
    monkeypatch.setattr("gt_ui.server.latest_parts", lambda: Path("parts.npz"))
    read = Mock(return_value=({"at": "12:34"}, bytes(16)))
    monkeypatch.setattr("gt_ui.server.read_parts", read)
    endpoint = next(r.endpoint for r in make_app(desk).routes if r.path == "/ws/space")

    async def work():
        messages = asyncio.Queue()

        async def receive():
            if not read.called:
                assert json.loads(await asyncio.wait_for(messages.get(), 2))["classified"]
                return "parts"
            assert json.loads(await messages.get())["split"]["at"] == "12:34"
            assert await messages.get() == (7).to_bytes(4, "little") + bytes(16)
            raise WebSocketDisconnect()

        await endpoint(SimpleNamespace(headers={}, accept=AsyncMock(), receive_text=receive,
                                       send_text=messages.put, send_bytes=messages.put))
    asyncio.run(work())
    read.assert_called_once_with(Path("parts.npz"))


def test_개발_화면은_꺼진_것과_대화를_함께_받음(site):
    _, desk, port = site
    desk.turn("글", "망치 줘", "command", "알아들음")
    desk.say("info", "보냄")

    async def work(ws, ask):
        first, again = [json.loads(await ws.recv()) for _ in range(1)][0], None
        while not again:
            data = json.loads(await asyncio.wait_for(ws.recv(), 3))
            again = data if data["type"] == "state" else None
        return first, again
    first, again = talk(port, "/ws/user", work)
    assert first["turns"][-1]["answer"] == "알아들음" and first["events"][-1]["text"] == "보냄"
    assert not again["turns"] and not again["events"]                     # 같은 것을 두 번 보내지 않는다
    assert first["health"][0]["name"] == "DB" and not first["health"][0]["ok"] and first["health"][0]["fix"]


def test_상태를_한번_못_만들어도_계속_보냄(site):
    _, desk, port = site
    real, desk.health = desk.health, Mock(side_effect=RuntimeError("고장"))

    async def work(ws, _):
        got = {json.loads(await asyncio.wait_for(ws.recv(), 3))["type"] for _ in range(6)}
        assert got == {"voice"}
        desk.health = real
        while json.loads(await asyncio.wait_for(ws.recv(), 3))["type"] != "state":
            pass
    talk(port, "/ws/user", work)


def test_시동어만_끄고_켬(site):
    _, desk, port = site

    async def work(_, ask):
        assert (await ask(type="wake", on=False))["type"] == "done"
        assert desk.voice.fast()["wake"] is False
        assert (await ask(type="wake", on="false"))["type"] == "refused"
        assert desk.voice.fast()["wake"] is False
    talk(port, "/ws/user", work)
