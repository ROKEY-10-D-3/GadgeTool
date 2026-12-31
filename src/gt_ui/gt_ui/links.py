"""명령, 작업 상태, 카메라. 연습용(FakeLink)과 ROS 토픽(RosLink)이 같은 함수를 가진다."""
import json
import math
import re
import threading
import time
from collections import deque

from gt_ui import seen
from gt_ui.voice import TOOLS
from rclpy.logging import get_logger

CAMERA, LAN_CAMERA = "/camera/color/image_raw", "/camera_view/compressed"
LAN_WEBCAM = "/webcam_view/compressed"
WIDTH, FPS, QUALITY = 960, 8.0, 70       # 사람이 보는 화면이라 줄여서 보낸다
KINDS = {"대기", "확인 중", "이동 중", "확인 대기", "완료", "거절", "취소", "중단", "잠김"}
WORKS = {"deliver", "deliver_left", "deliver_right", "return", "check", "catch", "nut", "register"}      # give_task와 tool_task만 받는 명령
RULER = {"hold", "release"}                       # ruler_task도 받는 명령
BUSY = "작업 중이라 새 요청을 받지 않았어요."      # 단계는 그대로이고 뒤에 잠깐 붙는 글(gt_task/task_state.py)
log = get_logger("ui_link")


def stamp(message):
    at = getattr(getattr(message, "header", None), "stamp", None)
    return at.sec + at.nanosec * 1e-9 if at else 0


class Feed:
    """고정 웹캠의 마지막 한 장과 보는 수. note는 안 나오는 까닭"""

    def __init__(self):
        self.jpeg, self.count, self.viewers, self.seen, self.note = None, 0, 0, 0.0, ""

    def take(self, data):
        self.jpeg = data
        self.count, self.seen = self.count + 1, time.monotonic()

    def state(self):
        ok = time.monotonic() - self.seen < 2.0
        return {"ok": ok, "note": "" if ok else self.note}


class Link:
    def __init__(self):
        self.webcam = Feed()
        self.task, self.other = "", lambda action, tool: None      # other: 다른 노드가 보낸 명령을 들었을 때
        self.jpeg, self.count, self.viewers, self.seen = None, 0, 0, 0.0

        self.watchers, self.push = 0, (0, 0.0, None)         # 화면을 보는 수, 외력(번호, 받은 시각, [X, Y, Z])
        self.lookers, self.scans = 0, {}                     # 3D 화면을 보는 수, {이름: (받은 시각, 자료)}
        self.found = (0.0, None)                             # 인식한 공구: (받은 시각, 자료)

    def task_state(self):
        return "", self.task

    def scan(self, name):
        """cloud_share가 보낸 3D 자료. 끊기면 빈 것을 준다. 지도는 1초에 한 번 온다."""
        return self.received(name)[0]

    def received(self, name):
        when, data = self.scans.get(name, (0.0, b""))
        age = time.monotonic() - when
        return (data, age) if data and age < 4.0 else (b"", None)

    def captured(self, at, limit):
        return time.monotonic()

    def take_tools(self, text):
        """tools_seen 하나를 받는다. 잘못된 글이 와도 화면과 통신은 계속되어야 한다."""
        try:
            data, bad = seen.clean(text)
        except ValueError as why:
            log.warning(f"tools_seen을 읽지 못했습니다: {why}", throttle_duration_sec=5.0)
            return
        if bad:
            log.warning(f"tools_seen에서 모르는 이름이거나 잘못 적힌 공구 {bad}개를 뺐습니다.", throttle_duration_sec=5.0)
        when = self.captured(json.loads(text).get("stamp"), seen.GONE)
        if when is not None:
            self.found = (when, data)

    def seen_tools(self):
        """인식한 공구와 지난 시간(age, 초). 오래되면 None"""
        when, data = self.found
        age = time.monotonic() - when
        return {**data, "age": round(age, 2)} if data and age < seen.GONE else None

    def force(self):
        """랜으로 받은 외력 (번호, 값). 1초 동안 오지 않으면 값이 None"""
        number, when, values = self.push
        return number, values if time.monotonic() - when < 1.0 else None

    def ready(self, action):
        """명령을 받을 노드가 켜져 있는지. 여기서 알 수 없으면 None"""
        return True

    def step_age(self):
        """공구 작업의 지금 단계가 시작된 뒤 지난 시간(초)"""
        return None

    def camera_ok(self):
        return time.monotonic() - self.seen < 2.0

    def close(self):
        """서버를 끌 때"""


class FakeLink(Link):
    """작업 노드가 없으므로 전달 단계만 글로 흉내 낸다. 카메라와 공구 인식도 그림으로 흉내 낸다."""
    STEPS = ("공구로 가는 중", "잡는 중", "가져오는 중", "내려놓는 중", "전달함")
    # 1280x720 화면에서 (이름, 점수, 모양, 움직이는 폭)
    SHOWN = (("hammer", 0.91, [[420, 200], [580, 200], [580, 250], [515, 250], [515, 520], [485, 520], [485, 250], [420, 250]], 110),
             ("wrench", 0.78, [[820, 240], [850, 270], [880, 240], [890, 300], [862, 325], [862, 540], [838, 540], [838, 325], [810, 300]], 0),
             ("file", 0.42, [[960, 590], [1210, 560], [1213, 585], [963, 615]], 0))

    def __init__(self):
        super().__init__()
        self.turn = 0

    def send(self, action, tool, hooks=()):
        self.turn += 1
        if action.startswith("deliver"):
            threading.Thread(target=self.play, args=(self.turn,), daemon=True).start()
        else:
            self.task = {"cancel": "취소함", "stop": "멈춤", "check": "걸이판을 보는 시늉", "hold": "자를 누르는 중", "release": "자를 놓음",
                         "catch": "든 자를 잡는 시늉", "nut": "너트에 맞추는 시늉", "register": "새 공구를 재는 시늉",
                         "return": f"{TOOLS.get(tool, tool)} 거는 시늉"}[action]
        return 1

    def practice(self):
        """연습용 카메라 화면과 인식 결과. 같은 모양이라 겹쳐 그린 선이 맞는지 볼 수 있다."""
        move, shapes, tools = math.sin(time.monotonic() / 4), [], []
        for name, conf, shape, wide in self.SHOWN:
            shape = [[x + wide * move, y] for x, y in shape]
            shapes.append(shape)
            xs, ys = zip(*shape)
            box = [min(xs), min(ys), max(xs), max(ys)]
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            tools.append({"name": name, "conf": conf, "box": box, "outline": shape if conf > seen.SURE else None,
                          "xyz": [300 + (720 - y) * 0.4, (640 - x) * 0.4, 20.0]})
        self.take_tools(json.dumps({"stamp": time.time(), "size": [1280, 720], "tools": tools}))
        if self.viewers:
            self.paint(shapes)
        if self.webcam.viewers:
            self.paint_webcam()

    def paint(self, shapes):
        import cv2
        import numpy as np
        image = np.full((540, WIDTH, 3), (150, 165, 160), np.uint8)
        for shape in shapes:
            cv2.fillPoly(image, [np.int32(np.array(shape) * WIDTH / 1280)], (70, 80, 75))
        self.jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()
        self.count, self.seen = self.count + 1, time.monotonic()

    def paint_webcam(self):
        """작업대를 위에서 비스듬히 본 그림"""
        import cv2
        import numpy as np
        image = np.full((540, WIDTH, 3), (96, 104, 100), np.uint8)
        cv2.fillPoly(image, [np.int32([[260, 150], [700, 150], [880, 500], [80, 500]])], (205, 212, 210))
        x = int(480 + 120 * math.sin(time.monotonic() / 4))
        cv2.line(image, (480, 60), (x, 300), (235, 235, 235), 34)
        cv2.circle(image, (x, 300), 24, (70, 80, 75), -1)
        self.webcam.take(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes())

    def play(self, turn):
        for step in self.STEPS:
            if turn != self.turn:
                return
            self.task = step
            time.sleep(1.2)

    def listeners(self):
        return 1

    def health(self):
        return []

    def topics(self):
        return []


class RosLink(Link):
    """lan이면 로봇 노트북의 lan_bridge, camera_share가 옮겨 주는 토픽을 쓴다(docs/network.md)."""

    def __init__(self, node, lan=False):
        super().__init__()
        from gt_interfaces.msg import VoiceCommand
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        self.node, self.kind, self.sub, self.next, self.lan = node, VoiceCommand, None, 0.0, lan
        self.program_sub, self.program_until = None, 0.0
        self.tasks, self.step, self.lost = {}, None, False      # step: 공구 작업의 (상태, 글, 시작한 시각)
        self.news = lambda kind, words, before, seconds: None   # 공구 작업의 단계가 바뀌었을 때
        self.pending, self.reply = deque(), object()       # 발행 전과 같은 표시면 아직 답이 없다
        self.offset, self.first_stamp = None, 0
        self.mine, self.scan_subs, self.push_sub = deque(maxlen=10), [], None
        self.scan_since = 0.0
        self.pub = node.create_publisher(VoiceCommand, "voice_command", 10)
        node.create_subscription(VoiceCommand, "voice_command", self.hear, 10)
        node.create_subscription(String, "task_state", self.state, 10)
        self.newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)      # 보내는 쪽 설정이 무엇이든 받는다
        node.create_subscription(String, "tools_seen", lambda m: self.take_tools(m.data), self.newest)
        node.create_timer(0.5, self.camera)
        node.create_timer(0.5, self.space)
        self.webcam_sub, self.webcam_open = None, None
        node.create_timer(0.5, self.watch_webcam)
        if lan:                                              # real은 로봇에서 직접 읽는다
            node.create_timer(0.5, self.watch_force)

    def hear(self, message):
        """내가 보낸 명령도 되돌아온다. 그것을 뺀 나머지만 알린다."""
        command = (message.action, message.tool)
        try:
            self.mine.remove(command)
        except ValueError:
            if message.action in ("stop", "cancel"):
                self.reply = object()
            self.other(*command)

    def state(self, message):
        text = message.data.strip()
        match = re.fullmatch(r"\[(\w+)\]\s+(.+)", text, re.S)
        name, body = match.groups() if match else ("", text)
        kind = ""
        if name == "tool_task":
            kind, _, words = body.partition(" · ")
            if kind not in KINDS or not words.strip():
                return
            # 초마다 되풀이하는 이전 결과와 대기는 새 명령의 답이 아니다.
            previous = self.tasks.get(name, (0, "", ""))[2]
            if kind != "대기" and (body != previous or kind == "잠김" or "새 요청을 받지 않았어요" in words):
                self.reply = object()
            self.follow(kind, words.strip())
        self.tasks[name] = (time.monotonic(), kind, body if name == "tool_task" else text)

    def follow(self, kind, words):
        """1초마다 같은 글이 온다. 바뀔 때만 앞 단계에 걸린 시간과 함께 알린다."""
        words = words.removesuffix(BUSY).strip()
        now, old, self.lost = time.monotonic(), None if self.lost else self.step, False      # 끊겼다 오면 걸린 시간을 알 수 없다
        if old and old[:2] == (kind, words):
            return
        self.step = kind, words, now
        self.news(kind, words, old and old[0], old and now - old[2])

    def step_age(self):
        when = self.tasks.get("tool_task", (-9.0,))[0]
        return round(time.monotonic() - self.step[2], 1) if self.step and time.monotonic() - when < 3 else None

    def dropped(self):
        """공구 작업의 글이 끊긴 순간에 한 번만 마지막 단계를 돌려준다."""
        if not self.step or self.lost or time.monotonic() - self.tasks["tool_task"][0] < 3:
            return None
        self.lost = True
        return self.step

    def sent(self, action, tool, before):
        if action in ("stop", "cancel"):
            self.reply = object()
        elif action in WORKS or action in RULER and self.working():
            self.pending.append((time.monotonic(), before, action, tool))

    def task_state(self):
        """공구 작업을 먼저 보인다. 다른 글이 와도 공구 작업의 수신 시각은 그대로 둔다."""
        tasks = self.tasks.copy()
        when, kind, text = tasks.pop("tool_task", (0, "", ""))
        if kind and time.monotonic() - when >= 3:
            kind = "잠김" if kind == "잠김" else ""
            text = ("마지막 상태는 잠김이에요. " if kind else "") + "공구 작업 상태를 받을 수 없어요"
        return kind, "\n".join(filter(None, [text, *(line if time.monotonic() - at < 60 else f"{line} ({int((time.monotonic() - at) // 60)}분 전)" for at, _, line in tasks.values())]))

    def caution(self, tool):
        """표시가 만료돼도 다음 작업 상태를 받을 때까지 마지막 주의를 지킨다."""
        _, kind, text = self.tasks.get("tool_task", (0, "", ""))
        if kind not in ("확인 중", "확인 대기", "이동 중", "잠김"):
            return ""
        tools = [key for key, name in TOOLS.items() if name in text]
        if tool and len(tools) == 1 and tool not in tools:
            return ""
        why = "기록을 확인해야 해서" if kind == "잠김" else "공구를 옮기는 중이라"
        return why + " 지금 위치를 확신할 수 없어요."

    def send(self, action, tool, hooks=()):
        """명령을 보내고, 받을 노드가 몇 개인지 돌려준다."""
        count = self.listeners()
        command = (action, tool)
        self.mine.append(command)
        before = self.reply
        try:
            self.pub.publish(self.kind(action=action, tool=tool, **({'hooks': list(hooks)} if hooks else {})))
        except Exception:
            # 보내지 못한 명령 때문에 다른 화면의 멈춤을 메아리로 보지 않는다.
            try:
                self.mine.remove(command)
            except ValueError:
                pass
            raise
        self.sent(action, tool, before)
        return count

    def listeners(self):
        return max(0, self.node.count_subscribers("voice_command") - 1)      # 하나는 이 화면이다

    def ready(self, action):
        """랜에서는 lan_bridge도 명령을 받는 노드로 세어진다. 그래서 작업 노드가 보낸 상태로 본다."""
        if not self.lan:
            return True
        if not self.bridge():
            return False
        if action in WORKS:
            return self.working()
        return True if action in ("stop", "cancel") or self.working() else None      # ruler_task는 상태를 보내지 않는다

    def working(self):
        """작업 노드가 상태를 보내고 있는지"""
        return time.monotonic() - self.tasks.get("tool_task", (-9.0,))[0] < 3

    def bridge(self):
        """로봇 노트북과 이어졌는지. lan_bridge만 task_state를 랜으로 보낸다."""
        return any(info.node_name == "lan_bridge" for info in self.node.get_publishers_info_by_topic("task_state"))

    def health(self):
        """꺼지면 화면이 비는 것들과 켜는 법(docs/network.md). 켜졌는지는 온 자료로 본다."""
        run, now = "로봇 PC에서: ros2 run gt_bringup ", time.monotonic()
        scan = self.node.count_publishers("scan/robot") > 0
        silent = scan and self.scan_since and now - self.scan_since > 6 and not any(self.scan(name) for name in ("robot", "live", "map"))
        rows = [("로봇 PC와 명령 주고받기", "말한 명령을 보내고 작업 상태를 받아요", self.bridge(), run + "lan_bridge")] if self.lan else []
        rows += [
            ("카메라", "로봇 손목 카메라 화면", self.camera_ok(), run + "camera_share" if self.lan else "로봇 PC에서 카메라를 켜세요"),
            ("로봇 자세와 실시간 3D", "3D에 로봇을 그려요", bool(scan and not silent),
             run + "cloud_share" if self.lan else "로봇 PC에서: GT_CLOUD_LOCAL=1 ros2 run gt_bringup cloud_share"),
            ("공구 작업", "켜져 있으면 명령을 받아 로봇이 움직여요", now - self.tasks.get("tool_task", (-9.0,))[0] < 3,
             "로봇 PC에서: python3 -m gt_task.give_task --record")]
        if self.seen_tools() is not None:                    # gt-all은 켜지 않으므로 없다고 꺼짐으로 세지 않는다
            rows.append(("공구 인식", "카메라에 보이는 공구 이름과 윤곽", True, ""))
        out = [{"name": name, "why": why, "ok": ok, "fix": fix} for name, why, ok, fix in rows]
        if silent:
            next(r for r in out if r["name"].startswith("로봇 자세"))["note"] = "보내는 프로그램은 켜져 있지만 자료가 안 와요. 로봇 드라이버와 카메라를 확인하세요"
        return out

    def topics(self):
        return [{"name": "음성 노드", "ok": self.node.count_publishers("voice_command") > 1},
                {"name": "작업 노드", "ok": self.listeners() > 0},
                {"name": "공구 위치 노드", "ok": self.has("get_tool_position")},
                {"name": "카메라", "ok": self.node.count_publishers(CAMERA) > 0}]

    def has(self, service):
        return any(name.endswith("/" + service) for name, _ in self.node.get_service_names_and_types())

    def camera(self):
        """프로그램은 구독자가 있으면 사람이 보고 있다고 판단한다."""
        if self.viewers and self.sub is None:
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CompressedImage, Image
            kind, name, work = (CompressedImage, LAN_CAMERA, self.small) if self.lan else (Image, CAMERA, self.image)
            self.sub = self.node.create_subscription(kind, name, work, self.newest if self.lan else qos_profile_sensor_data)
            if not self.lan:
                self.program_sub = self.node.create_subscription(CompressedImage, "program_view/compressed", self.program, self.newest)
        elif not self.viewers and self.sub is not None:
            if self.program_sub is not None:
                self.node.destroy_subscription(self.program_sub)
                self.program_sub, self.program_until = None, 0.0
            self.node.destroy_subscription(self.sub)
            self.sub, self.count = None, 0                   # 다시 열 때 지난 화면을 먼저 보내지 않는다

    def watch_webcam(self):
        """볼 때만 받는다. 로봇 PC에서 켰으면 웹캠을 직접 연다."""
        feed = self.webcam
        if not self.lan:
            if feed.viewers and self.webcam_open is None:
                from gt_control.measure.webcam_stream import WebcamStream
                self.webcam_open = WebcamStream(lambda: feed.viewers > 0, feed.take).start()
            feed.note = self.webcam_open.note if self.webcam_open else ""
        elif feed.viewers and self.webcam_sub is None:
            from sensor_msgs.msg import CompressedImage
            self.webcam_sub = self.node.create_subscription(CompressedImage, LAN_WEBCAM, lambda m: feed.take(bytes(m.data)), self.newest)
        elif not feed.viewers and self.webcam_sub is not None:
            self.node.destroy_subscription(self.webcam_sub)
            self.webcam_sub = None
        if self.lan:
            feed.note = "로봇 PC의 웹캠 USB와, 웹캠을 쓰는 다른 프로그램이 있는지 보세요" if self.node.count_publishers(LAN_WEBCAM) \
                else "로봇 PC에서 새 camera_share를 켜세요"

    def close(self):
        if self.webcam_open:
            self.webcam_open.close()

    def watch_force(self):
        """화면을 볼 때만 받는다. lan_bridge는 받는 쪽이 없으면 로봇에 묻지 않는다."""
        if self.watchers and self.push_sub is None:
            from geometry_msgs.msg import Vector3Stamped
            self.push_sub = self.node.create_subscription(Vector3Stamped, "tool_force", self.take_force, self.newest)
        elif not self.watchers and self.push_sub is not None:
            self.node.destroy_subscription(self.push_sub)
            self.push_sub = None

    def take_force(self, message):
        values = [message.vector.x, message.vector.y, message.vector.z]
        if all(map(math.isfinite, values)):
            self.push = (self.push[0] + 1, time.monotonic(), [round(v, 2) for v in values])

    def space(self):
        """3D 화면을 볼 때만 받는다. cloud_share는 받는 쪽이 없으면 계산도 하지 않는다."""
        if self.lookers and not self.scan_subs:
            self.scan_since = time.monotonic()
            from sensor_msgs.msg import PointCloud2
            self.scan_subs = [self.node.create_subscription(PointCloud2, "scan/map", lambda m: self.points("map", m), 1),
                              self.node.create_subscription(PointCloud2, "scan/live", lambda m: self.points("live", m), self.newest)]
            if self.lan:                                     # real은 직접 읽은 관절각을 쓴다
                from visualization_msgs.msg import MarkerArray
                self.scan_subs.append(self.node.create_subscription(MarkerArray, "scan/robot", self.robot, self.newest))
        elif not self.lookers and self.scan_subs:
            for sub in self.scan_subs:
                self.node.destroy_subscription(sub)
            self.scan_subs, self.scan_since = [], 0.0
            self.scans.clear()

    def captured(self, at, limit):
        """촬영 시각을 이 기기의 monotonic으로 바꾼다. 랜에서는 가장 짧았던 지연을 시계 차이로 본다."""
        now = time.monotonic()
        at = seen.maybe(seen.number, at)
        if not at or at < 0:
            return now
        age = time.time() - at
        if self.lan:
            if self.offset is None:
                if age >= limit and (not self.first_stamp or at <= self.first_stamp):
                    self.first_stamp = at         # 묵은 첫 장은 촬영 시각이 앞으로 갈 때까지 보류한다
                    return None
                self.offset = age
            self.offset = min(self.offset, age)
            age -= self.offset
        return now - max(0, age) if age < limit else None

    def points(self, name, message):
        if message.point_step == 16:                         # space3d.ROW와 같은 모양
            when = self.captured(stamp(message), 4.0)
            if when is None:
                return
            data = bytes(message.data)
            old = self.scans.get(name, (0.0, b""))[1]
            self.scans[name] = (when, old if old == data else data)

    def robot(self, message):
        import numpy as np
        rows = [(p.x, p.y, p.z, m.scale.x / 2, float(m.ns != "robot0")) for m in message.markers for p in m.points]
        self.scans["robot"] = (time.monotonic(), np.array(rows, "<f4").tobytes())
        try:                                                 # 옛 cloud_share는 관절각을 보내지 않는다
            q = [float(v) for v in message.markers[0].text.split()]
        except (IndexError, ValueError):
            q = []
        if len(q) == 6 and np.isfinite(q).all():
            self.scans["joints"] = (time.monotonic(), q)

    def program(self, message):
        now = time.monotonic()
        self.program_until = now + 1.0
        self.jpeg = bytes(message.data)
        self.count, self.seen = self.count + 1, now

    def small(self, message):
        when = self.captured(stamp(message), 2.0)
        if when is None:
            return
        self.jpeg = bytes(message.data)                      # 이미 줄여서 압축한 화면이다
        self.count, self.seen = self.count + 1, when

    def image(self, message):
        import cv2
        import numpy as np
        now = time.monotonic()
        if now < self.program_until or now < self.next or message.encoding not in ("rgb8", "bgr8"):
            return
        when = self.captured(stamp(message), 2.0)
        if when is None:
            return
        self.next = now + 1 / FPS
        image = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
        image = image[:, :message.width * 3].reshape(message.height, message.width, 3)
        if message.encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if message.width > WIDTH:
            image = cv2.resize(image, (WIDTH, message.height * WIDTH // message.width), interpolation=cv2.INTER_AREA)
        self.jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()
        self.count, self.seen = self.count + 1, when
