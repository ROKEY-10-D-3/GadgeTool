"""컨테이너에서 공구 윤곽 찾기(gt_vision.tool_pub)를 켜고 결과를 받는다. 방식은 ruler_hover의 Eyes와 같다."""
import json
import os
import subprocess
import time

import numpy as np

from gt_control.common import settings
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import CONTAINER, INSIDE

LOG = os.path.join(settings.DATA_DIR, "tool_pub.log")
FIRST, NEXT = 40.0, 5.0       # 처음 켤 때 모델을 읽는 시간과, 그 뒤 새 결과를 기다리는 시간(초)


class ToolEyes:
    def __init__(self, node):
        from std_msgs.msg import Empty, String
        self.last, self.ready = None, False
        me = f"{os.getpid()}_{int(time.time())}"       # 앞에 켰던 프로그램과 섞이지 않게
        self.pub = node.create_publisher(Empty, f"/tool/alive_{me}", 5)
        node.create_subscription(String, f"/tool/result_{me}", self.put, 5)
        node.create_timer(0.5, lambda: self.pub.publish(Empty()))
        self.log = open(LOG, "w")
        import gt_vision
        code = os.path.dirname(os.path.realpath(gt_vision.__file__))
        copied = subprocess.run(["docker", "cp", code + "/.", f"{CONTAINER}:{INSIDE}"], stdout=self.log, stderr=subprocess.STDOUT)
        self.proc = None if copied.returncode else subprocess.Popen(
            ["docker", "exec", CONTAINER, "bash", "-c",
             f"source /opt/ros/jazzy/setup.bash && PYTHONPATH={os.path.dirname(INSIDE)}:$PYTHONPATH "
             f"exec python3 -B -m gt_vision.tool_pub {me}"],
            stdout=self.log, stderr=subprocess.STDOUT)

    def put(self, m):
        self.last = json.loads(m.data)

    def outlines(self, after, show):
        """after(time.time()) 뒤에 찍힌 화면에서 찾은 윤곽들(픽셀). 기다리는 동안 show를 부른다."""
        end = time.monotonic() + (NEXT if self.ready else FIRST)
        while self.last is None or self.last["shot"] <= after:
            if self.proc is None or self.proc.poll() is not None or time.monotonic() > end:
                raise Stop(f"공구 윤곽 찾기(YOLO)가 답하지 않습니다. docker start {CONTAINER}를 했는지 보고, {LOG}를 확인하세요. "
                           "깊이만으로 하려면 --no-yolo를 붙이세요.")
            show("공구 윤곽 찾는 중")
            time.sleep(0.02)
        self.ready = True
        return [np.array(t["outline"], np.int32) for t in self.last["tools"]]

    def named(self):
        """outlines가 마지막으로 받은 공구마다 (윤곽, 가장 확신한 이름, {이름: 확신도}). 순서는 outlines와 같다.
        이름은 자주 틀리니 참고로만 쓴다. 이름을 보내지 않던 예전 컨테이너 코드면 None과 빈 사전이다."""
        tools = self.last["tools"] if self.last else []
        return [(np.array(t["outline"], np.int32), t.get("name"), t.get("names", {})) for t in tools]

    def close(self):
        if self.proc is not None:
            self.proc.terminate()                      # 컨테이너 안쪽은 신호가 끊기면 스스로 꺼진다
        self.log.close()
