"""버튼(Enter)이나 시동어로 듣기를 시작하고, 이어지는 한 문장을 명령으로 바꾼다. 말 대신 글로 쳐도 된다."""

import io
import os
import re
import select
import sys
import threading
import time
import wave
from collections import deque
from concurrent.futures import Future, wait

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

from gt_interfaces.msg import VoiceCommand
from gt_voice.advice import Advisor
from gt_voice.agent import Agent, LIMIT, NETWORK, RETRY, STOP
from gt_voice.camera import Camera
from gt_voice.command import WAKE, Result, parse, stop_action
from gt_voice.ruler_voice import ANSWER, EARS_ENV, beep, mend
from gt_voice.tool_db import ToolDB, ToolDBError
from gt_voice.utterance import DONE, FRAME, NO_SPEECH, SAMPLE_RATE, NoiseFloor, Utterance, rms
from gt_voice.wake import LocalEar, ModelWake, SpeechWake

# 화면의 취소와 poll이 대화를 동시에 바꾸지 않게 한다. 조회 중에는 잡지 않는다.
_DIALOG = threading.RLock()

# 수업에서 받은 "헬로 로키" 모델. "하이 가제툴"을 듣는 인식기(GT_EARS_ENV)가 없을 때 쓴다.
DEFAULT_WAKE_MODEL = '~/corecode/VoiceProcessing/hello_rokey_8332_32.tflite'


def to_wav(audio):
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(audio.tobytes())
    return buffer.getvalue()


def generation(node):
    return getattr(getattr(node, '_button', node), 'generation', None)


class Button:
    """터미널의 Enter를 버튼으로 쓴다. 글을 치고 Enter를 누르면 말 대신 그 글을 명령으로 쓴다."""

    muted = False  # True면 마이크를 듣지 않고 글만 받는다

    def __init__(self):
        self._open = True

    def read(self):
        """입력이 없으면 None, Enter만 누르면 '', 글을 쳤으면 그 글."""
        if not self._open or not select.select([sys.stdin], [], [], 0)[0]:
            return None
        line = sys.stdin.readline()
        if line == '':  # 입력이 닫힘
            self._open = False
            return None
        return line.strip()


class ListenNode(Node):
    def __init__(self, button=None, on_event=None):
        """화면을 붙일 때 button(시작 버튼)과 on_event(종류, 값)를 넘긴다.
        on_event('text', 글)이 True를 돌려주면 화면이 이미 처리한 말이라, 여기서 다시 해석하거나 발행하지 않는다."""
        super().__init__('listen')
        self._notify = on_event or (lambda kind, value=None: None)
        # auto: "하이 가제툴" 인식기가 있으면 쓰고, 없으면 model. speech, model, button으로 고정할 수 있다
        engine = self.declare_parameter('wake_engine', 'auto').value
        paths = self.declare_parameter('wake_models', [DEFAULT_WAKE_MODEL]).value
        threshold = self.declare_parameter('wake_threshold', 0.3).value
        self._device = self.declare_parameter('mic_device', '').value
        self._stt_model = self.declare_parameter('stt_model', 'whisper-1').value
        # 정해 둔 말이 아닐 때 공구와 동작을 판단하는 모델. 비어 있으면 묻지 않는다
        self._judge_model = self.declare_parameter('judge_model', 'gpt-4o').value
        self._wake = self.make_wake(engine, paths, threshold)
        self._publisher = self.create_publisher(VoiceCommand, 'voice_command', 10)
        self._button = button or Button()
        self._db = ToolDB()  # NEO4J_PASSWORD 환경 변수를 쓴다
        self._work = self._dialog = None
        if button is None:  # gt_ui에서는 RosLink가 받는다
            self._mine = deque(maxlen=10)
            self.create_subscription(VoiceCommand, 'voice_command', self.hear, 10)
        self._camera = Camera()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, '/camera/color/image_raw', lambda msg: self.save(msg, False), qos)
        self.create_subscription(CompressedImage, '/camera_view/compressed', lambda msg: self.save(msg, True), qos)
        # gt_ui의 executor와 섞이지 않게 마이크를 읽을 때 이 노드만 처리한다.
        self._executor_voice = SingleThreadedExecutor()
        self._executor_voice.add_node(self)

        from openai import OpenAI
        self._client = OpenAI(timeout=8.0, max_retries=0)  # OPENAI_API_KEY 환경 변수를 쓴다

    def hear(self, message, info):
        if message.action not in ('stop', 'cancel'):
            return
        # 같은 말이라도 내가 발행한 시간 밖에서 온 것은 다른 화면의 명령이다.
        stamp = info.get('source_timestamp', 0)
        for sent in self._mine:
            action, start, end = sent
            if action == message.action and start <= stamp <= end:
                self._mine.remove(sent)
                return
        self.forget()

    def make_wake(self, engine, paths, threshold):
        if engine not in ('auto', 'speech', 'model', 'button'):
            raise ValueError(f'wake_engine 값이 잘못됨: {engine}')
        if engine == 'button':
            return None
        if engine == 'speech' or engine == 'auto' and os.path.exists(os.path.join(EARS_ENV, 'bin/python')):
            try:
                ear = LocalEar()
                self.get_logger().info(f'시동어: "하이 가제툴" ({ear.device})')
                return SpeechWake(ear)
            except (OSError, RuntimeError) as error:
                if engine == 'speech':
                    raise
                self.get_logger().warning(f'"하이 가제툴" 인식기를 켜지 못함: {error}')

        paths = [os.path.expanduser(path) for path in paths if path]
        for path in [path for path in paths if not os.path.exists(path)]:
            self.get_logger().warning(f'시동어 모델이 없어 제외함: {path}')
            paths.remove(path)
        if not paths:
            return None
        known = paths == [os.path.expanduser(DEFAULT_WAKE_MODEL)]
        phrase = '헬로 로키' if known else os.path.splitext(os.path.basename(paths[0]))[0]
        self.get_logger().info(f'시동어: "{phrase}"')
        return ModelWake(paths, threshold, phrase)

    def save(self, msg, compressed):
        self._camera.save(msg, compressed, self.get_clock().now().nanoseconds / 1e9)

    def destroy_node(self):
        self._executor_voice.shutdown()
        if self._wake:
            self._wake.close()
        super().destroy_node()

    def open_mic(self):
        import sounddevice as sd
        device = int(self._device) if self._device.isdigit() else self._device or None
        return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                              blocksize=FRAME, device=device)

    def run(self):
        try:
            mic = self.open_mic()
        except Exception as error:  # 마이크가 없어도 글로는 쓸 수 있어야 한다
            self.get_logger().error(f'마이크를 열지 못해 글만 받음: {error}')
            self._notify('no_mic')
            self.run_typed()
            return

        def read():
            self.poll()
            return mic.read(FRAME)[0].flatten()

        with mic:
            called = False
            while rclpy.ok():
                audio = self.listen_once(read, called)
                if not rclpy.ok():
                    break
                mic.stop()  # 변환하는 동안 쌓인 소리는 버린다
                if isinstance(audio, str):  # 글로 친 명령
                    called = False
                    self.take_typed(audio)
                    mic.start()
                    continue
                text = self.transcribe(audio) if audio is not None else None
                # 반응이 늦어 시동어만 또 말했으면, 다시 부르지 않아도 이어서 듣는다
                called = bool(text) and not called and not WAKE.sub('', text).strip(' ,.!?')
                if text and not called and not self._taken:
                    self.interpret(WAKE.sub('', text).strip())
                mic.start()

    def run_typed(self):
        while rclpy.ok():
            self._notify('waiting')
            text = None
            while not text and rclpy.ok():
                self.poll()
                time.sleep(0.05)
                text = self._button.read()
            if text:
                self.take_typed(text)

    def take_typed(self, text):
        button = getattr(self, '_button', None)
        self._request = getattr(button, 'typed_request', generation(self))
        self.get_logger().info(f'글로 입력: "{text}"')
        if self._notify('text', text):
            ListenNode.forget(self)
        else:
            self.interpret(WAKE.sub('', text).strip())

    def listen_once(self, read, called=False):
        """시동을 기다렸다가 한 문장을 녹음한다. 말이 없거나 종료하면 None. called면 시동은 건너뛴다.
        글을 치면 녹음하지 않고 그 글을 돌려준다."""
        noise = NoiseFloor()
        ignore_sec = 0.0
        if self._wake:
            self._wake.reset()
        self.get_logger().info('대기 중: ' + ('Enter 또는 시동어' if self._wake else 'Enter') + ' (글로 쳐도 됩니다)')
        self._notify('waiting', self._wake.phrase if self._wake else None)
        self._recording = generation(self)
        while not called:
            if not rclpy.ok():
                return None
            if self._recording is not generation(self):
                self._recording = generation(self)
                if self._wake:
                    self._wake.reset()
            frame = read()
            typed = self._button.read()
            if typed:
                return typed
            if self._button.muted:
                if self._wake:
                    self._wake.reset()  # 끄기 전의 소리가 다시 켠 뒤에 이어지지 않게 한다
                self._notify('level', (0.0, noise.threshold))
                continue
            noise.add(frame)
            self._notify('level', (rms(frame), noise.threshold))
            if typed == '':
                self.get_logger().info('버튼으로 시동')
                break
            if not self._wake:
                continue
            heard = self._wake.feed(frame, noise.threshold)
            if self._wake.score is not None:
                self._notify('score', (self._wake.score, self._wake.threshold))
            if heard:
                self.get_logger().info(f'시동어로 시동: {heard.name}')
                beep(880)
                if heard.audio is not None:  # "하이 가제툴, 망치 줘"처럼 이어서 말했다
                    return heard.audio
                ignore_sec = 0.3  # 시동어 끝소리와 삐 소리를 명령의 시작으로 보지 않는다
                break

        self.get_logger().info('말씀하세요')
        threshold = noise.threshold
        self._notify('listening')
        utterance = Utterance(threshold, ignore_sec=ignore_sec)
        while rclpy.ok():
            frame = read()
            typed = self._button.read()
            if typed:
                return typed
            if self._button.muted:
                return None
            self._notify('level', (rms(frame), threshold))
            state = utterance.feed(frame)
            if state == DONE:
                return utterance.audio
            if state == NO_SPEECH:
                self.get_logger().info('말이 없어 대기로 돌아감')
                self._notify('no_speech')
                return None
        return None

    def transcribe(self, audio):
        from openai import OpenAIError
        request = vars(self).pop('_recording', generation(self))
        self._notify('transcribing')
        button = getattr(self, '_button', None)
        future = Future()

        def recognize():
            try:
                result = self._client.audio.transcriptions.create(
                    model=self._stt_model, language='ko', file=('speech.wav', to_wav(audio)))
                text = result.text.strip()
                command = WAKE.sub('', text).strip()
                # 글로 시킨 일의 조회가 오래 걸려도 음성 멈춤은 바로 전한다.
                if stop_action(command) and hasattr(button, 'stop'):
                    button.stop(command)
                    text = None
                future.set_result(text)
            except Exception as error:
                future.set_exception(error)

        threading.Thread(target=recognize, daemon=True).start()
        typed = False
        while not wait([future], timeout=0.03).done:
            if button and (line := button.read()):
                self.take_typed(line)
                typed = True
            if typed:
                self.poll()
        try:
            text = future.result()
        except OpenAIError as error:
            self.get_logger().error(f'텍스트 변환 실패: {error}')
            if not typed and request is generation(self):
                self._notify('error', '말을 글로 바꾸지 못했습니다. 인터넷과 API 키를 확인하세요.')
            return None
        if text is None:
            return None
        self.get_logger().info(f'인식 결과: "{text}"')
        command = WAKE.sub('', text).strip()
        if stop_action(command):
            text, request = command, generation(self)
        elif typed or request is not generation(self):
            return None
        self._request = request
        self._taken = self._notify('text', text) is True  # "멈춰"를 화면이 처리했는데 다시 해석하면 놓기로 잘못 나갈 수 있다
        if self._taken:
            ListenNode.forget(self)
        return text

    def forget(self):
        getattr(self, '_button', self).generation = object()
        with _DIALOG:
            self._work = self._dialog = None

    def interpret(self, text):
        # 느린 조회와 모델 호출 중에도 다음 말을 듣는다. 새 말이 오면 이전 결과는 버린다.
        with _DIALOG:
            request = vars(self).pop('_request', generation(self))
            if request is not generation(self):
                return
            dialog = self._dialog
            self._work = self._dialog = None
            action = stop_action(text)
            if action:
                if hasattr(self, '_publisher'):
                    ListenNode.reply(self, Result(action=action), request)
                return
            if STOP.search(re.sub(r'[\W_]', '', text)):
                return
            deadline = time.monotonic() + LIMIT
            future = Future()
            self._work_request = request
            self._work = future, deadline

        def decide():
            try:
                future.set_result(self.decide(text, dialog, deadline))
            except Exception as error:
                future.set_exception(error)

        threading.Thread(target=decide, daemon=True).start()

    def decide(self, text, dialog, deadline):
        result = parse(text, {})
        if result.action:
            return result, None
        try:
            result = parse(text, self._db.tool_aliases())
        except ToolDBError:
            return Result(ask='공구 DB에 연결하지 못했습니다. 다시 말해 주세요.'), None
        if result.action:
            return result, None
        if re.search('지마|지말|지않', re.sub(r'\s', '', text)):
            return Result(ask='필요한 작업을 다시 말해 주세요.'), None
        if re.search('칼.*자[를르].*(잡|고정|눌)', text):
            return Result(ask=ANSWER['cut']), None

        def see(names):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            client = self._client.with_options(max_retries=0, timeout=left)
            return self._camera.see(client, names, self._judge_model)

        advisor = Advisor(self._db, see, check_front=getattr(self, 'check_front', False))
        advisor.wait, advisor.until, pending = dialog or (None, 0, None)
        advice = advisor.hear(text)
        if advice:
            return advice, (advisor.wait, advisor.until, None)
        if not self._judge_model or not text.strip() or '중 어느 것' in result.ask:
            return result, None
        agent = Agent(self._db, self._client.with_options(max_retries=0), see, self._judge_model)
        agent.pending = pending
        result = agent.hear(mend(text, None), deadline)
        return result, (None, 0, agent.pending)

    def poll(self):
        for _ in range(3 if hasattr(self, '_mine') else 2):  # 카메라 두 개와 단독 듣기의 명령
            self._executor_voice.spin_once(timeout_sec=0)
        request = getattr(self, '_work_request', None)
        work = self._work
        if not work:
            return
        future, deadline = work
        dialog = None
        if time.monotonic() >= deadline:
            result = Result(ask=NETWORK, say='판단 시간 초과')
        elif not future.done():
            return
        elif future.exception():
            result = Result(ask=RETRY, say='판단 실패')
        else:
            result, dialog = future.result()
        if work is not self._work or request is not generation(self):
            return
        # 화면이 가림을 조회하는 사이에도 취소할 수 있다.
        taken = result.action == 'deliver' and dialog and self._notify('deliver', result.tool) is True
        with _DIALOG:
            if work is not self._work or request is not generation(self):
                return
            self._work, self._dialog = None, dialog
            if taken:
                return
            ListenNode.reply(self, result, request)

    def reply(self, result, request):
        if result.say:
            self.get_logger().info(result.say)
        if result.ask or not result.action:
            ask = result.ask or RETRY
            self.get_logger().info(f'되묻기: {ask}')
            self._notify('ask', ask)
            return
        mine = getattr(self, '_mine', None)
        if self._publisher.get_subscription_count() == int(mine is not None):
            self.get_logger().warning('명령을 받는 노드가 없음')
        message = VoiceCommand(action=result.action, tool=result.tool)
        button = getattr(self, '_button', None)
        receipts = getattr(button, 'receipts', None)
        with getattr(button, 'publishing', _DIALOG):
            before = receipts.reply if receipts else None
            if request is not generation(self):
                return
            start = time.time_ns()
            self._publisher.publish(message)
            if mine is not None and result.action in ('stop', 'cancel'):
                mine.append((result.action, start, time.time_ns()))
        if receipts:
            receipts.sent(result.action, result.tool, before)
        self.get_logger().info(f'명령 발행: action={result.action}, tool={result.tool}')
        self._notify('command', (result.action, result.tool))


def main():
    rclpy.init()
    node = None
    try:
        node = ListenNode()
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
