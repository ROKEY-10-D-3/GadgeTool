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
from rclpy.logging import get_logger
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from gt_interfaces.msg import VoiceCommand
from gt_voice import talk, tools
from gt_voice.advice import WAIT, YES, Advisor
from gt_voice.agent import Agent, LIMIT, NETWORK, RETRY, STOP
from gt_voice.camera import Camera
from gt_voice.command import SIDES, SURE, SURE_WAIT, WAKE, Result, by_color, guide, halts, halts_mixed, parse, stop_action
from gt_voice.command import answer as sure_answer
from gt_voice.ruler_voice import ANSWER, EARS_ENV, chime, mend
from gt_voice.tool_db import ToolDB, ToolDBError
from gt_voice.utterance import DONE, FRAME, NO_SPEECH, SAMPLE_RATE, NoiseFloor, StopEar, Utterance, rms
from gt_voice.wake import BothWake, LocalEar, ModelWake, SpeechWake

RENEW = 5.0  # 새로 등록한 공구가 있는지 다시 읽는 간격(초)
# 화면의 취소와 poll이 대화를 동시에 바꾸지 않게 한다. 조회 중에는 잡지 않는다.
_DIALOG = threading.RLock()

# 수업에서 받은 "헬로 로키" 모델. "가제툴"을 듣는 인식기(GT_EARS_ENV)가 있으면 함께 쓴다.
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


def remember(node, text='', tool=''):
    """"그거 다시 줘"에 쓸 최근 말과 공구를 남긴다."""
    if not hasattr(node, '_heard'):
        node._heard = deque(maxlen=8)
    node._heard.append((text, tool))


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
        whole = line.encode('utf-8', 'ignore').decode().strip()
        if whole != line.strip() and not stop_action(whole):  # 한글을 지우다 깨진 글. 지운 말이 섞여 있어 명령으로 쓰지 않는다
            get_logger('listen').warning('글자가 깨졌습니다. 다시 쳐 주세요.')
            return None
        return whole


class ListenNode(Node):
    speaker = None  # 대답을 소리로 내는 say.Speaker. 쓰는 쪽이 넣는다

    def __init__(self, button=None, on_event=None):
        """화면을 붙일 때 button(시작 버튼)과 on_event(종류, 값)를 넘긴다.
        on_event('text', 글)이 True를 돌려주면 화면이 이미 처리한 말이라, 여기서 다시 해석하거나 발행하지 않는다."""
        super().__init__('listen')
        self._notify = on_event or (lambda kind, value=None: None)
        # auto: "가제툴" 인식기와 "헬로 로키" 모델 가운데 있는 것을 모두 쓴다. speech, model, button으로 고정할 수 있다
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
        self._doing = ('', '', 0.0)  # 공구 작업의 (단계, 안내, 받은 시각)
        self.create_subscription(String, 'task_state', self.watch, 10)
        self._halted = None
        self._closed = threading.Event()
        self._stop_ear = StopEar(self.overhear, busy=4)  # 내 대답이 두 자리를 차지해도 사람의 "멈춰"가 들어갈 자리를 남긴다
        self._camera = Camera()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, '/camera/color/image_raw', lambda msg: self.save(msg, False), qos)
        self.create_subscription(CompressedImage, '/camera_view/compressed', lambda msg: self.save(msg, True), qos)
        # gt_ui의 executor와 섞이지 않게 마이크를 읽을 때 이 노드만 처리한다.
        self._executor_voice = SingleThreadedExecutor()
        self._executor_voice.add_node(self)

        from openai import OpenAI
        self._client = OpenAI(timeout=8.0, max_retries=0)  # OPENAI_API_KEY 환경 변수를 쓴다
        threading.Thread(target=self.keep_names, daemon=True).start()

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

    def watch(self, message):
        state = re.match(r'\[tool_task\] (.+?) · (.*)', message.data, re.S)
        if state:
            if getattr(self, '_doing', ('', ''))[:2] != state.groups() and state[1] != '대기':      # 새 공구를 재고 물었으면 바로 다음 대답을 듣는다
                self._enroll = time.monotonic() + SURE_WAIT if state[2].endswith(SURE) else 0.0
            self._doing = (state[1], state[2], time.monotonic())

    def doing(self):
        """지금 하는 공구 작업의 (단계, 안내). 쉬고 있거나 소식이 3초 넘게 없으면 빈 값"""
        kind, text, at = getattr(self, '_doing', ('', '', 0.0))
        return (kind, text) if kind not in ('', '대기') and time.monotonic() - at < 3.0 else ('', '')

    def overhear(self, audio):
        """움직이는 동안 시동어 없이 한 말. 멈추라는 말만 따르고 나머지는 버린다."""
        try:
            text = self._client.audio.transcriptions.create(
                model=self._stt_model, language='ko', file=('speech.wav', to_wav(audio))).text.strip()
        except Exception as error:
            self.get_logger().warning(f'움직이는 동안의 말을 글로 바꾸지 못함: {error}')
            return
        # 내 대답과 겹쳐 녹음되면 "멈춰"만 따로 들리지 않는다. 대답에는 멈추라는 말을 넣지 않으므로 섞여 있기만 해도 멈춘다
        speaker = getattr(self, 'speaker', None)
        mixed = speaker is not None and speaker.echo() and halts_mixed(text)
        if not (halts(WAKE.sub('', text)) or mixed) or ListenNode.doing(self)[0] not in ('이동 중', '확인 중', '확인 대기'):
            return
        if speaker is not None:
            speaker.cut()
        ListenNode.forget(self)                                # 묻던 것과 보내려던 명령부터 버린다
        self.get_logger().info(f'시동어 없이 멈춤: "{text}"')
        if hasattr(self._button, 'stop'):
            self._button.stop('멈춰')
        else:
            self._halted = True  # 발행은 듣는 스레드가 한다

    def make_wake(self, engine, paths, threshold):
        if engine not in ('auto', 'speech', 'model', 'button'):
            raise ValueError(f'wake_engine 값이 잘못됨: {engine}')
        if engine == 'button':
            return None
        speech = None
        if engine == 'speech' or engine == 'auto' and os.path.exists(os.path.join(EARS_ENV, 'bin/python')):
            try:
                ear = LocalEar()
                self.get_logger().info(f'시동어: "가제툴", "하이 가제툴" ({ear.device})')
                speech = SpeechWake(ear)
            except (OSError, RuntimeError) as error:
                if engine == 'speech':
                    raise
                self.get_logger().warning(f'"가제툴" 인식기를 켜지 못함: {error}')
        warn = self.get_logger().warning
        if engine == 'speech':
            return BothWake([speech], warn)

        paths = [os.path.expanduser(path) for path in paths if path]
        for path in [path for path in paths if not os.path.exists(path)]:
            self.get_logger().warning(f'시동어 모델이 없어 제외함: {path}')
            paths.remove(path)
        if not paths:
            return BothWake([speech], warn) if speech else None
        known = paths == [os.path.expanduser(DEFAULT_WAKE_MODEL)]
        phrase = '헬로 로키' if known else os.path.splitext(os.path.basename(paths[0]))[0]
        try:
            model = ModelWake(paths, threshold, phrase)
        except Exception as error:
            if speech is None:
                raise
            warn(f'"{phrase}" 모델을 켜지 못함: {error}')
            return BothWake([speech], warn)
        self.get_logger().info(f'시동어: "{phrase}"')
        return BothWake([speech, model] if speech else [model], warn)

    def save(self, msg, compressed):
        self._camera.save(msg, compressed, self.get_clock().now().nanoseconds / 1e9)

    def keep_names(self):
        """새로 등록하거나 지운 공구의 이름을 뒤에서 따라간다. MongoDB를 기다리는 동안에도 말은 계속 듣는다."""
        while not self._closed.wait(RENEW):
            try:
                tools.refresh()
            except Exception as error:
                self.get_logger().warning(f'공구 이름을 다시 읽지 못함: {error!r}', throttle_duration_sec=60.0)

    def destroy_node(self):
        self._closed.set()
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
        remember(self, text)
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
        ear = getattr(self, '_stop_ear', None) if self._wake else None      # 버튼으로만 듣게 켰으면 따로 듣지 않는다
        if ear:
            ear.reset()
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
                if ear:
                    ear.reset()
                self._notify('level', (0.0, noise.threshold))
                continue
            if not getattr(getattr(self, 'speaker', None), 'talking', False):   # 내 목소리를 주변 소음으로 재면 그다음 "멈춰"를 놓친다
                noise.add(frame)
            self._notify('level', (rms(frame), noise.threshold))
            if ear:
                if ListenNode.doing(self)[0] in ('이동 중', '확인 중', '확인 대기') and getattr(self._button, 'wake', True):
                    ear.feed(frame, noise.threshold)
                else:
                    ear.reset()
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
                chime()
                if heard.audio is not None:  # "하이 가제툴, 망치 줘"처럼 이어서 말했다
                    return heard.audio
                ignore_sec = 0.4  # 시동어 끝소리와 띠링 소리를 명령의 시작으로 보지 않는다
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
            elif hasattr(self, '_executor_voice'):
                ListenNode.sync(self)       # 작업 상태가 묵으면 그 사이의 "멈춰"를 버리게 된다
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
        remember(self, command)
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
            if STOP.search(re.sub(r'[\W_]', '', text)):       # 멈추지 마, 어떻게 멈춰. 부른 뒤의 말을 조용히 버리지 않는다
                self._notify('ask', '로봇을 멈추려면 "멈춰", 맡긴 일을 그만두려면 "취소"라고 말해 주세요.')
                return
            if not re.sub(r'[\W_]', '', text):                # 부르기만 했다
                self._notify('ask', '네, 말씀하세요.')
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
        result, sure = parse(text, {}), time.monotonic() < getattr(self, '_enroll', 0.0) and sure_answer(text)
        self._enroll = 0.0
        if way := guide(text):                                 # DB가 꺼져 있어도 답한다
            return Result(ask=way), None
        if sure:
            return Result(*sure), None
        if result.action:
            return result, None
        kept, until, pending = dialog or (None, 0, None)
        if kept and kept[0] == 'which':                        # "검은 몽키, 파란 몽키 중 어느 것을 드릴까요?"의 대답
            tool = by_color(text, kept[1]) if time.monotonic() < until else ''
            if tool:
                return Result(action=kept[2], tool=tool), None
            dialog = kept = None
        try:
            aliases = self._db.tool_aliases()
            result = parse(text, aliases)
        except ToolDBError:
            return Result(ask='공구 DB에 연결하지 못했습니다. 다시 말해 주세요.'), None
        if result.action:
            return result, None
        if '중 어느 것' in result.ask:
            sides = [f'_{side}' for side, name in SIDES.items() if any(name.fullmatch(word) for word in text.split())]
            tools = set().union(*talk.tools_in(text, aliases)[1])
            return result, (('which', tools, 'deliver' + (sides[0] if len(sides) == 1 else '')), time.monotonic() + WAIT, None)
        left = pending and time.monotonic() < pending[0]
        if re.search(r'[?？]', text) and (re.sub(r'[\W_]', '', text) in YES or talk.agreed(text, '')) and (left or kept and time.monotonic() < until):
            return Result(ask='그렇게 할까요? "응"이나 "아니"로 말해 주세요.'), dialog
        if left and talk.agreed(text, pending[1]):
            text = '응'
        elif left and pending[1] == 'return' and re.sub(r'[\W_]', '', text) in YES:      # "걸어 둘까요?"에 "줘"
            return Result(ask='걸어 둘지, 공구를 드릴지 다시 말해 주세요.'), None

        def chat():
            kind, note = ListenNode.doing(self)
            aliases = self._db.tool_aliases()
            said = talk.hear(text, aliases, talk.recent(getattr(self, '_heard', ()), aliases), kind and f'{kind} 상태예요. {note}')
            if not said:
                return None
            offer = (time.monotonic() + WAIT, said.action, said.tool, None, {}, '') if said.action else None
            return Result(ask=said.ask), (None, 0, offer)

        asking = kept and time.monotonic() < until             # 되물은 것의 대답부터 본다
        if text != '응' and not asking and (answer := chat()):
            return answer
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
        advisor.wait, advisor.until = kept, until
        advice = advisor.hear(text)
        if advice:
            return advice, (advisor.wait, advisor.until, None)
        if asking and (answer := chat()):
            return answer
        if text != '응' and not self._judge_model or not text.strip() or '중 어느 것' in result.ask:
            return result, None
        agent = Agent(self._db, self._client.with_options(max_retries=0), see, self._judge_model)
        agent.pending = pending
        result = agent.hear(mend(text, None), deadline)
        return result, (None, 0, agent.pending)

    def sync(self):
        """밀린 메시지를 받고, 시동어 없이 들은 멈춤을 보낸다."""
        for _ in range(4 if hasattr(self, '_mine') else 3):  # 카메라 두 개, 작업 상태, 단독 듣기의 명령
            self._executor_voice.spin_once(timeout_sec=0)
        if getattr(self, '_halted', None):
            self._halted = None
            ListenNode.forget(self)
            ListenNode.reply(self, Result(action='stop'), generation(self))

    def poll(self):
        ListenNode.sync(self)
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
        if result.again:
            with _DIALOG:
                self._work, self._dialog = None, None
            if result.say:
                self.get_logger().info(result.say)
            if self._notify('text', result.again) is not True and request is generation(self):      # 걸이판 말을 처리하는 화면이 없다
                self._notify('ask', f'"{result.again}"라고 말해 주세요.')
            return
        # 화면이 가림을 조회하는 사이에도 취소할 수 있다.
        taken = result.action == 'deliver' and dialog and self._notify('deliver', result.tool) is True
        with _DIALOG:
            if work is not self._work or request is not generation(self):
                return
            self._work, self._dialog = None, dialog
            if result.tool:
                remember(self, tool=result.tool)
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
