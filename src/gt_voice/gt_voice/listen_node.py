"""버튼(Enter)이나 시동어로 듣기를 시작하고, 이어지는 한 문장을 명령으로 바꾼다. 말 대신 글로 쳐도 된다."""

import io
import os
import select
import sys
import time
import wave

import rclpy
from rclpy.node import Node

from gt_interfaces.msg import VoiceCommand
from gt_voice.command import Result, parse
from gt_voice.ruler_voice import ANSWER, ANSWERS, EARS_ENV, PROMPT, WAKE, beep, mend
from gt_voice.tool_db import ToolDB, ToolDBError
from gt_voice.utterance import DONE, FRAME, NO_SPEECH, SAMPLE_RATE, NoiseFloor, Utterance, rms
from gt_voice.wake import LocalEar, ModelWake, SpeechWake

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
        # 정해 둔 말이 아닐 때 자 고정인지 판단하는 모델. 비어 있으면 묻지 않는다
        self._judge_model = self.declare_parameter('judge_model', 'gpt-4o').value
        self._wake = self.make_wake(engine, paths, threshold)
        self._publisher = self.create_publisher(VoiceCommand, 'voice_command', 10)
        self._button = button or Button()
        self._db = ToolDB()  # NEO4J_PASSWORD 환경 변수를 쓴다

        from openai import OpenAI
        self._client = OpenAI(timeout=15.0)  # OPENAI_API_KEY 환경 변수를 쓴다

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

    def destroy_node(self):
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
        with mic:
            called = False
            while rclpy.ok():
                audio = self.listen_once(lambda: mic.read(FRAME)[0].flatten(), called)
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
                time.sleep(0.05)
                text = self._button.read()
            if text:
                self.take_typed(text)

    def take_typed(self, text):
        self.get_logger().info(f'글로 입력: "{text}"')
        if not self._notify('text', text):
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
        while not called:
            if not rclpy.ok():
                return None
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
        self._notify('transcribing')
        try:
            result = self._client.audio.transcriptions.create(
                model=self._stt_model, language='ko', file=('speech.wav', to_wav(audio)))
        except OpenAIError as error:
            self.get_logger().error(f'텍스트 변환 실패: {error}')
            self._notify('error', '말을 글로 바꾸지 못했습니다. 인터넷과 API 키를 확인하세요.')
            return None
        text = result.text.strip()
        self.get_logger().info(f'인식 결과: "{text}"')
        self._taken = self._notify('text', text) is True  # "멈춰"를 화면이 처리했는데 다시 해석하면 놓기로 잘못 나갈 수 있다
        return text

    def judge(self, text):
        """정해 둔 말이 아닐 때 자를 고정하라는(hold), 놓으라는(release) 말인지 묻는다. 확실하지 않으면 none."""
        from openai import OpenAIError
        state = '알 수 없다. 자를 누르고 있을 수도 있고 아닐 수도 있다'
        try:
            reply = self._client.chat.completions.create(
                model=self._judge_model, temperature=0, max_tokens=5,
                messages=[{'role': 'system', 'content': PROMPT.format(state=state)},
                          {'role': 'user', 'content': mend(text, None)}])
        except OpenAIError as error:
            self.get_logger().error(f'뜻 판단 실패: {error}')
            return 'none'
        word = (reply.choices[0].message.content or '').strip(' .\n"\'').lower()
        self.get_logger().info(f'뜻 판단: {word}')
        return word if word in ANSWERS else 'none'

    def interpret(self, text):
        broken = False
        try:
            aliases = self._db.tool_aliases()
        except ToolDBError as error:
            self.get_logger().error(f'공구 DB 조회 실패: {error}')
            aliases, broken = {}, True  # 공구 이름이 필요 없는 자 고정과 놓기는 DB 없이도 받는다
        result = parse(text, aliases)
        if result.unsure and self._judge_model:
            word = self.judge(text)
            if word in ('hold', 'release'):
                result = Result(action=word)
            elif word == 'cut':
                result = Result(ask=ANSWER['cut'])
        if broken and not result.action:
            self._notify('error', '공구 DB에 연결하지 못했습니다.')
            return
        if result.ask:
            self.get_logger().info(f'되묻기: {result.ask}')
            self._notify('ask', result.ask)
            return
        if self._publisher.get_subscription_count() == 0:
            self.get_logger().warning('명령을 받는 노드가 없음')
        self._publisher.publish(VoiceCommand(action=result.action, tool=result.tool))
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
