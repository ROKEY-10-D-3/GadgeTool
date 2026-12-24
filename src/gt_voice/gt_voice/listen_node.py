"""버튼(Enter)이나 시동어로 듣기를 시작하고, 이어지는 한 문장을 명령으로 바꾼다."""

import io
import os
import select
import sys
import wave

import rclpy
from rclpy.node import Node

from gt_interfaces.msg import VoiceCommand
from gt_voice.command import parse
from gt_voice.tool_db import ToolDB, ToolDBError
from gt_voice.utterance import DONE, FRAME, NO_SPEECH, SAMPLE_RATE, NoiseFloor, Utterance

# 수업에서 받은 "헬로 로키" 모델. 가제툴 전용 시동어를 정할 때까지 쓴다.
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
    """터미널의 Enter를 버튼으로 쓴다."""

    def __init__(self):
        self._open = True

    def pressed(self):
        if not self._open or not select.select([sys.stdin], [], [], 0)[0]:
            return False
        if sys.stdin.readline() == '':  # 입력이 닫힘
            self._open = False
            return False
        return True


class WakeWord:
    def __init__(self, paths, threshold):
        from openwakeword.model import Model
        self._model = Model(wakeword_models=paths)
        self._threshold = threshold

    def detect(self, frame):
        """감지한 시동어 이름과 점수를 돌려준다. 없으면 None."""
        name, score = max(self._model.predict(frame).items(), key=lambda item: item[1])
        return (name, float(score)) if score >= self._threshold else None

    def reset(self):
        self._model.reset()


class ListenNode(Node):
    def __init__(self):
        super().__init__('listen')
        # 시동어 모델 경로. 비어 있으면 버튼만 쓴다.
        paths = self.declare_parameter('wake_models', [DEFAULT_WAKE_MODEL]).value
        threshold = self.declare_parameter('wake_threshold', 0.3).value
        self._device = self.declare_parameter('mic_device', '').value
        self._stt_model = self.declare_parameter('stt_model', 'whisper-1').value

        paths = [os.path.expanduser(path) for path in paths if path]
        for path in [path for path in paths if not os.path.exists(path)]:
            self.get_logger().warning(f'시동어 모델이 없어 제외함: {path}')
            paths.remove(path)
        self._wake = WakeWord(paths, threshold) if paths else None
        self._publisher = self.create_publisher(VoiceCommand, 'voice_command', 10)
        self._button = Button()
        self._db = ToolDB()  # NEO4J_PASSWORD 환경 변수를 쓴다

        from openai import OpenAI
        self._client = OpenAI(timeout=15.0)  # OPENAI_API_KEY 환경 변수를 쓴다

    def open_mic(self):
        import sounddevice as sd
        device = int(self._device) if self._device.isdigit() else self._device or None
        return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                              blocksize=FRAME, device=device)

    def run(self):
        with self.open_mic() as mic:
            while rclpy.ok():
                audio = self.listen_once(lambda: mic.read(FRAME)[0].flatten())
                mic.stop()  # 변환하는 동안 쌓인 소리는 버린다
                text = self.transcribe(audio) if audio is not None else None
                if text:
                    self.interpret(text)
                mic.start()

    def listen_once(self, read):
        """시동을 기다렸다가 한 문장을 녹음한다. 말이 없으면 None."""
        noise = NoiseFloor()
        if self._wake:
            self._wake.reset()
        self.get_logger().info('대기 중: ' + ('Enter 또는 시동어' if self._wake else 'Enter'))
        while True:
            frame = read()
            noise.add(frame)
            if self._button.pressed():
                self.get_logger().info('버튼으로 시동')
                ignore_sec = 0.0
                break
            found = self._wake.detect(frame) if self._wake else None
            if found:
                self.get_logger().info(f'시동어로 시동: {found[0]} ({found[1]:.2f})')
                ignore_sec = 0.3  # 시동어 끝소리를 명령의 시작으로 보지 않는다
                break

        self.get_logger().info('말씀하세요')
        utterance = Utterance(noise.threshold, ignore_sec=ignore_sec)
        while True:
            state = utterance.feed(read())
            if state == DONE:
                return utterance.audio
            if state == NO_SPEECH:
                self.get_logger().info('말이 없어 대기로 돌아감')
                return None

    def transcribe(self, audio):
        from openai import OpenAIError
        try:
            result = self._client.audio.transcriptions.create(
                model=self._stt_model, language='ko', file=('speech.wav', to_wav(audio)))
        except OpenAIError as error:
            self.get_logger().error(f'텍스트 변환 실패: {error}')
            return None
        text = result.text.strip()
        self.get_logger().info(f'인식 결과: "{text}"')
        return text

    def interpret(self, text):
        try:
            aliases = self._db.tool_aliases()
        except ToolDBError as error:
            self.get_logger().error(f'공구 DB 조회 실패: {error}')
            return
        result = parse(text, aliases)
        if result.ask:
            self.get_logger().info(f'되묻기: {result.ask}')
            return
        if self._publisher.get_subscription_count() == 0:
            self.get_logger().warning('명령을 받는 노드가 없음')
        self._publisher.publish(VoiceCommand(action=result.action, tool=result.tool))
        self.get_logger().info(f'명령 발행: action={result.action}, tool={result.tool}')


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
