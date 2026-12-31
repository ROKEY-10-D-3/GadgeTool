"""대답을 소리로 낼지와 언제 그칠지. 인터넷과 스피커는 쓰지 않는다."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from gt_voice import say as s
from gt_voice.command import STOP_IN, halts
from gt_voice.listen_node import ListenNode


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setenv("GT_SPEAK", "1")
    made, played, hold = [], [], threading.Event()
    hold.set()

    def play(audio, stop):
        played.append(bytes(audio).decode("utf-16-le"))
        while not hold.wait(0.01):
            if stop():
                played.append("그침")
                return
    voice = Mock(make=lambda t: made.append(t) or np.frombuffer(t.encode("utf-16-le"), np.int16))
    voice.name = "시험"
    speaker = s.Speaker([voice], play, str(tmp_path))
    return SimpleNamespace(speaker=speaker, made=made, played=played, hold=hold, folder=tmp_path)


def until(check):
    for _ in range(200):
        if check():
            return True
        time.sleep(0.01)
    return False


def test_소리로_읽지_않는_문장():
    assert s.spoken("망치는 3, 4번에 걸칠게요. tool_task가 켜져 있으면 확인 후 로봇이 움직입니다.") == "망치는 3, 4번에 걸칠게요."
    assert s.spoken('로봇을 멈추려면 "멈춰", 맡긴 일을 그만두려면 "취소"라고 말해 주세요.') == ""
    assert s.spoken("예를 들어 가제툴, 망치 줘라고 말하세요.") == ""
    assert s.spoken("DB가 꺼져 있어요.\nEnter를 눌러야 진행해요.") == "DB가 꺼져 있어요."


def test_만들어_둔_대답에는_멈추라는_말이_없음():
    for text in s.common():
        assert s.spoken(text) == text and not STOP_IN.search(text) and not halts(text)
    assert s.reply("deliver", "hammer") == "네, 망치를 가져올게요." and s.reply("deliver", "ruler").startswith("네, 쇠자를")
    assert s.reply("deliver", "saw").startswith("네, 톱을") and s.reply("stop") == ""


@pytest.mark.parametrize("kind, text, want", [
    ("이동 중", "걸이판", ""), ("확인 중", "사진에서 공구를 찾고 있어요.", ""), ("확인 중", "망치는 3, 4번에 걸칠게요.", "망치는 3, 4번에 걸칠게요."),
    ("확인 대기", "지금 움직여요. 팔에서 떨어져 주세요.", "지금 움직여요. 팔에서 떨어져 주세요."),
    ("완료", "망치를 건넸어요.", "망치를 건넸어요."), ("중단", "python3 -m gt_task.places sync를 하세요.", "문제가 생겼어요. 화면을 봐 주세요."), ("대기", "말해 주세요.", "")])
def test_작업_상태에서_말할_것(kind, text, want):
    assert s.news(kind, text) == want


def test_같은_말은_한_번만_만듦(out):
    out.speaker.say("망치를 건넸어요.")
    assert until(lambda: len(out.played) == 1)
    out.speaker.say("망치를 건넸어요.")
    assert until(lambda: len(out.played) == 2) and out.made == ["망치를 건넸어요."]


def test_상태는_바뀔_때만_말하고_대답과_겹치지_않음(out):
    out.speaker.task("완료", "켜기 전에 끝난 일이에요.")
    out.speaker.say("망치는 3, 4번에 걸칠게요.")
    out.speaker.task("확인 중", "망치는 3, 4번에 걸칠게요.")
    assert until(lambda: out.played)
    for _ in range(3):
        out.speaker.task("완료", "망치 걸었어요.")
    assert until(lambda: len(out.played) == 2)
    time.sleep(0.05)
    assert out.played == ["망치는 삼, 사번에 걸칠게요.", "망치 걸었어요."]


def test_사람이_말하면_그치고_듣는_동안_말하지_않음(out):
    out.hold.clear()
    out.speaker.say("긴 대답이에요.")
    out.speaker.say("밀린 대답이에요.")
    assert until(lambda: out.played)
    out.speaker.hear("listening")
    assert until(lambda: "그침" in out.played)
    out.speaker.say("듣는 중에 온 대답이에요.")
    time.sleep(0.15)
    assert out.played == ["긴 대답이에요.", "그침"]
    out.hold.set()
    out.speaker.hear("waiting")
    assert until(lambda: out.played[-1] == "듣는 중에 온 대답이에요.") and "밀린 대답이에요." not in out.played


def test_움직이기_시작하면_밀린_대답은_버리고_결과는_말함(out):
    out.speaker.task("대기", "말해 주세요.")
    out.speaker.listening = True                                 # 아직 못 말하게 붙잡아 둔다
    out.speaker.say("망치는 3, 4번에 걸칠게요.")
    time.sleep(0.05)
    out.speaker.task("이동 중", "걸이판")
    out.speaker.task("중단", "잡지 못했습니다.")
    out.speaker.listening = False
    assert until(lambda: out.played) and out.played == ["잡지 못했습니다."] and s.MOVING not in out.played


def test_소리를_못_내도_다음_말을_함(out):
    best = Mock(make=Mock(side_effect=OSError("인터넷 없음")))
    last = Mock(make=Mock(side_effect=[OSError("espeak-ng 없음"), np.frombuffer("둘째 대답".encode("utf-16-le"), np.int16)]))
    best.name, last.name = "좋은 목소리", ""
    out.speaker.voices = [best, last]
    out.speaker.say("첫 대답이에요.")
    assert until(lambda: last.make.call_count == 1)
    out.speaker.say("둘째 대답이에요.")
    assert until(lambda: out.played == ["둘째 대답"]) and best.make.call_count == 1 and not list(out.folder.iterdir())


def test_말하는_중에_불러도_결과는_나중에_말함(out):
    out.speaker.task("대기", "말해 주세요.")
    out.speaker.hear("listening")
    out.speaker.task("중단", "잡지 못했습니다.")
    out.speaker.hear("transcribing")
    assert until(lambda: out.played == ["잡지 못했습니다."])


def test_켤_때_이미_잠겨_있으면_말함(out):
    out.speaker.task("잠김", "담당자를 불러 주세요.")
    assert until(lambda: out.played == ["담당자를 불러 주세요."])


def test_끄면_말하지_않음(monkeypatch, tmp_path):
    monkeypatch.setenv("GT_SPEAK", "0")
    make = Mock()
    s.Speaker([make], Mock(), str(tmp_path)).say("망치를 건넸어요.")
    time.sleep(0.05)
    assert not make.make.called


@pytest.mark.parametrize("text, echo, stops", [
    ("멈춰", False, True), ("걸칠게요 멈춰", True, True), ("걸칠게요. 멈춰!", False, False), ("망치는 3, 4번에 걸칠게요", True, False), ("지금 멈춰 있어?", True, False), ("지금 멈춰 있어? 멈춰!", True, True),
    ("어떻게 하면 일단 멈춰?", True, False), ("멈추라고 한 적 없어", True, False)])
def test_내_대답과_겹친_멈춰도_들음(text, echo, stops):
    n = SimpleNamespace(speaker=Mock(echo=lambda: echo), _doing=("이동 중", "걸이판", time.monotonic()), _button=SimpleNamespace(stop=Mock()),
                        _stt_model="", get_logger=Mock(), _client=Mock())
    n._client.audio.transcriptions.create.return_value = SimpleNamespace(text=text)
    ListenNode.overhear(n, np.zeros(1280, np.int16))
    assert n._button.stop.called == stops


def test_움직인다는_안내는_한_작업에_한_번(out):
    out.speaker.task("대기", "말해 주세요.")
    out.speaker.task("이동 중", "걸이판")                        # 확인 대기를 못 받았다
    assert until(lambda: out.played == [s.MOVING])
    out.speaker.task("이동 중", "처음 자세")
    out.speaker.task("완료", "망치를 건넸어요.")
    out.speaker.task("확인 대기", s.MOVING)
    out.speaker.task("이동 중", "걸이판")
    assert until(lambda: len(out.played) == 3)
    time.sleep(0.05)
    assert out.played == [s.MOVING, "망치를 건넸어요.", s.MOVING]


def test_멈추면_움직인다는_안내도_버림(out):
    out.speaker.task("대기", "말해 주세요.")
    out.speaker.listening = True
    out.speaker.task("확인 대기", s.MOVING)
    out.speaker.cut()
    out.speaker.listening = False
    time.sleep(0.15)
    assert out.played == []


def test_OpenAI_목소리는_따로_키를_넣었을_때만(monkeypatch, tmp_path):
    import openai
    monkeypatch.setattr(openai, "OpenAI", Mock())
    monkeypatch.setenv("GT_TTS_ENV", str(tmp_path))
    openai.OpenAI.return_value.audio.speech.create.return_value.content = b"\1\0" * 2400
    monkeypatch.delenv("GT_SPEAK_KEY", raising=False)
    assert [type(v) for v in s.Speaker(folder=str(tmp_path)).voices] == [s.Supertonic, s.Espeak]
    monkeypatch.setenv("GT_SPEAK_KEY", "my-key")
    voices = s.Speaker(folder=str(tmp_path)).voices
    assert [type(v) for v in voices] == [s.OpenAIVoice, s.Supertonic, s.Espeak]
    assert len(voices[0].make("네.")) == 4410 and openai.OpenAI.call_args.kwargs["api_key"] == "my-key"


FAKE = """#!/usr/bin/env python3
import struct, sys
for line in sys.stdin.buffer:
    text = line.decode().strip()
    if text == "꺼짐":
        sys.exit(1)
    if text != "늦음":
        data = b"" if text == "실패" else text.encode("utf-16-le")
        sys.stdout.buffer.write(struct.pack("<I", len(data)) + data)
        sys.stdout.buffer.flush()
"""


def test_따로_도는_목소리가_꺼지거나_늦어도_다시_켬(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    python = tmp_path / "bin/python"
    python.write_text(FAKE)
    python.chmod(0o755)
    monkeypatch.setenv("GT_TTS_ENV", str(tmp_path))
    voice = s.Supertonic(wait=1.0)

    def said(text):
        return bytes(voice.make(text)).decode("utf-16-le")
    assert said("망치를\n건넸어요.") == "망치를 건넸어요."
    for text, error in (("실패", RuntimeError), ("꺼짐", EOFError), ("늦음", TimeoutError)):
        with pytest.raises(error):
            voice.make(text)
        assert said("다음 말") == "다음 말"
    voice.work.stdin.close()
    voice.work.wait(3)


@pytest.mark.parametrize("text, want", [
    ("렌치는 8번에 걸려 있어요.", "렌치는 팔번에 걸려 있어요."), ("망치는 3, 4번에 걸칠게요.", "망치는 삼, 사번에 걸칠게요."),
    ("3일 전에 본 기록이에요.", "삼일 전에 본 기록이에요."), ("2시간 전에", "두 시간 전에"), ("10분 전에", "십분 전에"),
    ("12-28 19:54에 저장", "십이월 이십팔일 오후 일곱 시 오십사분에 저장"), ("00:05에", "오전 열두 시 오분에"),
    ("공구 2개, 후크 20개", "공구 두 개, 후크 스무 개"), ("너비 13.5mm", "너비 십삼 점 오밀리미터"), ("1번째", "첫 번째"), ("폭 13mm로", "폭 십삼밀리미터로"), ("6월 105번", "유월 백오번"),
    ("렌치를 가져올게요.", "렌치를 가져올게요.")])
def test_숫자는_한글로_읽음(text, want):
    assert s.aloud(text) == want


def test_소리를_만들_때_숫자가_남지_않음(out):
    out.speaker.say("렌치는 8번에 걸려 있어요.")
    assert until(lambda: out.played) and out.made == ["렌치는 팔번에 걸려 있어요."]
