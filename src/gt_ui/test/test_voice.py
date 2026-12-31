

def test_dead_microphone_is_told():
    """소리 장치가 없으면 무음(0)만 들어온다. 조용한 마이크와 끈 마이크는 알리지 않는다."""
    from types import SimpleNamespace

    from gt_ui.voice import SILENT, Voice
    voice = Voice(SimpleNamespace())
    start = voice.sound
    voice.hush(start + 2)
    assert voice.note == ""
    voice.hush(start + 4)
    assert voice.note == SILENT
    voice.level = 0.4
    voice.hush(start + 5)
    assert voice.note == ""
    voice.level, voice.keys.muted = 0.0, True
    voice.hush(start + 60)
    assert voice.note == ""


def test_시동어를_꺼도_점수는_재고_듣지_않는다():
    from types import SimpleNamespace

    from gt_ui.voice import Keys, WakeGate
    keys = Keys()
    gate = WakeGate(SimpleNamespace(feed=lambda frame, loud: "들음", score=0.7, reset=lambda: "비움"), keys)
    assert gate.feed(None, 1) == "들음"
    keys.wake = False
    assert gate.feed(None, 1) is None and gate.score == 0.7 and gate.reset() == "비움"


def test_오래된_소리와_점수는_보내지_않는다(monkeypatch):
    from types import SimpleNamespace

    from gt_ui import voice as module
    clock = SimpleNamespace(monotonic=lambda: clock.now, now=100.0)
    monkeypatch.setattr(module, "time", clock)
    voice = module.Voice(SimpleNamespace(say=lambda *_: None))
    voice.mic = True
    voice.event("waiting", "헬로 로키")
    voice.event("level", (300.0, 200.0))
    voice.event("score", (0.6, 0.3))
    now = voice.fast()
    assert (now["loud"], now["score"], now["score_now"]) == (300.0, 0.6, 0.6)
    voice.state = "transcribing"
    assert voice.fast()["loud"] is None                   # 옮기는 동안은 마이크가 쉰다
    voice.state = "waiting"
    clock.now += 2
    now = voice.fast()
    assert (now["loud"], now["score"], now["score_now"], now["note"]) == (None, 0.6, None, "")
    clock.now += 3
    now = voice.fast()
    assert now["score"] is None and now["note"] == module.STUCK
