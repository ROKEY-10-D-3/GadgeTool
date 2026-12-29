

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
