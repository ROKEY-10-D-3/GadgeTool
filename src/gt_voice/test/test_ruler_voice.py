import pytest

from gt_voice.ruler_voice import mend, quick


@pytest.mark.parametrize('text', ['나죠', '나조', '도와줘'])
def test_누를_때만_놓기로_고친다(text):
    assert mend(text, 'holding') == '놔줘'
    assert mend(text, 'idle') == text


@pytest.mark.parametrize('text, expected', [
    ('차 잡아줘', '자 잡아줘'),
    ('짜 잡아줘', '자 잡아줘'),
    ('좌 잡아줘', '자 잡아줘'),
    ('쟈 잡아줘', '자 잡아줘'),
    ('기차 잡아줘', '기차 잡아줘'),
])
def test_다른_낱말_속이_아닐_때만_자로_고친다(text, expected):
    assert mend(text, 'idle') == expected


@pytest.mark.parametrize('text, idle, holding', [
    ('자 좀 잡아줘', 'hold', None),
    ('차 잡아줘', 'hold', None),
    ('이거 고정해줘', 'hold', None),
    ('놔줘', None, 'release'),
    ('나죠', None, 'release'),
    ('도와줘', None, 'release'),
])
def test_뻔한_말은_상태에_따라_바로_판단한다(text, idle, holding):
    assert quick(text, 'idle') == idle
    assert quick(text, 'holding') == holding


@pytest.mark.parametrize('text', [
    '잡지 마', '놓지 마', '기차 잡아줘', '짐 잡아줘', '자 어디 있어?', '아직 놔주지 마',
])
def test_다른_말과_부정은_바로_판단하지_않는다(text):
    assert quick(text, 'idle') is None
    assert quick(text, 'holding') is None
