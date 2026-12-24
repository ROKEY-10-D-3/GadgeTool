import pytest

from gt_voice.command import parse

ALIASES = {
    '드라이버': {'screwdriver'}, '펜치': {'pliers'}, '뺀찌': {'pliers'},
    '망치': {'hammer'}, '해머': {'hammer'}, '가위': {'scissors'},
    '커터칼': {'cutter'}, '커터': {'cutter'}, '칼': {'cutter'}, '톱': {'hacksaw'},
}


@pytest.mark.parametrize('text, tool', [
    ('망치 줘', 'hammer'),
    ('해머 줘.', 'hammer'),
    ('망치를 좀 가져다 주세요', 'hammer'),
    ('망치줘', 'hammer'),
    ('뺀찌 갖다줘', 'pliers'),
    ('커터 칼 줘', 'cutter'),
    ('망치, 해머 줘', 'hammer'),
])
def test_전달_명령(text, tool):
    result = parse(text, ALIASES)
    assert (result.action, result.tool, result.ask) == ('deliver', tool, '')


@pytest.mark.parametrize('text', [
    '망치 말고 펜치 줘',      # 공구가 둘
    '펜치, 드라이버, 망치',
    '커피 줘',                # 없는 공구
    '그거 줘',
    '나 커피 마실거야',
    '망치',                   # 무엇을 할지 모름
    '망치 치워 줘',           # 다른 동작
    '망치 치워줘',
    '망치 주지 마',           # 부정
    '망치 안 줘도 돼',
    '가위바위보',
    '',
])
def test_확실하지_않으면_되묻기(text):
    result = parse(text, ALIASES)
    assert result.ask and not result.action and not result.tool


def test_한_별명이_두_공구를_가리키면_되묻기():
    assert parse('집게 줘', {'집게': {'pliers', 'clamp'}}).ask
