import pytest

from gt_voice.command import parse

# 파란 몽키를 넣기 전 DB
ALIASES = {
    '망치': {'hammer'}, '해머': {'hammer'}, '장도리': {'hammer'},
    '커터칼': {'cutter'}, '커터': {'cutter'}, '칼': {'cutter'},
    '쇠자': {'ruler'},
    '드라이버': {'screwdriver'}, '도라이바': {'screwdriver'},
    '몽키': {'monkey_wrench'}, '몽키렌치': {'monkey_wrench'}, '몽키스패너': {'monkey_wrench'},
    '렌치': {'wrench'}, '스패너': {'wrench'},
    '쇠줄': {'file'},
    '직각자': {'square'},
    '톱': {'saw'}, '줄톱': {'saw'},
    '플라이어': {'pliers'}, '펜치': {'pliers'}, '뺀찌': {'pliers'},
}


@pytest.mark.parametrize('text, tool', [
    ('망치 줘', 'hammer'),
    ('망치 좀 주워', 'hammer'), ('망치 좀 주워 줘', 'hammer'), ('망치 주워요', 'hammer'), ('망치 좀주워', 'hammer'), ('망치 가져다주워', 'hammer'),
    ('해머 줘.', 'hammer'),
    ('장도리 줘', 'hammer'),
    ('스패너 줘', 'wrench'),
    ('몽키스패너 줘', 'monkey_wrench'),
    ('망치를 좀 가져다 주세요', 'hammer'),
    ('망치줘', 'hammer'),
    ('뺀찌 갖다줘', 'pliers'),
    ('커터 칼 줘', 'cutter'),
    ('망치, 해머 줘', 'hammer'),
    ('망치 줄래', 'hammer'),
    ('쇠자 줘', 'ruler'),
    ('직각자 줘', 'square'),
    ('직각 자 줘', 'square'),
    ('렌치 줘', 'wrench'),
    ('몽키 줘', 'monkey_wrench'),
    ('몽키 렌치 줘', 'monkey_wrench'),
    ('쇠줄 줄래', 'file'),
    ('드라이버 줘', 'screwdriver'),
    ('톱 줘', 'saw'),
    ('플라이어 줘', 'pliers'),
    ('망치죠', 'hammer'),     # 마이크 시험에서 실제로 나온 글
    ('직각자조', 'square'),   # 마이크 시험에서 실제로 나온 글
    ('쇠자 져', 'ruler'),
    ('렌치 죠요', 'wrench'),
    ('톱 가져다죠', 'saw'),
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
    '망치 안 죠',
    '이건 망치죠',            # 달라는 말이 아님
    '커터칼 좀',              # 마이크 시험에서 실제로 나온 글
    '조',
    '가위 줘',                # 목록에 없는 공구
    '자 줘',                  # 쇠자로만 부른다
    '줄 줘',                  # 쇠줄로만 부른다
    '자, 망치 줘',            # 모르는 말이 섞임
    '',
])
def test_확실하지_않으면_되묻기(text):
    result = parse(text, ALIASES)
    assert result.ask and not result.action and not result.tool


def test_한_별명이_두_공구를_가리키면_되묻기():
    result = parse('집게 줘', {'집게': {'pliers', 'clamp'}})
    assert result.ask and not result.action and not result.tool
    aliases = {'집게': {'pliers', 'clamp'}, '펜치': {'pliers'}, '클램프': {'clamp'}}
    result = parse('집게 줘', aliases)
    assert '펜치' in result.ask and '클램프' in result.ask and not result.action


def test_몽키_전달():
    for name in ('몽키', '검은 몽키'):
        assert parse(name + ' 가져다줘', ALIASES)[:2] == ('deliver', 'monkey_wrench')
    assert not parse('파란 몽키 줘', ALIASES).action
    black, blue = 'monkey_wrench', 'monkey_wrench_blue'
    aliases = {a: {black, blue} for a in ('몽키', '몽키렌치', '몽키스패너')}
    aliases.update({'검은몽키': {black}, '파란몽키': {blue}, '파란색몽키': {blue}})
    for text in ('몽키 줘', '몽키 렌치 줘', '몽키스패너 줘'):
        result = parse(text, aliases)
        assert not result.action and not result.tool
        assert '검은 몽키' in result.ask and '파란 몽키' in result.ask
    for text, tool in [('검은 몽키 줘', black), ('파란 몽키 줘', blue), ('파란색 몽키 줘', blue)]:
        assert parse(text, aliases)[:2] == ('deliver', tool)


@pytest.mark.parametrize('text, action', [
    ('자 좀 잡아줘', 'hold'),
    ('쇠자 꽉 잡아 주세요.', 'hold'),
    ('이거 고정해줘', 'hold'),
    ('눌러줘', 'hold'),
    ('차 좀 잡아줘', 'hold'),   # "자"를 잘못 적은 글
    ('놔줘', 'release'),
    ('이제 놔 줘', 'release'),
    ('나죠', 'release'),        # "놔줘"를 잘못 적은 글
])
def test_자_고정과_놓기(text, action):
    result = parse(text, ALIASES)
    assert (result.action, result.tool, result.ask) == (action, '', '')


@pytest.mark.parametrize('text', [
    '잡지 마', '아직 놓지 마', '망치 잡아줘', '직각자 잡아줘', '자 잡아줘 하지 마', '자, 시작하자',
])
def test_자_명령으로_넘겨짚지_않기(text):
    assert not parse(text, ALIASES).action


@pytest.mark.parametrize('text, unsure', [
    ('선 그을 거니까 잡고 있어', True),
    ('쇠자 안 움직이게 해줘', True),
    ('망치 치워 줘', False),
    ('커피 줘', False),
    ('', False),
])
def test_자_이야기일_수_있을_때만_더_판단(text, unsure):
    assert parse(text, ALIASES).unsure is unsure


@pytest.mark.parametrize('text, action', [
    ('망치 왼쪽에 줘', 'deliver_left'), ('왼쪽에 망치 줘', 'deliver_left'), ('망치 좌측으로 가져다줘', 'deliver_left'), ('망치 왼쪽에 놔줘', 'deliver_left'),
    ('망치 오른쪽에 줘', 'deliver_right'), ('망치 오른편에다 놔', 'deliver_right')])
def test_놓을_쪽(text, action):
    assert parse(text, ALIASES)[:3] == (action, 'hammer', '')


@pytest.mark.parametrize('text', ['망치 왼쪽 오른쪽에 줘', '왼쪽에 줘', '망치 왼쪽', '망치 놔', '망치 왼쪽에 버려'])
def test_놓을_쪽이_애매하면_되물음(text):
    result = parse(text, ALIASES)
    assert result.ask and not result.action


@pytest.mark.parametrize('text', ['망치 오른쪽으로 가 줘', '왼쪽 망치 놔둬', '왼쪽에 망치 놔둬', '왼쪽 망치 줘'])
def test_가라거나_두라는_말은_전달이_아님(text):
    result = parse(text, ALIASES)
    assert result.ask and not result.action
