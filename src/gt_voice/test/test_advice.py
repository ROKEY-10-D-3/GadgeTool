import pytest

from gt_voice.advice import Advisor, Seen
from gt_voice.tool_db import ToolDBError


class DB:
    def materials(self):
        return {'종이': '종이', '폼보드': '폼보드', '우드락': '폼보드', '못': '못'}

    def needs(self, action):
        assert action == '자르기'
        return {'종이': [('cutter', 'ruler', None), ('scissors', None, 'ruler')],
                '폼보드': [('cutter', None, None)]}


@pytest.mark.parametrize('ruler, tool', [(True, 'cutter'), (False, 'scissors')])
def test_사진_확인(ruler, tool):
    for text in ('이거 자를 거야', '종이 자를 거야'):
        advisor = Advisor(DB(), lambda names: Seen('종이', {'ruler': ruler}))
        result = advisor.hear(text)
        assert '드릴까요' in result.ask and not result.action
        assert advisor.hear('응').tool == tool
        assert advisor.hear('응') is None


def test_아니_소재_바꾸기():
    advisor = Advisor(DB(), lambda names: Seen('종이', {'ruler': False}))
    assert advisor.hear('이거 자를 거야').ask
    assert advisor.hear('아니').ask
    assert '드릴까요' in advisor.hear('우드락').ask and advisor.hear('응').tool == 'cutter'
    assert advisor.hear('이거 자를 거야').ask
    assert '드릴까요' in advisor.hear('아니 폼보드').ask and advisor.hear('응').tool == 'cutter'


def test_자_유무():
    advisor = Advisor(DB())
    assert advisor.hear('이거 자를 거야').ask
    assert advisor.hear('종이').ask
    assert '드릴까요' in advisor.hear('있어').ask and advisor.hear('응').tool == 'cutter'
    assert advisor.hear('종이 자를 거야').ask
    assert '드릴까요' in advisor.hear('없어').ask and advisor.hear('응').tool == 'scissors'
    assert '드릴까요' in advisor.hear('자 없이 종이 자를 거야').ask and advisor.hear('응').tool == 'scissors'
    assert '드릴까요' in advisor.hear('자 대고 종이 자를 거야').ask and advisor.hear('응').tool == 'cutter'


def test_사진_소재만_앎():
    advisor = Advisor(DB(), lambda names: Seen('종이'))
    assert advisor.hear('이거 자를 거야').ask
    assert '드릴까요' in advisor.hear('아니').ask
    assert advisor.hear('응').tool == 'scissors'


def test_시간_지남(monkeypatch):
    now = 0
    monkeypatch.setattr('gt_voice.advice.time.monotonic', lambda: now)
    advisor = Advisor(DB(), lambda names: Seen('폼보드'))
    assert advisor.hear('이거 자를 거야').ask
    now = 20
    assert advisor.hear('응') is None


def test_DB_끊김():
    class Broken(DB):
        def needs(self, action):
            raise ToolDBError
    assert Advisor(Broken()).hear('폼보드 자를 거야').ask


@pytest.mark.parametrize('text', ['자를 잡아줘', '자를 게시판에 걸어줘', '자르지 마'])
def test_자르기_아님(text):
    assert Advisor(DB()).hear(text) is None


@pytest.mark.parametrize('text, action, material, tool', [
    ('못 박을 때 뭐 써?', '박기', '못', 'hammer'),
    ('못을 박으려면 뭐가 필요해?', '박기', '못', 'hammer'),
    ('못 박으려는데 어떤 공구 써?', '박기', '못', 'hammer'),
    ('못 박을 건데 뭐 쓰지?', '박기', '못', 'hammer'),
    ('못 박는 데 뭐 써?', '박기', '못', 'hammer'),
    ('철사를 구부릴 때 뭐 써?', '구부리기', '철사', 'pliers'),
    ('금속을 다듬으려면 뭐 써?', '다듬기', '금속', 'file'),
    ('종이에 선을 그을 때 뭐 써?', '선 긋기', '종이', 'ruler'),
    ('폼보드에 선 그으려면 뭐 써?', '선 긋기', '폼보드', 'ruler'),
    ('나무에 선 그으려는데 뭐 써?', '선 긋기', '나무', 'ruler'),
    ('나무 직각 잴 때 뭐 써?', '직각 재기', '나무', 'square'),
    ('볼트 조이려면 뭐 써?', '조이기', '볼트', 'wrench'),
    ('너트를 풀 때 뭐 써?', '풀기', '너트', 'monkey_wrench'),
    ('나사 조일 때 뭘 써?', '조이기', '나사', 'screwdriver'),
])
def test_작업_추천(text, action, material, tool):
    class Hung(DB):
        def tools_for(self, job, name):
            assert (job, name) == (action, material)
            return [dict(tool=tool, present=None, absent=None, hooks=[3])]

    advisor = Advisor(Hung())
    result = advisor.hear(text)
    assert '3번' in result.ask and '드릴까요' in result.ask and not result.action
    assert advisor.hear('네')[:2] == ('deliver', tool)


@pytest.mark.parametrize('text', ['못 박겠어', '못 자르겠어', '못 박지 마', '못 써'])
def test_못_부정(text):
    advisor = Advisor(DB())
    assert advisor.hear(text) is None
    assert advisor.hear('이거 자를 거야').ask
    assert advisor.hear(text) is None


def test_못_박기_DB_끊김():
    class Broken(DB):
        def tools_for(self, action, material):
            raise ToolDBError

    result = Advisor(Broken()).hear('못 박을 때 뭐 써?')
    assert 'DB' in result.ask and not result.action


def test_망치_추천에_이름만_말하면_전달하지_않음():
    class Hung(DB):
        def tools_for(self, action, material):
            return [dict(tool='hammer', present=None, absent=None, hooks=[3])]

    advisor = Advisor(Hung())
    assert advisor.hear('못 박을 때 뭐 써?').ask
    assert advisor.hear('망치') is None


def test_몽키_추천():
    black, blue = 'monkey_wrench', 'monkey_wrench_blue'
    hooks = {'wrench': [3], black: [4], blue: [5]}

    class Hung(DB):
        def tools_for(self, action, material):
            return [dict(tool=t, present=None, absent=None, hooks=nos) for t, nos in hooks.items()]

    advisor = Advisor(Hung())
    question = '볼트 조이려면 뭐 써?'
    for reply, tool in [('파란 몽키', blue), ('검은 몽키', black), ('5번', blue)]:
        ask = advisor.hear(question).ask
        assert '4번 검은 몽키' in ask and '5번 파란 몽키' in ask
        again = advisor.hear('몽키')
        assert not again.action and '검은 몽키' in again.ask and '파란 몽키' in again.ask
        assert advisor.hear(reply)[:2] == ('deliver', tool)
    assert advisor.hear(question).ask and advisor.hear('몽키').ask
    again = advisor.hear('3번')                              # 렌치는 방금 다시 물은 것에 없다
    assert not again or not again.action
    hooks[black] = []
    assert advisor.hear(question).ask
    assert advisor.hear('몽키').tool == blue
    del hooks[blue]
    hooks[black] = [4]
    assert '4번 몽키' in advisor.hear(question).ask
    assert advisor.hear('몽키').tool == black
    hooks['wrench'] = []
    assert advisor.hear(question).ask
    assert advisor.hear('몽키').tool == black
