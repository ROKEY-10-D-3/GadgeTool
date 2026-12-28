import pytest

from gt_voice.advice import Advisor, Seen
from gt_voice.tool_db import ToolDBError


class DB:
    def materials(self):
        return {'종이': '종이', '폼보드': '폼보드', '우드락': '폼보드'}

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
    assert advisor.hear('우드락').tool == 'cutter'
    assert advisor.hear('이거 자를 거야').ask
    assert advisor.hear('아니 폼보드').tool == 'cutter'


def test_자_유무():
    advisor = Advisor(DB())
    assert advisor.hear('이거 자를 거야').ask
    assert advisor.hear('종이').ask
    assert advisor.hear('있어').tool == 'cutter'
    assert advisor.hear('종이 자를 거야').ask
    assert advisor.hear('없어').tool == 'scissors'
    assert advisor.hear('자 없이 종이 자를 거야').tool == 'scissors'
    assert advisor.hear('자 대고 종이 자를 거야').tool == 'cutter'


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
