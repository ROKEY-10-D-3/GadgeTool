"""명령 표에 없는 말의 대답, 그거 다시 줘, 움직이는 동안 시동어 없이 멈추기. DB, GPT, 마이크, 로봇은 쓰지 않는다."""
import threading
import time
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest
from gt_voice import talk
from gt_voice.command import guide, halts, parse, side_job, stop_action
from gt_voice.listen_node import ListenNode
from gt_voice.utterance import FRAME, StopEar
from std_msgs.msg import String

BLACK, BLUE = 'monkey_wrench', 'monkey_wrench_blue'
ALIASES = {'망치': {'hammer'}, '렌치': {'wrench'}, '스패너': {'wrench'}, '드라이버': {'screwdriver'}, '쇠자': {'ruler'},
           '롱노즈': {'long_nose'}, **{a: {BLACK, BLUE} for a in ('몽키', '몽키렌치', '몽키스패너')}}


@pytest.mark.parametrize('text', ['망치 꺼내 줘', '망치 갖고 와', '망치 하나만 줘', '망치 줄 수 있어?', '걸려 있는 망치 줘', '망치 책상에 놔 줘', '망치 필요해'])
def test_흔한_부탁은_바로(text):
    assert parse(text, ALIASES)[:3] == ('deliver', 'hammer', '')


@pytest.mark.parametrize('text', ['망치 필요해?', '망치 필요 없어', '고무망치 줘', '망치 줬어', '망치 달라고 했어', '망치 빼지 마', '망치 꺼내 줬잖아'])
def test_비슷하지만_부탁이_아니면_가지_않음(text):
    assert not parse(text, ALIASES).action


def test_색을_붙인_몽키스패너는_한_공구():
    for text, tool in (('파란 몽키스패너 줘', BLUE), ('검은색 몽키 렌치 줘', BLACK)):
        assert parse(text, ALIASES)[:2] == ('deliver', tool)
    assert '중 어느 것' in parse('몽키스패너 줘', ALIASES).ask and not parse('몽키랑 스패너 줘', ALIASES).action


@pytest.mark.parametrize('text, action, tool', [
    ('그거 다시 줘', 'deliver', 'hammer'), ('아까 그거 줘', 'deliver', 'hammer'), ('또 줘', 'deliver', 'hammer'), ('방금 준 거 다시 가져다줘', 'deliver', 'hammer'),
    ('이거 걸어 줘', 'return', 'hammer'), ('다 썼어', 'return', 'hammer'), ('이제 필요 없어', 'return', 'hammer'),
    ('렌치 다 썼어', 'return', 'wrench'), ('렌치 치워 줘', 'return', 'wrench'), ('드라이버 꽂아 줘', 'return', 'screwdriver'),
    ('망치 말고 렌치 줘', 'deliver', 'wrench'), ('아니 렌치로 줘', 'deliver', 'wrench'), ('망치', 'deliver', 'hammer'),
    ('망치 손에 줘', 'deliver', 'hammer'), ('망치 가져가고 렌치 줘', 'return', 'hammer')])
def test_짐작한_것은_묻기만_함(text, action, tool):
    said = talk.hear(text, ALIASES, 'hammer')
    assert (said.action, said.tool) == (action, tool) and said.ask.endswith('까요?')


@pytest.mark.parametrize('text, part', [
    ('자 어떻게 잡아달라고 해?', '눌러서 고정'), ('자 고정하는 법 알려줘', '눌러서 고정'), ('쇠자는 어떻게 고정해 달라고 해', '눌러서 고정'), ('몇 번에 걸라고 어떻게 말해?', '그 후크'), ('들고 있는 자는 어떻게 잡아달라고 해', '들고 있는 자 잡아'),
    ('공구 어떻게 받아?', '당기세요'), ('망치 어떻게 달라고 해?', '당기세요'), ('새 공구 등록하는 방법 알려줘', '저장해요'), ('새 공구 어떻게 등록해', '저장해요'), ('몽키 어떻게 받아?', '당기세요'), ('정리는 어떻게 시켜?', '하나씩'),
    ('너트 맞추는 거 어떻게 해?', '너트 구멍'), ('멈추려면 어떻게 해?', '멈춰'), ('후크 옮기면 어떻게 해야 돼?', '이대로 저장해'),
    ('드라이버는 어떻게 꽂아 달라고 해', '드라이버 꽂아'), ('무슨 기능 있어?', '새 공구를 등록'), ('명령어 알려줘', '책상 정리해')])
def test_쓰는_법을_물으면_움직이지_않고_알려_줌(text, part):
    for said in (text, text.rstrip('?'), '가제툴, ' + text):               # 음성 인식은 물음표를 자주 빠뜨린다
        assert part in parse(said, ALIASES).ask and not parse(said, {}).action and side_job(said) is None
    reply = talk.hear(text, ALIASES)
    assert part in reply.ask and not reply.action


@pytest.mark.parametrize('text', ['나사 어떻게 풀어?', '망치 어떻게 생겼어?', '이거 어떻게 해?', '자 잡아줘', '망치 줘', '종이를 자르려면 어떻게 해?', '못을 어떻게 박아?',
                                  '액자를 걸려면 어떻게 해?', '전선을 꽂으려면 어떻게 해?', '의자를 고정하려면 어떻게 해?', '액자를 잡으려면 어떻게 해?'])
def test_쓰는_법이_아닌_말은_넘김(text):
    assert not guide(text)


@pytest.mark.parametrize('text', ['망치 주지 마', '망치 아직 치우지 마', '계속해', '천천히 해', '이거 들고 있어', '불 좀 비춰 줘', '너 뭐 할 수 있어?', '고마워', '그거 말고', '더 작은 거 없어?'])
def test_못_하는_일과_잡담은_대답만(text):
    said = talk.hear(text, ALIASES, 'hammer')
    assert said.ask and not said.action


@pytest.mark.parametrize('text', ['응', '못 박을 거 줘', '이거 뭐야?', '폼보드 자를 거야', '그거 어디 있어?', '선 그을 거니까 잡고 있어'])
def test_다른_곳에서_볼_말은_넘김(text):
    assert talk.hear(text, ALIASES, 'hammer') is None


def test_이야기한_공구를_모르면_이름을_물음():
    assert talk.hear('그거 다시 줘', ALIASES) == talk.Reply(talk.ASK_NAME)


def test_마지막으로_이야기한_공구():
    heard = [('망치 줘', ''), ('고마워', '')]
    assert talk.recent(heard, ALIASES) == 'hammer'
    assert talk.recent(heard + [('', 'screwdriver')], ALIASES) == 'screwdriver'
    assert talk.recent(heard + [('망치 말고 렌치 줘', '')], ALIASES) == 'wrench'
    assert talk.recent(heard + [('몽키 줘', '')], ALIASES) == ''          # 어느 몽키인지 모르면 짐작하지 않는다


@pytest.mark.parametrize('text, action', [
    ('안돼 멈춰', 'stop'), ('멈추라고', 'stop'), ('멈춰 줄래?', 'stop'), ('일단 멈춰 봐', 'stop'), ('왜 안 멈춰', 'stop'), ('스탑', 'stop'), ('손 있어', 'stop'), ('뒤로 가', 'stop'),
    ('헬로 로키, 멈춰', 'stop'), ('망치 취소', 'cancel'),
    ('멈추지 마', ''), ('어떻게 멈춰?', ''), ('취소하지 마', ''), ('망치 줘', ''), ('취소한 거 다시 줘', '')])
def test_멈추는_말(text, action):
    assert stop_action(text) == action


def test_시동어_없이는_분명한_말만():
    assert all(map(halts, ('멈춰', '야 멈춰', '로봇 멈춰!', '스톱', '정지')))
    assert not any(map(halts, ('잠깐만', '안 돼', '됐어', '그만', '취소', '기다려', '멈추지 마', '아까 로봇이 멈춰서 다시 시작했다고 했잖아', '')))


def node(**more):
    db = Mock(tool_aliases=lambda: ALIASES, materials=lambda: {}, list_known=lambda: {'tools': ['hammer', 'wrench'], 'materials': []})
    n = Obj(_work=None, _dialog=None, _client=Mock(), _db=db, _judge_model='', _camera=Mock(), _executor_voice=Mock(),
            _notify=Mock(return_value=False), _publisher=Mock(), get_logger=Mock(), **more)
    n.decide = lambda *args: ListenNode.decide(n, *args)
    n.interpret = lambda text: ListenNode.interpret(n, text)
    return n


def say(n, *texts):
    for text in texts:
        n._notify.reset_mock()
        ListenNode.take_typed(n, text)
        if n._work:
            n._work[0].result(timeout=2)
        ListenNode.poll(n)
    return [(c.args[0].action, c.args[0].tool) for c in n._publisher.publish.call_args_list]


def test_그거_다시_줘는_응이라고_해야_감():
    n = node()
    assert say(n, '망치 줘') == [('deliver', 'hammer')]
    assert len(say(n, '그거 다시 줘')) == 1 and n._notify.call_args.args == ('ask', '망치 다시 드릴까요?')
    assert say(n, '응')[1:] == [('deliver', 'hammer')]
    assert len(say(n, '응')) == 2                                         # 한 번 답한 질문은 다시 쓰지 않는다


def test_걸까요에_줘라고_하면_걸지_않음():
    n = node()
    assert say(n, '렌치 다 썼어', '줘') == []
    assert say(n, '렌치 다 썼어', '아니') == []
    assert say(n, '렌치 다 썼어', '응 걸어 줘') == [('return', 'wrench')]


def test_늦은_대답은_쓰지_않음(monkeypatch):
    n = node()
    say(n, '렌치 다 썼어')
    now = time.monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: now + 30)
    assert say(n, '응') == []


def test_부른_뒤의_말은_조용히_버리지_않음():
    n = node()
    say(n, '멈추지 마')
    assert n._notify.call_args.args[0] == 'ask'


def test_지금_하는_일을_말함():
    n = node()
    say(n, '어디까지 했어?')
    assert '맡은 일이 없' in n._notify.call_args.args[1]
    ListenNode.watch(n, String(data='[tool_task] 이동 중 · 망치를 빼고 있어요.'))
    say(n, '어디까지 했어?')
    assert '망치를 빼고' in n._notify.call_args.args[1]


@pytest.mark.parametrize('text, state, sent', [('멈춰!', '이동 중', 1), ('잠깐만', '이동 중', 0), ('멈춰', '대기', 0), ('망치 줘', '이동 중', 0)])
def test_움직이는_동안만_시동어_없이_멈춤(text, state, sent):
    n = node(_button=Obj(generation=0), _stt_model='', _halted=None)
    n._client.audio.transcriptions.create.return_value.text = text
    ListenNode.watch(n, String(data=f'[tool_task] {state} · 글'))
    ListenNode.overhear(n, np.zeros(FRAME, np.int16))
    ListenNode.poll(n)
    ListenNode.poll(n)
    assert [c.args[0].action for c in n._publisher.publish.call_args_list] == ['stop'] * sent


def test_화면에서는_화면의_멈춤을_부름():
    n = node(_button=Obj(generation=0, stop=Mock()), _stt_model='', _halted=None)
    n._client.audio.transcriptions.create.return_value.text = '멈춰'
    ListenNode.watch(n, String(data='[tool_task] 이동 중 · 글'))
    ListenNode.overhear(n, np.zeros(FRAME, np.int16))
    n._button.stop.assert_called_once_with('멈춰')


def test_앞말을_바꾸는_동안에도_다음_말을_들음():
    heard, go = [], threading.Event()
    ear = StopEar(lambda audio: (heard.append(audio), go.wait(2)))
    loud, quiet = np.full(FRAME, 3000, np.int16), np.zeros(FRAME, np.int16)
    for frame in ([loud] * 6 + [quiet] * 6) * 3:
        ear.feed(frame, 200.0)
    time.sleep(0.1)
    assert len(heard) == 2                                                # 셋째는 밀려서 버린다
    go.set()
    ear.feed(loud, 200.0)
    for _ in range(6):
        ear.feed(quiet, 200.0)                                            # 짧은 소리는 말이 아니다
    time.sleep(0.1)
    assert len(heard) == 2


# Codex가 655문장에서 찾은 것 (2026-12-29)
@pytest.mark.parametrize('text, action', [
    ('나무 자를 거니까 잠깐 멈춰 있어', 'stop'), ('폼보드 자를 건데 일단 정지해', 'stop'), ('렌치 놓지 말고 멈춰 줘', 'stop'), ('움직이지 마세요', 'stop'), ('멈춰 있어 주세요', 'stop'),
    ('멈춰서는 안 돼', ''), ('팀장이 멈추라고 했어', ''), ('취소하지는 마', ''), ('취소 버튼이 어디 있어요?', '')])
def test_헷갈리는_멈춤(text, action):
    assert stop_action(text) == action


def test_시동어_없이_헷갈리는_말():
    assert all(map(halts, ('비상정지', '정지해 주세요', '렌치 놓지 말고 멈춰 줘', '멈추라고', '안 돼 멈춰')))
    assert not any(map(halts, ('영상이 자꾸 멈춰', '시계가 멈춰서 늦었어요', '팀장이 멈추라고 했어', '스톱워치 켜 줄래', '고스톱 치자')))


@pytest.mark.parametrize('text', ['망치 오른쪽으로 가줘', '망치 왼쪽에 가운데에 놔줘', '렌치가 좀 달라', '망치 좀 갖다…', '나 줘'])
def test_출발하면_안_되는_말(text):
    assert not parse(text, ALIASES).action


def test_멈춘_뒤에도_톱으로_알아듣지_않음():
    assert talk.recent([('망치 줘', ''), ('스톱', '')], {**ALIASES, '톱': {'saw'}}) == 'hammer'


@pytest.mark.parametrize('text', ['렌치 놓지 말고 스톱', '지금 멈춰 있어 주세요', '잠깐만 멈춰 있어', '움직이지 마, 멈춰!', '잡지 마, 멈춰!', '지금 정지해 주세요', '놓지 말고 정지해', '멈춰라', '멈춰 있어 주세요',
                                  '버튼 누르지 마, 멈춰!', '렌치 놓지 말고 바로 스톱', '놓지 말고 바로 정지해'])
def test_멈추라는_말로_끝나면_멈춤(text):
    assert stop_action(text) == 'stop' and halts(text)


@pytest.mark.parametrize('text', ['어떻게 하면 일단 멈춰?', '멈추라고 한 적 없어', '비상정지 버튼 어디야?', '지금 멈춰 있어?', '지금 멈춰 있어요?', '어떡하면 일단 멈춰?', '멈추라고 지시한 적 없어', '고스톱 치자'])
def test_멈추라는_말이_아님(text):
    assert not stop_action(text) and not halts(text)


def test_응이라고_되물으면_보내지_않음():
    n = node()
    assert say(n, '렌치 다 썼어', '응?', '그래요?', '응응?') == [] and n._notify.call_args.args[0] == 'ask'
    assert say(n, '응') == [('return', 'wrench')]


def test_시동어_없이_멈추면_묻던_것도_버림():
    n = node(_button=Obj(generation=0, stop=Mock()), _stt_model='', _halted=None)
    say(n, '렌치 다 썼어')
    n._client.audio.transcriptions.create.return_value.text = '멈춰'
    ListenNode.watch(n, String(data='[tool_task] 이동 중 · 글'))
    ListenNode.overhear(n, np.zeros(FRAME, np.int16))
    assert say(n, '응') == []


def test_작업이_끝난_뒤에_온_멈춤은_버림():
    n = node(_button=Obj(generation=0, stop=Mock()), _stt_model='', _halted=None)
    n._client.audio.transcriptions.create.return_value.text = '멈춰'
    ListenNode.watch(n, String(data='[tool_task] 완료 · 글'))
    ListenNode.overhear(n, np.zeros(FRAME, np.int16))
    n._button.stop.assert_not_called()


def test_말을_글로_바꾸는_동안에도_작업_상태를_받아_멈춤(monkeypatch):
    """글로 바꾸는 데 몇 초 걸려도 상태가 묵지 않아야 그 사이의 "멈춰"를 버리지 않는다."""
    import sys
    monkeypatch.setitem(sys.modules, 'openai', Obj(OpenAIError=ConnectionError))
    n = node(_button=Obj(generation=0, read=lambda: None), _stt_model='', _halted=None)
    seen, stopped = threading.Event(), threading.Event()
    ListenNode.watch(n, String(data='[tool_task] 이동 중 · 글'))
    n._doing = (*n._doing[:2], time.monotonic() - 5)                       # 마지막 소식이 5초 전이다

    def spin(**_):
        ListenNode.watch(n, String(data='[tool_task] 이동 중 · 글'))
        seen.set()
    n._executor_voice = Mock(spin_once=spin)
    n._publisher.publish.side_effect = lambda message: stopped.set()

    def change(**kw):
        if threading.current_thread() is ear:
            return Obj(text='멈춰')
        assert seen.wait(1)
        ear.start()
        early.append(stopped.wait(1))                                      # 앞말이 글로 바뀌기 전에 멈춘다
        return Obj(text='망치 줘')
    early = []
    ear = threading.Thread(target=ListenNode.overhear, args=(n, np.zeros(FRAME, np.int16)))
    n._client.audio.transcriptions.create.side_effect = change
    assert ListenNode.transcribe(n, np.zeros(FRAME, np.int16)) is None      # 멈추기 전에 한 말은 버린다
    assert early == [True]
    assert [c.args[0].action for c in n._publisher.publish.call_args_list] == ['stop']


@pytest.mark.parametrize('first, answer, want', [
    ('몽키 줘', '파란거', ('deliver', BLUE)), ('몽키 줘', '파란 거 줘', ('deliver', BLUE)), ('몽키 줘', '검은색이요', ('deliver', BLACK)),
    ('몽키 왼쪽에 줘', '까만 걸로', ('deliver_left', BLACK)), ('몽키 줘', '망치 줘', ('deliver', 'hammer'))])
def test_어느_것인지_색으로_대답(first, answer, want):
    n = Obj(_db=Obj(tool_aliases=lambda: ALIASES), _judge_model='')
    result, dialog = ListenNode.decide(n, first, None, time.monotonic() + 5)
    assert '중 어느 것' in result.ask
    assert ListenNode.decide(n, answer, dialog, time.monotonic() + 5)[0][:2] == want


def test_색만으로는_바로_가져오지_않음():
    from gt_voice.command import by_color
    assert by_color('파란 거', {BLACK, BLUE}) == BLUE
    assert not by_color('파란 거 말고', {BLACK, BLUE}) and not by_color('파란 거', {'hammer'}) and not by_color('아무거나', {BLACK, BLUE})


def test_부르기만_하면_말하라고_함():
    said = Mock()
    n = Obj(_notify=said, _dialog=None, _work=None, generation=1)
    ListenNode.interpret(n, '')
    assert said.call_args.args == ('ask', '네, 말씀하세요.') and n._work is None
