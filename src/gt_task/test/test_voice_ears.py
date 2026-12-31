from types import SimpleNamespace

from gt_task.ruler_task import SETTLE, TopicEars


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def make():
    clock = Clock()
    return TopicEars(SimpleNamespace(create_subscription=lambda *a: None), clock), clock


def send(ears, action):
    ears.put(SimpleNamespace(action=action, tool=''))


def test_팔이_움직이는_동안_온_명령은_버림():
    ears, _ = make()
    send(ears, 'hold')
    ears.open('idle')
    assert ears.take() is None


def test_기다린_직후의_고정은_버리고_그_뒤는_받음():
    ears, clock = make()
    ears.open('idle')
    send(ears, 'hold')
    assert ears.take() is None
    clock.now += SETTLE
    send(ears, 'hold')
    assert ears.take() == 'hold' and ears.take() is None


def test_놓기는_바로_받고_뒤에_온_고정에_묻히지_않음():
    ears, _ = make()
    ears.open('holding')
    send(ears, 'release')
    send(ears, 'hold')
    assert ears.take() == 'release'


def test_공구_전달은_무시():
    ears, clock = make()
    ears.open('idle')
    clock.now += SETTLE
    send(ears, 'deliver')
    assert ears.take() is None


def test_상태가_바뀌면_앞의_명령을_버림():
    ears, _ = make()
    ears.open('holding')
    send(ears, 'release')
    ears.close()
    ears.open('idle')
    assert ears.take() is None


def test_고정_직후_멈추면_새_고정만_받음():
    for action in ('stop', 'cancel'):
        ears, clock = make()
        ears.open('idle')
        clock.now += SETTLE
        send(ears, 'hold')
        send(ears, action)
        assert ears.take() != 'hold'
        send(ears, 'hold')
        assert ears.take() == 'hold'
