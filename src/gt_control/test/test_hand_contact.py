import pytest

from gt_control.hand_contact import Contact, Hand


def hand(t, wrapped=True):
    return Hand(True, not wrapped, wrapped, (350, 155, 190 if wrapped else 150), t)


def force(z):
    return (0, 0, z, 0, 0, 0)


@pytest.fixture
def contact():
    c = Contact(weight=2, stopped=0)
    for t, z in [(0.1, -2), (0.2, -2.01), (0.3, -1.99)]:
        assert c.update(t, force(z), hand(t, False))[0] == "기다림"
    return c


def test_말이_끝난_뒤_새_힘과_영상을_보고_놓는다(contact):
    for t in (4.5, 4.6, 4.7, 4.79):
        assert contact.update(t, force(-t / 10), hand(t))[0] == "기다림"
    # 집게 쪽으로 0.5mm 움직여도 옆 여유가 10mm 남는다.
    h = hand(4.8)._replace(center=(350, 154.5, 190))
    assert contact.update(4.8, force(-0.4), h) == ("말하기", "놓겠습니다")
    # 말하는 동안 수령 기한(5초)을 넘긴다.
    for t in (4.9, 5.0, 5.1):
        assert contact.update(t, force(-t / 10), hand(t))[0] == "기다림"
    contact.spoken(5.1)
    assert contact.update(5.15, force(-0.4), hand(5.1))[0] == "기다림"
    assert contact.update(5.2, force(-0.4), hand(5.2))[0] == "기다림"
    assert contact.update(5.25, force(-0.3), hand(5.25))[0] == "놓기"


@pytest.fixture
def saying(contact):
    for t in (0.4, 0.5, 0.6):
        contact.update(t, force(-t / 2), hand(t))
    assert contact.update(0.7, force(-0.4), hand(0.7))[0] == "말하기"
    return contact


@pytest.mark.parametrize("when", ["말하는 중", "말한 뒤", "다시 받친 뒤"])
def test_말할_때_받침이_끊기면_다시_센다(saying, when):
    if when == "말한 뒤":
        saying.spoken(0.75)
    assert saying.update(0.8, force(-2), hand(0.8))[0] == "기다림"
    if when == "말하는 중":
        saying.spoken(0.85)
    for t in (0.9, 1.0, 1.1):
        assert saying.update(t, force(-t / 3), hand(t))[0] == "기다림"
    if when == "다시 받친 뒤":
        assert saying.update(1.2, force(-0.5), hand(1.2))[0] == "기다림"
        saying.spoken(1.25)
        assert saying.update(1.3, force(-0.4), hand(1.3))[0] == "말하기"
        saying.spoken(1.35)
        assert saying.update(1.4, force(-0.3), hand(1.4))[0] == "놓기"
    else:
        assert saying.update(1.2, force(-0.5), hand(1.2))[0] == "말하기"


@pytest.mark.parametrize("finished", [True, False])
def test_받침이_끊겨도_말하는_동안은_수령_시간에서_뺀다(contact, finished):
    for t in (4.5, 4.6, 4.7):
        contact.update(t, force(-t / 10), hand(t))
    assert contact.update(4.8, force(-0.4), hand(4.8))[0] == "말하기"
    for t in (4.9, 5.0, 5.1):
        assert contact.update(t, force(-2), hand(t))[0] == "기다림"
    if finished:
        contact.spoken(5.3)
        assert contact.update(5.4, force(-0.3), hand(5.4))[0] == "기다림"
        assert contact.update(5.5, force(-0.4), hand(5.5)) == ("멈춤", "수령 시간 초과")
    else:
        assert contact.update(7.8, force(-0.3), hand(7.8)) == ("멈춤", "말하기 시간 초과")


@pytest.mark.parametrize("spoken_first", [True, False])
def test_말하기_3초에_호출_순서와_무관하게_멈춘다(saying, spoken_first):
    if spoken_first:
        saying.spoken(3.7)
    assert saying.update(3.7, force(-0.3), hand(3.7)) == ("멈춤", "말하기 시간 초과")


def test_힘과_영상_간격이_정확히_0_2초면_놓는다(saying):
    saying.spoken(0.75)
    assert saying.update(0.9, force(-0.3), hand(0.9))[0] == "놓기"


def test_힘과_영상이_겹친_시간만_센다(contact):
    frame = hand(0.59)
    for t, now in [(0.4, 0.59), (0.5, 0.6), (0.6, 0.61), (0.7, 0.7)]:
        assert contact.update(t, force(-t / 2), frame, now=now)[0] == "기다림"
    for t in (0.75, 0.9):
        assert contact.update(t, force(-t / 2), hand(t - 0.05))[0] == "기다림"
    assert contact.update(0.95, force(-0.4), hand(0.9))[0] == "말하기"


def test_편_손보다_새로운_영상부터_다시_센다(contact):
    for t in (0.4, 0.5):
        contact.update(t, force(-t / 2), hand(t))
    for t, h in [(0.6, hand(0.6, False)), (0.65, hand(0.55)), (0.7, hand(0.6)),
                 (0.75, hand(0.75)), (0.85, hand(0.85)), (0.9, hand(0.8, False)),
                 (0.95, hand(0.95)), (1.0, hand(1.0))]:
        assert contact.update(t, force(-t / 2), h)[0] == "기다림"
    assert contact.update(1.05, force(-0.4), hand(1.05))[0] == "말하기"


@pytest.mark.parametrize("center", [(376, 155, 190), (350, 155, 206), (350, 155, 174)])
def test_손이_흔들리면_기다렸다_다시_센다(contact, center):
    for t in (0.4, 0.5, 0.6):
        contact.update(t, force(-t / 2), hand(t))
    assert contact.update(0.7, force(-0.4), hand(0.7)._replace(center=center))[0] == "기다림"
    for t in (0.8, 0.9, 1.0, 1.1):
        h = hand(t)._replace(center=(370, 170, 205))
        assert contact.update(t, force(-t / 3), h)[0] == ("기다림" if t < 1.1 else "말하기")


def test_손잡이_높이까지_올려야_받친_시간을_센다(contact):
    for t in (0.4, 0.5, 0.6):
        low = hand(t)._replace(center=(350, 155, 150))
        assert contact.update(t, force(-t / 2), low)[0] == "기다림"
    assert contact.update(0.7, force(-0.4), hand(0.7))[0] == "기다림"


def test_스치거나_펴고_받치면_놓지_않는다(contact):
    for t, z in [(0.4, -0.3), (0.5, -2), (0.6, -0.4), (0.7, -0.3)]:
        assert contact.update(t, force(z), hand(t))[0] == "기다림"
    for t in (0.8, 0.9, 1.0, 1.1, 1.2):
        assert contact.update(t, force(-0.4 + t / 10), hand(t, False))[0] == "기다림"


def test_같은_힘_반복은_기준과_받친_시간에_세지_않는다(contact):
    c = Contact(weight=2, stopped=0)
    for t in (0.1, 0.2, 0.3, 0.4):
        c.update(t, force(-2), hand(t, False))
    assert c.update(0.5, force(-0.4), hand(0.5))[0] == "멈춤"
    for t in (0.4, 0.5, 0.6, 0.7):
        assert contact.update(t, force(-0.3), hand(t))[0] == "기다림"
    assert contact.update(0.8, force(-0.4), hand(0.8))[0] == "기다림"


def test_같은_힘도_시각은_기억하고_지난_표본은_무시한다(contact):
    for t in (0.4, 0.5):
        assert contact.update(t, force(-0.4), hand(t))[0] == "기다림"
    for t in (0.45, 0.5):
        assert contact.update(t, force(-2), hand(t))[0] == "기다림"
    for t in (0.6, 0.7):
        assert contact.update(t, force(-t / 2), hand(t))[0] == "기다림"
    assert contact.update(0.8, force(-0.4), hand(0.8))[0] == "말하기"


@pytest.mark.parametrize("t, f, change, why", [
    (0.7, (0.8, 0.8, -0.4, 0, 0, 0), {}, "옆 힘"),
    (0.7, (0, 0, -0.4, 0, 0.5, 0), {}, "회전력"),
    (0.7, force(6), {}, "충격"),
    (0.7, force(-0.4), dict(visible=False), "보이지"),
    (0.9, force(-0.4), dict(stamp=0.6), "영상"),
    (0.7, force(-0.4), dict(center=(350, 150, 190)), "옆 여유"),
    (0.7, force(-0.4), dict(center=(350, 155, 50)), "아래로"),
    (5.0, force(-0.4), {}, "시간 초과"),
])
def test_힘이나_손_이상과_시간_초과에_멈춘다(contact, t, f, change, why):
    for s in (0.4, 0.5, 0.6):
        contact.update(s, force(-s / 2), hand(s))
    action, reason = contact.update(t, f, hand(t)._replace(**change))
    assert action == "멈춤" and why in reason
    assert contact.update(t + 0.1, force(-0.3), hand(t + 0.1))[0] == "멈춤"
