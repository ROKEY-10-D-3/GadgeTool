import pytest

from gt_bringup.camera_share import BEST, WORST, Budget


def play(fps, mbps, viewers, full, seconds=20, camera=30):
    """화질 80에서 full 바이트인 화면을 30fps로 넣는다. 뒤쪽 절반의 (fps, Mbps, 화질)"""
    budget, sent = Budget(fps, mbps), []
    for i in range(seconds * camera):
        now = 100 + i / camera
        if budget.due(now):
            size = int(full * budget.quality / BEST)
            if budget.allow(size, viewers, now) and i >= seconds * camera / 2:
                sent.append(size * viewers)
    return len(sent) / (seconds / 2), sum(sent) * 8e-6 / (seconds / 2), budget.quality


def test_여유가_있으면_화질과_프레임을_모두_유지():
    fps, mbps, quality = play(15, 30, 1, 150_000)
    assert fps == pytest.approx(15, abs=0.5) and quality == BEST and mbps < 30


@pytest.mark.parametrize("viewers", [1, 2, 3])
def test_상한을_넘지_않고_프레임은_유지(viewers):
    fps, mbps, quality = play(15, 30, viewers, 280_000)
    assert mbps <= 30.5 and fps >= 13.5 and quality >= WORST


def test_화질을_다_낮춰도_넘치면_프레임을_거름():
    fps, mbps, quality = play(15, 5, 3, 300_000)
    assert mbps <= 5.1 and quality == WORST and 0 < fps < 15


def test_카메라_주기와_나누어떨어지지_않는_fps():
    assert play(12, 100, 1, 1000)[0] == pytest.approx(12, abs=1)
