import threading
from types import SimpleNamespace
from unittest.mock import Mock

from gt_voice import listen_node


def test_뒤에서_이름을_따라가고_닫으면_끝난다(monkeypatch):
    done, count = threading.Event(), []

    def refresh():
        count.append(1)
        if len(count) == 1:
            raise RuntimeError("한 번 실패해도 계속한다")
        done.set()
    monkeypatch.setattr(listen_node, 'RENEW', 0.01)
    monkeypatch.setattr(listen_node.tools, 'refresh', refresh)
    node = SimpleNamespace(_closed=done, get_logger=Mock())
    worker = threading.Thread(target=listen_node.ListenNode.keep_names, args=(node,), daemon=True)
    worker.start()
    worker.join(5)
    assert len(count) == 2 and not worker.is_alive()
