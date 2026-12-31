"""공구 이름과 한국어 이름. 다른 패키지도 여기서 가져간다. db/tools.cypher의 ko와 같아야 한다.

공구 문서는 MongoDB에 있고 읽기는 tool_repo가 한다(docs/tool_db.md). NAMES는 원래 있던 공구(BUILT_IN)에
새로 등록한 공구를 더하고 지운 공구를 뺀 것이다. refresh()를 부르면 다시 읽어 NAMES와, NAMES로 만든 표(Table)를 함께 바꾼다.
로봇이 움직이는 동안에는 부르지 않는다."""
from collections.abc import Mapping
import threading

from gt_voice import tool_repo


class Table(Mapping):
    """dict처럼 읽는 표. refresh가 새 dict로 한 번에 바꾸므로, 다른 스레드가 훑는 중이어도 깨지지 않는다."""

    def __init__(self, make):
        self._make, self._now = make, make()
        _tables.append(self)

    def __getitem__(self, key):
        return self._now[key]

    def __iter__(self):
        return iter(self._now)

    def __len__(self):
        return len(self._now)

    def __repr__(self):
        return repr(self._now)

    def keys(self):
        return self._now.keys()

    def values(self):
        return self._now.values()

    def items(self):
        return self._now.items()


_tables, _changing = [], threading.Lock()                     # 만든 차례대로 다시 만든다. 뒤의 표가 앞의 표를 쓴다


def _items(folder=None):
    return tool_repo.files(folder) if folder else tool_repo.snapshot().items


def removed(folder=None, items=None):
    """지운 공구 이름들. tool_store.remove가 지움 표시만 남긴 문서"""
    items = _items(folder) if items is None else items
    return {name for name, item in items.items() if item.get('removed') is True}


def registered(folder=None, items=None):
    """{이름: 공구 문서}. 한국어 이름(ko)이 있는 것만. 걸기 치수(hang)는 없을 수 있다."""
    items = _items(folder) if items is None else items
    return {name: item for name, item in items.items() if item.get('removed') is not True and item.get('ko')}


def known(folder=None):
    """(지운 공구, 등록한 공구). 한 번만 읽는다"""
    items = _items(folder)
    return removed(items=items), registered(items=items)


BUILT_IN = {
    'hammer': '망치',
    'screwdriver': '드라이버',
    'wrench': '렌치',
    'monkey_wrench': '검은 몽키',
    'monkey_wrench_blue': '파란 몽키',
    'pliers': '플라이어',
    'long_nose': '롱노즈',
    'cutter': '커터칼',
    'saw': '톱',
    'file': '쇠줄',
    'ruler': '쇠자',
    'square': '직각자',
}


def _names():
    gone, new = known()
    names = {**BUILT_IN, **{name: item['ko'] for name, item in new.items()}}
    return {name: ko for name, ko in names.items() if name not in gone}


NAMES = Table(_names)


def refresh(force=False):
    """공구를 다시 읽는다. 이름이 달라졌으면 표를 새로 만들고 True를 돌려준다."""
    tool_repo.refresh(force)
    with _changing:
        old = dict(NAMES)
        for table in _tables:
            new = table._make()
            if new != table._now:
                table._now = new
        return dict(NAMES) != old
