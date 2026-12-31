"""코드와 파일에 흩어져 있던 원래 공구 12개의 값을 MongoDB로 옮긴다(docs/tool_db.md). 로봇은 움직이지 않는다.

이미 MongoDB에 있는 공구는 고친 값이든 지움 표시든 건드리지 않으므로 여러 번 불러도 된다.
재지 않은 값은 넣지 않는다. Neo4j에는 쓰지 않는다."""
from contextlib import contextmanager
import os

from gt_control.common import photo_eyes
from gt_control.rack import board_give, hang
from gt_task import places, stores
from gt_vision.grasp_view import HEADED, HEIGHTS, LENGTHS
from gt_voice import tool_repo, tools

SCENE = os.path.dirname(hang.SIZES)
KIND = {"long_nose": "pliers", **{name: kind for name, (kind, *_) in photo_eyes.LOOKS.items()}}      # 이름과 분류가 다른 공구. db/tools.cypher와 같다


def documents():
    """{공구: 문서}. 지금 코드와 파일에 있는 값 그대로"""
    sizes, _ = hang.written(SCENE)
    table, _ = stores.written(SCENE)
    out = {}
    for name, ko in tools.BUILT_IN.items():
        doc = {"id": name, "schema_version": tool_repo.SCHEMA, "ko": ko, "kind": KIND.get(name, name), "store": table[name]["how"], "source": "seed"}
        for key, values, at in (("hang", sizes, name), ("hang_small", sizes, name + "_small"), ("length_mm", LENGTHS, name), ("height_mm", HEIGHTS, name)):
            if at in values:
                doc[key] = values[at]
        if name in LENGTHS:
            doc["headed"] = name in HEADED
        if name in photo_eyes.LOOKS:
            _, color, vivid = photo_eyes.LOOKS[name]
            doc["look"] = {"color": color, "vivid": vivid}
        if doc["store"] == "hook":
            doc["give"] = "handle" if name in board_give.HANDLE_UP else "head"
        out[name] = doc
    return out


def missing(repo):
    """MongoDB에 아직 없는 문서들. 지움 표시가 있으면 있는 것으로 본다."""
    there = repo.docs()
    return {name: doc for name, doc in documents().items() if name not in there}


def seed(repo):
    """없는 것만 넣고 넣은 이름을 돌려준다. MongoDB에 닿지 않으면 RepoError이고, 다시 부르면 남은 것부터 넣는다."""
    for change in repo.changes(state="started"):             # 전에 넣다가 끊긴 것. 끝맺지 않으면 그 공구를 다시 넣을 수 없다
        if change["action"] == "seed":
            repo.finish(change["_id"], "done" if repo.doc(change["tool"]) else "cancelled")
    done = []
    for name, doc in missing(repo).items():
        if repo.doc(name) is not None:                       # 그사이 다른 노트북이 넣었다
            continue
        change = repo.begin(name, "seed", None, doc)
        repo.put(name, doc)
        repo.finish(change, "done")
        done.append(name)
    return done


# 비교 ----------------------------------------------------------------------
@contextmanager
def _reading(items):
    """프로그램이 읽는 공구 문서를 잠시 items로 바꾼다. 다른 스레드가 없는 명령에서만 쓴다."""
    real = tool_repo.snapshot
    tool_repo.snapshot = lambda: tool_repo.Snapshot(items, "file", "")
    try:
        yield
    finally:
        tool_repo.snapshot = real


def _values(items):
    """{(무엇, 공구): 프로그램이 실제로 쓰게 될 값}"""
    with _reading(items):
        board = places.Board(SCENE)
        names = tools._names()
        every = {*tools.BUILT_IN, *names}
        table = stores.load(SCENE)
        return {**{("한국어 이름", t): ko for t, ko in names.items()},
                **{("걸기 치수", t): v for t, v in board.sizes.items()},
                **{("걸 수 있는 후크", t): board.choices(t) for t in every},
                **{("알아보는 색", t): v for t, v in photo_eyes.looks().items()},
                **{("손잡이 쪽을 거는지", t): board_give.handle_up(t) for t in every},
                **{("정리 방식", t): v for t, v in table.items()}}


def compare(repo):
    """옮기기 전(파일)과 옮긴 뒤(MongoDB)가 다른 점의 문장들. 아직 안 넣은 공구는 넣었다고 보므로 seed 전에도 부를 수 있다."""
    before, after = _values({}), _values({**documents(), **repo.docs()})
    return [f"{tool} {what}: {before.get((what, tool), '없음')} → {after.get((what, tool), '없음')}"
            for what, tool in dict.fromkeys([*before, *after]) if before.get((what, tool)) != after.get((what, tool))]
