"""공구마다 정한 정리 방식과, 말한 후크 번호를 실제로 걸 자리로 바꾸는 규칙(docs/places.md). 로봇은 움직이지 않는다.

방식과 처음 자리는 docs/scene/stores.json에 있다. 등록한 공구의 방식은 MongoDB의 store가 먼저다. DB에 정한 자리(HOME)가 있으면 그것이 먼저다."""
import json
import os
import re

from gt_control.rack import hang
from gt_task.places import EMPTY, FULL, SCENE, PlaceError, named
from gt_task.rack_words import told
from gt_voice.tools import known

HOW = {"hook": ("거는", "걸어 두는", "걸어"), "holder": ("꽂는", "꽂이에 꽂아 두는", "꽂아"), "desk": ("책상에 놓는", "책상에 놓아 두는", "놓아")}


def load(folder=SCENE):
    """{공구: {"how", "spots"}}. 연습용으로 stores.json을 따로 둔 폴더는 그 파일만 본다."""
    table, path = written(folder)
    if path and os.path.realpath(path) == os.path.join(os.path.dirname(hang.SIZES), "stores.json"):
        gone, new = known()
        table = {t: v for t, v in table.items() if t not in gone}
        table |= {t: {**table.get(t, {}), "how": item["store"]} for t, item in new.items() if item.get("store") in HOW}
    return table


def written(folder):
    for where in (folder, SCENE):                                # 시험용과 옛 배치 폴더에는 없다
        path = os.path.join(str(where), "stores.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f), path
    return {}, None


def table(board):
    """화면의 Board(places)와 정리의 Board(board_cycle)는 폴더를 다른 이름으로 둔다."""
    return load(getattr(board, "folder", None) or board.scene)


def how(board, tool):
    return table(board).get(tool, {}).get("how", "hook")


def spots(board, tool):
    """처음 걸어 볼 후크들. 후크를 옮겨 없어진 자리는 뺀다."""
    return [s for s in table(board).get(tool, {}).get("spots", []) if set(s) <= set(board.hooks)]


def stands(folder, tool):
    """로봇이 꽂이에 꽂고 뽑는 공구인지. 꽂이가 없는 작업장이거나 정해진 칸이 없는 공구(커터칼)면 False"""
    if load(folder).get(tool, {}).get("how") != "holder":
        return False
    from gt_task import stand                                    # 로봇 동작까지 불러와 무겁다
    return tool in stand.PLACE and stand.slots(folder) is not None


def upright(board, tool):
    return stands(getattr(board, "folder", None) or board.scene, tool)


def refusal(board, tool):
    """로봇이 정리하지 못하는 공구면 할 말, 할 수 있으면 빈 문자열"""
    way = how(board, tool)
    if upright(board, tool):
        return ""
    if way == "hook" and board.sizes.get(tool, {}).get("way") in ("head", "hole"):
        return ""
    _, keep, put = HOW[way]
    return f"{named(tool, '은는')} {keep} 공구인데 제가 아직 못 해요. 직접 {put} 주세요."


def said(text):
    """말한 정리 방식. "정리해"처럼 방식이 없으면 빈 문자열"""
    whole = re.sub(r"[\W_]", "", text)
    if re.search("꽂아|꼽아|끼워", whole):
        return "holder"
    return "hook" if re.search("걸어|걸쳐", whole) else ""


def words(tool, nos, asked="", way="hook", new=False):
    """어디에 어떻게 걸지 알리는 말. 묻지 않는다. 말한 방식이 다르면 정한 방식을 함께 말한다."""
    why = f" {HOW[way][0]} 공구라" if asked and asked != way else ""
    if way == "holder":                                          # 칸은 공구마다 정해져 있어 후크 번호를 쓰지 않는다
        return f"{named(tool, '은는')}{why} 꽂이에 꽂아둘게요."
    why += " 정한 자리가 없어서 비어 있는" if new else ""
    return f"{named(tool, '은는')}{why} {told(nos) + '에 ' if nos else ''}{'걸칠게요' if len(nos) == 2 else '걸어둘게요'}."


def taken(state, ids):
    """이 후크들에 있는 다른 것. (번호, 공구나 빈 문자열)의 목록"""
    out = []
    for h in state["hooks"]:
        if h["id"] in ids:
            out += [(h["no"], t["tool"]) for t in h["tools"]] or ([(h["no"], "")] if h["state"] == FULL else [])
    return out


def free(state, board, tool):
    """비었다고 확인했고 다른 공구의 자리가 아닌 곳. 표에 적은 자리부터"""
    empty = {h["id"] for h in state["hooks"] if h["state"] == EMPTY and not h["tools"]}
    empty -= {i for t, ids in state["homes"].items() if t != tool for i in ids}
    return [ids for ids in [*spots(board, tool), *(c[0] for c in board.choices(tool))] if set(ids) <= empty]


def widen(state, board, tool, nos):
    """말한 번호들을 걸 후크들로. 두 곳에 걸치는 공구에 번호를 하나만 말했으면 걸칠 수 있는 옆 후크를 붙인다."""
    by = {h["no"]: h["id"] for h in state["hooks"]}
    lost = [n for n in nos if n not in by]
    if lost:
        raise PlaceError(f"{lost[0]}번 후크는 없어요.")
    ids = [by[n] for n in nos]
    if board.sizes.get(tool, {}).get("way") == "head" and len(ids) == 1:
        k = board.order.index(ids[0])
        pairs = [board.order[a:a + 2] for a in (k - 1, k) if 0 <= a < len(board.order) - 1]
        pairs = [p for p in pairs if board.fit(tool, p)[0]]
        if not pairs:
            raise PlaceError(f"{nos[0]}번은 옆에 {named(tool, '을를')} 걸칠 후크가 없어요.{other(state, board, tool)}")
        return min(pairs, key=lambda p: (bool(taken(state, p)), -board.fit(tool, p)[1]))
    ok, _, _, why = board.fit(tool, ids)
    if not ok:
        raise PlaceError(f"{named(tool, '은는')} {told(nos)}에 걸 수 없어요. {why}.{other(state, board, tool)}")
    return sorted(ids, key=board.order.index)


def numbers(state, ids):
    return sorted(h["no"] for h in state["hooks"] if h["id"] in ids)


def other(state, board, tool):
    rooms = free(state, board, tool)
    return f" {told(numbers(state, rooms[0]))}은 비어 있어요." if rooms else ""


def place(state, board, tool, nos):
    """widen한 자리가 기록에서 비었을 때만 돌려준다."""
    ids = widen(state, board, tool, nos)
    for n, there in taken(state, ids):
        if there == tool:
            raise PlaceError(f"{named(tool, '은는')} 이미 {n}번에 걸려 있어요.")
        thing = named(there, "이가") if there else "모르는 물건이"
        raise PlaceError(f"{n}번에 {thing} 있어서 {told(numbers(state, ids))}에 못 걸어요.{other(state, board, tool)}")
    return ids
