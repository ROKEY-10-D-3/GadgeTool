"""스캔이나 걸이판 사진 한 장(overview 폴더)과 다른 후크만 하나씩 확인한다. python3 -m gt_task.hook_update 폴더 [--picture 후크.png]"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import cv2

from gt_control.rack.hook_find import compare, load, name, picture
from gt_task.places import FULL, SCENE, PlaceError, hook_id, revision

HOOKS = Path(SCENE) / "hooks.json"
KINDS = {"bent": "휜 것", "straight": "곧은 것"}
YES = ("예", "네", "y", "yes")


def changes(found, known):
    """[(전, 후)]. 자리는 (행, (왼쪽 열, 오른쪽 열)), 없으면 None. 한 칸 차이는 먼저 이동인지 묻는다."""
    _, new, missing = compare(found, known)
    questions = []
    for spot in new:
        r, cols = spot
        old = next((p for p in missing if abs(p[0] - r) + abs(p[1][0] - cols[0]) == 1), None)
        if old:
            missing.remove(old)
        questions.append((old, spot))
    return questions + [(old, None) for old in missing]


def apply(known, answers):
    """[(전, 후, 답)]에서 move, remove, bent, straight만 반영한다. 이동하면 종류는 그대로 둔다."""
    hooks = {(h["row"], tuple(h["cols"])): h for h in known}
    for old, new, answer in answers:
        if old:
            old = (old[0], tuple(old[1]))
        if new:
            new = (new[0], tuple(new[1]))
        if old and new and answer == "move":
            hooks[old] = dict(hooks[old], row=new[0], cols=list(new[1]))
        elif old and not new and answer == "remove":
            del hooks[old]
        elif not old and new and answer in KINDS:
            hooks[new] = {"row": new[0], "cols": list(new[1]), "type": answer}
    used = set()
    for h in hooks.values():
        for c in h["cols"]:
            if (h["row"], c) in used:
                raise ValueError(f"{name(h['row'], h['cols'])}에 다른 후크와 겹치는 구멍이 있습니다.")
            used.add((h["row"], c))
    return list(hooks.values())


def plan(board, state, items):
    """화면에서 받은 최종 목록을 검사한다. id는 옮기기 전 자리, 새 후크는 None이다."""
    if not isinstance(items, list) or len(items) > 99:
        raise PlaceError("후크는 99개까지입니다.")
    holes = {(h["row"], h["col"]) for h in board.grid}
    used, dest, rows = set(), {}, []
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            raise PlaceError("후크를 확인해 주세요.")
        src, row, cols, kind = (item.get(k) for k in ("id", "row", "cols", "kind"))
        if (type(row) is not int or not isinstance(cols, list) or len(cols) != 2
                or any(type(c) is not int or (row, c) not in holes for c in cols) or cols[1] != cols[0] + 1):
            raise PlaceError("같은 행의 이웃한 구멍 두 개를 골라 주세요.")
        if not isinstance(kind, str) or kind not in KINDS:
            raise PlaceError("후크 종류를 골라 주세요.")
        if any((row, c) in used for c in cols):
            raise PlaceError("다른 후크와 구멍이 겹쳐요.")
        used.update((row, c) for c in cols)
        if src is not None:
            if not isinstance(src, str) or src not in board.hooks or src in dest:
                raise PlaceError("원래 후크를 확인해 주세요.")
            dest[src] = hook_id(row, cols)
        rows.append({"row": row, "cols": cols, "type": kind})

    if {h["id"] for h in state["hooks"]} != set(board.hooks):
        raise PlaceError("DB와 파일의 후크가 달라요. 먼저 걸이판을 확인해 주세요.")
    numbers = {}
    for h in state["hooks"]:
        src = h["id"]
        if dest.get(src) != src and (h["tools"] or h["state"] == FULL):
            raise PlaceError(f"{h['no']}번의 공구를 먼저 치우고 걸림 기록을 고쳐 주세요.")
        if src in dest:
            numbers[dest[src]] = h["no"]
    moves = [{"src": i, "dest": j} for i, j in dest.items() if i != j]
    # 새로 쓰는 구멍에 비활성 후크가 남아 있어도 옛 자리가 되살아나지 않게 한다.
    clear = {hook_id(h["row"], h["cols"]) for h in rows} - {i for i in dest if dest[i] == i}
    clear.update(m["src"] for m in moves)
    return rows, {"numbers": numbers, "moves": moves, "clear": sorted(clear)}


def save(path, hooks, version=None):
    """hooks 배열만 바꾼다. 날짜를 붙인 원본 경로를 돌려준다."""
    path = Path(path)
    original = path.read_bytes()

    def check():
        if version is not None and revision(path.parent) != version:
            raise PlaceError("확인하는 동안 파일이 바뀌었어요. 새 걸이판을 확인해 주세요.")

    check()
    text = original.decode()
    data = json.loads(text)
    if data["hooks"] == hooks:
        return None
    start = re.search(r'"hooks"\s*:\s*\[', text).end() - 1
    _, end = json.JSONDecoder().raw_decode(text, start)
    rows = [json.dumps(h, ensure_ascii=False) for h in hooks]
    block = "[\n  " + ",\n  ".join(rows) + "\n ]" if rows else "[]"
    updated = text[:start] + block + text[end:]
    if json.loads(updated) != dict(data, hooks=hooks):
        raise ValueError("hooks 배열을 확인해 주세요.")
    backup = path.with_name(path.name + datetime.now().strftime(".%Y%m%d_%H%M%S_%f.bak"))
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(updated.encode())
            f.flush()
            os.fsync(f.fileno())
            tmp.chmod(path.stat().st_mode)
            with backup.open("xb") as copy:
                copy.write(original)
                copy.flush()
                os.fsync(copy.fileno())
            check()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return backup


def follow(places, folder=SCENE):
    """사람이 웹에서 저장한 후크 목록이 이 컴퓨터의 파일과 다르면 파일을 맞춘다. 바꿨으면 True. 저장한 적이 없거나 DB가 달라졌으면 그대로 둔다."""
    path = Path(folder) / "hooks.json"
    want = places.chosen_hooks()
    if want is None:
        return False
    known = {(h["row"], tuple(h["cols"])): h for h in json.loads(path.read_text())["hooks"]}
    if {k: h["type"] for k, h in known.items()} == {(h["row"], tuple(h["cols"])): h["type"] for h in want}:
        return False
    # 사람이 맞춘 값(nudge)은 자리와 종류가 그대로인 후크에만 남긴다
    rows = [known[k] if (k := (h["row"], tuple(h["cols"]))) in known and known[k]["type"] == h["type"] else h for h in want]
    return save(path, rows) is not None


def seen(board, state, look):
    """사진에서 본 후크로 만든 (plan에 줄 목록, 뺀 id들, 새 id들). 같으면 None. 한 칸 옆에 새로 보이면 옮긴 것으로 본다."""
    spot = lambda i: tuple(int(n) for n in re.findall(r"\d+", i))
    gone, new = [i for i in look["gone"] if i in board.hooks], [i for i in look["new"] if i not in board.hooks]
    if not gone and not new:
        return None
    if {h["id"] for h in state["hooks"]} != set(board.hooks):
        raise PlaceError("DB와 파일의 후크가 달라요. 먼저 걸이판을 확인해 주세요.")
    moved = {}
    for i in new:
        r, c, _ = spot(i)
        old = next((g for g in gone if g not in moved and spot(g)[0] == r and abs(spot(g)[1] - c) == 1), None)
        if old:
            moved[old] = i
    items = []
    for i in board.order:
        if i in gone and i not in moved:
            continue
        r, *cols = spot(moved.get(i, i))
        items.append({"id": i, "row": r, "cols": cols, "kind": board.hooks[i]["kind"]})
    for i in new:
        if i not in moved.values():
            r, *cols = spot(i)
            items.append({"id": None, "row": r, "cols": cols, "kind": "bent"})
    return sorted(items, key=lambda h: (h["row"], h["cols"][0])), gone, new


def read(question):
    reply = input(question + " ").strip().lower()
    if reply in ("그만", "취소", "q"):
        raise KeyboardInterrupt
    return reply


def ask(old, new):
    if old and new:
        reply = read(f"{name(*old)}에서 {name(*new)}로 한 칸 옮겼나요? [예/아니요]")
        if reply in YES:
            return [(old, new, "move")]
        if reply in ("아니요", "아니오", "아니", "n", "no"):
            return ask(old, None) + ask(None, new)
    elif old:
        if read(f"{name(*old)}이 안 보입니다. 뺐나요? [뺌/공구에 가림]") in (*YES, "뺌"):
            return [(old, None, "remove")]
    elif read(f"{name(*new)}을 새로 찾았습니다. 추가할까요? [예/아니요]") in YES:
        kind = read("정면 사진으로는 종류를 알 수 없습니다. [1 휜 것/2 곧은 것]")
        if kind in ("1", "휜 것", "휜", "bent"):
            return [(None, new, "bent")]
        if kind in ("2", "곧은 것", "곧은", "straight"):
            return [(None, new, "straight")]
    return []


def show(title, hooks):
    print(title, len(hooks), "개")
    for h in hooks:
        print(" ", name(h["row"], h["cols"]), KINDS[h["type"]])


def review(found, known):
    questions = changes(found, known)
    same, new, missing = compare(found, known)
    print(f"같은 자리 {len(same)}, 새로 찾음 {len(new)}, 안 보임 {len(missing)} (행과 열은 0부터)")
    if not questions:
        return
    print("모르거나 답을 비우면 그대로 둡니다. 그만두려면 q를 누르세요.")
    pending = set(new)
    try:
        answers = [a for pair in questions for a in ask(*pair)]
        hooks = apply(known, answers)
        skipped = compare(found, hooks)[1]
        warn(skipped)
        pending.difference_update(skipped)
        if hooks == known:
            return
        show("바꾸기 전", known)
        show("바꾼 뒤", hooks)
        if read("이대로 저장할까요? [예/아니요]") not in YES:
            return
        if json.loads(HOOKS.read_bytes())["hooks"] != known:
            raise ValueError("확인하는 동안 후크 목록이 바뀌었습니다. 다시 비교해 주세요.")
        backup = save(HOOKS, hooks)
        pending.clear()
        print(f"저장했습니다. 이전 파일은 {backup}에 있습니다.")
    finally:
        warn(sorted(pending))

    print("DB를 맞추면 뺀 후크와 옮기기 전 후크는 비활성화되고 번호가 없어집니다. 정한 자리는 lost로 나오고 "
          "걸림 기록은 DB에 남지만 화면에서 빠집니다. 새 위치로 따라가지 않으니 다시 확인하세요.")
    print("화면 서버는 다시 켜야 합니다. 다시 켜면 첫 조회 때 DB도 자동으로 맞춥니다.")
    if read("지금 DB를 맞출까요? [예/아니요]") in YES:
        from gt_task.places import PlaceError, Places
        try:
            Places().sync()
        except PlaceError as error:
            print(f"파일은 저장했지만 DB를 맞추지 못했습니다. {error}")
            return 1
        print("DB를 맞췄습니다.")


def warn(spots):
    for spot in spots:
        print(f"경고: {name(*spot)}에 실제 후크가 있으면 로봇이 이 후크를 몰라 부딪힐 수 있다.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", type=os.path.expanduser)
    p.add_argument("--picture", help="원본과 찾은 자리를 나란히 그릴 파일")
    a = p.parse_args(argv)
    try:
        known = json.loads(HOOKS.read_bytes())["hooks"]
        img, scene, found = load(a.scan, known)
        if a.picture:
            picture(img, scene, found, a.picture)
        return review(found, known) or 0
    except (KeyboardInterrupt, EOFError):
        print("여기서 그만둡니다.")
        return 1
    except (OSError, ValueError, cv2.error) as error:
        print(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
