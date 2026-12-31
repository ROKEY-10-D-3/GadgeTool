"""걸이판 전체에 관한 말을 알아듣고 대답을 만든다(docs/places.md). DB를 읽은 값만 다루고 로봇은 움직이지 않는다."""
import re
import time

from gt_task.places import _NUMBERS, _PLEASE, BENCH, EMPTY, FULL, KOREAN, NAMES, STAND, UNKNOWN, RACK, PlaceError, named, split
from gt_voice.command import distinct_names

OLD = 600.0                   # 확인한 지 이만큼(초) 지났으면 지금은 다를 수 있다고 덧붙인다
_RACK = f"{RACK}|{BENCH}|후크|훅|고리|보드|판"
_SMALL = f"지금|현재|이제|한번|다시|좀|저기|거기|{_RACK}|에는|에|를|을|은|는|이|가|의|도|들"
_SEE = "(?:봐봐|봐|보여|확인해봐|확인해|확인|알려|말해|살펴봐)(?:줘|줘봐|줄래|주세요)?요?"
_HANGING = "(?:걸려|걸린|달려)?(?:있는지|있나|있는거|거|있는공구|공구)|걸렸는지|비었는지|비어있는지"
_LOOK = re.compile(f"(?:{_SMALL}|뭐|무엇|무슨|어떤|공구|상태|상황|{_HANGING})*(?:{_SEE}|(?:뭐야|뭐있어|(?:걸려|비어|달려)있어|걸렸어|비었어|어때)요?)")
# 로봇이 직접 보러 가는 말. "뭐 걸려 있어", "상태 알려줘"처럼 묻는 말은 기록으로 답하고 움직이지 않는다
_CHECK = re.compile(f"(?:지금|이제|한번|다시|좀|직접|가서|카메라로|전체|{RACK}|{BENCH}|후크|훅|를|을|은|는|에|도)*"
                    "(?:(?:확인|점검|스캔|체크)(?:좀)?(?:해|하고와)|가서(?:좀)?(?:봐|보고와)|보고와)(?:봐)?(?:줘|줄래|주세요|주실래요)?요?")
_KEEP = re.compile(f"(?:{_SMALL}|상태|상황|모습|이대로|대로|배치|기준|으로|로)*(?:저장|기억|기록){_PLEASE}")
_SAVED = "저장(?:한|해둔|해놓은|된)?(?:거|것|상태|때)?|아까|그때"
_DIFF = re.compile(f"(?:{_SMALL}|{_SAVED}|하고|이랑|랑|과|와|상태|뭐)*(?:비교{_PLEASE}|(?:달라진|바뀐|다른)(?:거|것|데|점)(?:이|가)?(?:있어요?|뭐야|{_SEE})?"
                   f"|(?:달라졌|바뀌었|바꼈)(?:어요?|나요?|는지{_SEE}))")
_DONE = "(?:(?:작업|일)[이은]?다?)?끝났(?:어요?|으니까?)"
_TIDY = re.compile(f"(?!.*가위)(?:{_SMALL}|{_SAVED}|{_DONE}|기준|배치|상태|대로|공구|전부|모두|다|싹|책상|위|제자리|원래|자리|로)*(?:정리정돈|정리){_PLEASE}")
_WHERE = re.compile("(?:은|는|이|가|지금|좀)*(?:어딨(?:어|지|니|나|냐|노|다고|다구|더라)요?|어디(?:에)?있(?:다고|다구|더라)요?|어디(?:로)?(?:갔어|갔지|갔나|뒀지)요?|(?:지금)?있(?:어요?|나요?|니)$)|(?:은|는|이|가|지금|좀)*어디(?:에|다|에다)?(?:있어|있지|있나|있니|걸려있어|걸었어|뒀어|야|있는지" + _SEE + ")요?")


_ALL = "(?:책상(?:위)?|공구(?:들)?|전부|모두|다|싹)"
_CLEAR = re.compile(f"(?:이제|좀|을|를|은|는|에|있는|거|것)*{_ALL}(?:{_ALL}|이제|좀|을|를|은|는|에|있는|거|것)*(?:(?:치워|걸어|정리해|정리좀해|정리){_PLEASE}|(?:제자리|원래자리)에?(?:놔|갖다놔|걸어){_PLEASE})")
_TOOLS = re.compile(f"(?:지금|여기|(?:{RACK}|{BENCH})에)*"
                    "(?:(?:무슨|어떤)공구(?:가|들이)?있(?:어|니|나)요?|공구(?:는|가)?(?:뭐|뭐뭐|뭐가)있(?:어|니|나)요?|뭐뭐있(?:어|니|나)요?|공구목록(?:좀)?(?:(?:보여|알려)(?:줘|주세요))?"
                    "|(?:빈|비어있는)(?:후크|자리|고리|데|곳)(?:는|가|이)?(?:어디야|어디있어|있어|있나|몇번이야|알려줘)?요?|걸려있는(?:거|것|공구)(?:들)?(?:다|전부|모두)?(?:말해|알려|읽어|보여)(?:줘|봐|줄래)?)")
_MISSING = re.compile("(?:뭐가?|혹시|지금)*(?:빠진|없어진|안걸린|안돌아온)(?:거|것|공구)(?:는|가)?(?:없어|없지|있어|있나|뭐야|있는지봐줘|알려줘)?요?|뭐가?(?:바뀌었|달라졌|없어졌|빠졌)(?:어|지)요?")

_CUP = "(?:연필)?꽂이에(?:는)?"
_IN_CUP = re.compile(f"(?:지금)?{_CUP}(?:지금)?(?:뭐가?|무엇이|(?:무슨|어떤)공구가?)(?:꽂혀|꼽혀)?있(?:어|나|니)요?")


def report(whole, aliases, known):
    """알려 준 사실만 읽는다. 실제로 기록할지는 화면에서 다시 묻는다."""
    names = {}
    for alias, tools in aliases.items():
        names.setdefault("".join(alias.split()), set()).update(tools)
    name = "|".join(map(re.escape, sorted(filter(None, names), key=len, reverse=True)))
    empty = re.fullmatch(r"([0-9]+|[일이삼사오육칠팔구])번(?:후크)?[은는이가]?(?:비었어|비어있어)요?", whole)
    if empty:
        n = int(KOREAN.get(empty[1], empty[1]))
        return ("empty", n) if n in known else ("ask", f"{n}번 후크는 없어요.")
    if not name:
        return None
    match = re.fullmatch(f"({name})(.*)", whole)
    if not match:
        return None
    tools, rest = names[match[1]], match[2]
    if len(tools) != 1:
        return None
    tool = next(iter(tools))
    if tool not in NAMES:
        return None
    if not re.match("이[일이삼사오육칠팔구번]", rest):
        rest = re.sub("^[은는이가을를]", "", rest)
    if re.fullmatch("책상(?:위)?에있어요?", rest):
        return "lies", tool
    if re.fullmatch(f"{_CUP}(?:꽂혀|꼽혀)?있어요?", rest):
        return "stands", tool
    if re.fullmatch("치웠어요?", rest):
        return "gone", tool
    back = re.fullmatch(f"({name})앞에있어요?", rest)
    if back and len(names[back[1]]) == 1:
        other = next(iter(names[back[1]]))
        if other not in NAMES:
            return None
        if other == tool:
            return "ask", "서로 다른 공구를 말해 주세요."
        return "front", (tool, other)
    hung = re.fullmatch("(.+번)(?:후크)?에(?:는)?걸려있어요?", rest)
    if hung and _NUMBERS.fullmatch(hung[1]):
        nos = numbers(hung[1], known)
        for n in nos:
            if n not in known:
                return "ask", f"{n}번 후크는 없어요."
        if len(nos) > 2:
            return "ask", "후크는 두 개까지 말해 주세요."
        return "hung", (tool, nos)
    return None


def numbers(text, known):
    digits = re.findall("[0-9]+", "".join(KOREAN.get(c, c) for c in text.replace("이랑", " ")))
    return list(dict.fromkeys(n for d in digits for n in split(d, known)))


def checking(text):
    """걸이판을 보고 오라는 말인지. 로봇이 움직이므로 걸이판을 부르는 말이 있어야 하고, 묻는 말은 뺀다."""
    whole = re.sub(r"[\W_]", "", text)
    if len(whole) > 40 or not _CHECK.fullmatch(whole) or not re.search(f"{RACK}|{BENCH}|후크|훅", whole):
        return False
    return not re.search(r"[?？]\W*$", text) or bool(re.search("줄래|주실", whole))


def understand(text, aliases, known):
    """(말의 종류, 내용). 알려 준 사실은 fact로 확인한 뒤 쓴다. 모르는 말은 None."""
    whole = re.sub(r"[\W_]", "", text)
    if not whole or len(whole) > 40:                         # 긴 말은 걸이판 이야기가 아니다. 맞춰 보는 시간도 막는다
        return None
    fact = report(whole, aliases, known)
    if fact:
        if text.rstrip().endswith(("?", "？")):
            if fact[0] == "empty":
                return "look", [fact[1]]
            if fact[0] != "ask":
                return "where", fact[1][0] if fact[0] in ("hung", "front") else fact[1]
        return fact
    number = _NUMBERS.search(whole)
    if number:
        if not _LOOK.fullmatch(whole[:number.start()] + whole[number.end():]):
            return None
        nos = numbers(number.group(), known)
        missing = [n for n in nos if n not in known]
        if missing:
            return "ask", f"{missing[0]}번 후크는 없어요. 있는 번호는 {', '.join(map(str, sorted(known)))}번이에요."
        return "look", nos
    if checking(text):
        return "check", []
    if _IN_CUP.fullmatch(whole):
        return "stand", []
    rack, saved = re.search(_RACK, whole), re.search("저장|아까|그때", whole)
    if _KEEP.fullmatch(whole) and (rack or re.search("상태|이대로|배치|기준", whole)):
        return "save", []
    if _DIFF.fullmatch(whole) and (rack or saved):
        return "diff", []
    if _TIDY.fullmatch(whole) and "가위" not in whole and not re.search(r"[?？]\W*$", text):   # 가, 위는 조사로도 읽힌다
        return "tidy", "saved" if saved else "home"
    if _CLEAR.fullmatch(whole) and not re.search(r"[?？]\W*$", text):
        return "tidy", "home"
    if _MISSING.fullmatch(whole):
        return "diff", []
    if _TOOLS.fullmatch(whole):
        return "list", []
    if _LOOK.fullmatch(whole) and (rack or re.search("걸려|걸린|걸렸", whole)):
        return "list", []
    whole = re.sub("^(?:지금|혹시)+", "", whole)
    for alias, tools in sorted(aliases.items(), key=lambda a: -len(a[0])):
        alias = re.sub(r"\s", "", alias)
        if whole.startswith(alias) and _WHERE.fullmatch(whole[len(alias):]):
            if len(tools) > 1:
                return "ask", f"{distinct_names(tools, aliases)} 중 어느 것을 찾을까요?"
            return "where", next(iter(tools))
    return None


# 대답 --------------------------------------------------------------------------
def told(nos):
    return ", ".join(map(str, sorted(nos))) + "번"


def fact(state, kind, what):
    """(알려 준 사실, 이미 아는지, 기록에 쓸 인자)"""
    hung = hanging(state)
    by = {h["no"]: h for h in state["hooks"]}
    if kind == "empty":
        h = by.get(what)
        if not h:
            raise PlaceError("후크 번호를 다시 확인해 주세요.")
        tools = tuple(t["tool"] for t in h["tools"])
        note = f"{what}번이 비었다고"
        if tools:
            note = f"{what}번이 비었고 {', '.join(NAMES.get(t, t) for t in tools)} 위치는 모른다고"
        return note, not tools and h["state"] == EMPTY, (h["id"], tools)
    if kind == "hung":
        tool, nos = what
        if any(n not in by for n in nos):
            raise PlaceError("후크 번호를 다시 확인해 주세요.")
        ids = [by[n]["id"] for n in nos]
        same = set(hung.get(tool, [])) == set(ids) and all(by[n]["state"] == FULL for n in nos)
        return f"{named(tool, '이가')} {told(nos)}에 걸려 있다고", same, (tool, ids)
    if kind == "front":
        front, back = what
        same = any(b["front"] == front and b["back"] == back for b in state.get("blocks", []))
        return f"{named(front, '이가')} {NAMES.get(back, back)} 앞에 있다고", same, (front, back)
    places = [r["place"] for r in state["lying"] if r["tool"] == what]
    if kind == "stands":
        if what not in [c["tool"] for c in state.get("stand", [])]:
            raise PlaceError(f"{named(what, '은는')} 꽂이에 정해진 칸이 없어요.")
        return f"{named(what, '이가')} 꽂이에 꽂혀 있다고", STAND in places, (what,)
    if kind == "lies":
        return f"{named(what, '이가')} 책상에 있다고", any(p in ("책상", "table") for p in places), (what,)
    return f"{NAMES.get(what, what)} 위치를 모른다고", what not in hung and not places and not any(
        what in (b["front"], b["back"]) for b in state.get("blocks", [])), (what,)


def clock(at):
    now = time.localtime()
    t = time.localtime(at)
    return time.strftime("%H:%M" if t[:3] == now[:3] else "%m-%d %H:%M", t)


def checked(at):
    if not at:
        return ""
    past = max(0, time.time() - at)
    ago = next((f"{int(past // unit)}{name} 전" for unit, name in ((86400, "일"), (3600, "시간"), (60, "분")) if past >= unit), "방금")
    return f" {ago}에 본 기록이라 지금은 다를 수 있어요." if past > OLD else f" {ago}{'에' if ago != '방금' else ''} 확인했어요."


def hanging(state):
    """{공구: 걸린 후크들}"""
    out = {}
    for h in state["hooks"]:
        for t in h["tools"]:
            out.setdefault(t["tool"], []).append(h["id"])
    return out


def seen(h):
    """그 후크의 공구를 마지막으로 본 때. 스캔이 확인하지 못하면 checked_at만 새로 바뀐다"""
    return min((t.get("seen_at") or h.get("checked_at") or 0 for t in h["tools"]), default=h.get("checked_at"))


def strange(state):
    return [h["no"] for h in state["hooks"] if h["state"] == FULL and not h["tools"]]


def look(state, nos):
    out = []
    for h in state["hooks"]:
        if h["no"] not in nos:
            continue
        tools = [NAMES.get(t["tool"], t["tool"]) for t in h["tools"]]
        if tools:
            text = f"{h['no']}번에는 {named(h['tools'][0]['tool'], '이가') if len(tools) == 1 else ', '.join(tools) + '가'} 걸려 있어요."
        else:
            text = {EMPTY: f"{h['no']}번은 비어 있어요.", FULL: f"{h['no']}번에는 모르는 물건이 있어요."}.get(
                h["state"], f"{h['no']}번에 무엇이 있는지 아직 몰라요. 스캔하거나 화면에서 알려 주세요.")
        if tools and h["state"] == UNKNOWN:
            text = f"{h['no']}번은 이번에 확인하지 못했어요. 전에는 {', '.join(tools)}{'이' if len(tools) == 1 and named(h['tools'][0]['tool'], '이가').endswith('이') else '가'} 걸려 있었어요."
        known = tools or h["state"] != UNKNOWN
        out.append(text + (checked(seen(h)) if known else ""))
    return " ".join(out)


def everything(state):
    no = {h["id"]: h["no"] for h in state["hooks"]}
    sure = {h["id"] for h in state["hooks"] if h.get("state") != UNKNOWN}
    out = [f"{named(t, '은는')} {told(no[i] for i in ids)}" for t, ids in hanging(state).items() if sure >= set(ids)]
    text = [", ".join(out) + "에 걸려 있어요."] if out else []
    text += [f"{named(t, '은는')} 전에 {told(no[i] for i in ids)}에 있었는데 지금은 확인하지 못했어요." for t, ids in hanging(state).items() if not sure >= set(ids)]
    for want, words in ((EMPTY, "비어 있어요."), (FULL, "모르는 물건이 있어요."), (UNKNOWN, "아직 상태를 몰라요.")):
        nos = [h["no"] for h in state["hooks"] if h["state"] == want and not h["tools"]]
        if nos:
            text.append(told(nos) + ("에는 " if want == FULL else "은 ") + words)
    times = [seen(h) for h in state["hooks"] if h.get("checked_at") and (h["tools"] or h["state"] != UNKNOWN)]
    return " ".join(text) + (checked(min(times)) if times else "")


def standing(state):
    """꽂이에 꽂혀 있다고 적힌 공구들을 알리는 말"""
    rows = [r for r in state["lying"] if r["place"] == STAND]
    if not rows:
        return "꽂이에 꽂혀 있다고 기록된 공구가 없어요."
    return f"꽂이에 {', '.join(NAMES.get(r['tool'], r['tool']) for r in rows)} 있어요." + checked(min(r["seen_at"] or 0 for r in rows))


def misplaced(state):
    """정한 자리와 다른 곳에 걸린 공구들을 알리는 말. 자리는 바꾸지 않는다."""
    no = {h["id"]: h["no"] for h in state["hooks"]}
    return " ".join(f"{named(t, '은는')} 정한 자리가 {told(no[i] for i in state['homes'][t] if i in no)}인데 지금 {told(no[i] for i in ids)}에 있어요."
                    for t, ids in hanging(state).items() if set(state["homes"].get(t, ids)) != set(ids) and set(state["homes"][t]) & set(no))


def where(state, tool):
    no, name = {h["id"]: h for h in state["hooks"]}, named(tool, "은는")
    ids = hanging(state).get(tool)
    if ids and any(no[i].get("state") == UNKNOWN for i in ids):
        return f"{name} 전에 {told(no[i]['no'] for i in ids)}에 있었는데 지금은 확인하지 못했어요." + checked(seen(no[ids[0]]))
    if ids:
        return f"{name} {told(no[i]['no'] for i in ids)}에 걸려 있어요." + checked(seen(no[ids[0]]))
    lies = next((r for r in state["lying"] if r["tool"] == tool), None)
    if lies:
        return f"{name} {lies['place']}에 {'꽂혀 ' if lies['place'] == STAND else ''}있어요." + checked(lies["seen_at"])
    home = [no[i]["no"] for i in state["homes"].get(tool, []) if i in no]
    return f"{name} 어디 있는지 몰라요." + (f" 정한 자리는 {told(home)}이에요." if home else "")


def changes(saved, state):
    """저장한 때와 달라진 것들. 지금 모르는 후크는 없어졌다고 하지 않는다."""
    by, out = {h["id"]: h for h in state["hooks"]}, []
    before, after = {}, hanging(state)
    for i, h in saved["hooks"].items():
        for t in h["tools"]:
            before.setdefault(t, []).append(i)
    nos = lambda ids: told(by[i]["no"] for i in ids if i in by) if any(i in by for i in ids) else "뺀 후크"
    for t in sorted(before.keys() | after.keys()):
        old, new = before.get(t, []), after.get(t, [])
        if set(old) == set(new):
            continue
        if old and new:
            out.append(f"{named(t, '이가')} {nos(old)}에서 {nos(new)}으로 옮겨졌어요.")
        elif new:
            out.append(f"{named(t, '이가')} {nos(new)}에 새로 걸렸어요.")
        elif any(i in by and by[i]["state"] == UNKNOWN and not by[i]["tools"] for i in old):
            out.append(f"{named(t, '이가')} {nos(old)}에 아직 있는지 몰라요.")
        else:
            out.append(f"{named(t, '이가')} {nos(old)}에서 없어졌어요.")
    was = {i for i, h in saved["hooks"].items() if h["state"] == FULL and not h["tools"]}
    new = [h["no"] for h in state["hooks"] if h["no"] in strange(state) and h["id"] not in was]
    return out + ([f"{told(new)}에 모르는 물건이 있어요."] if new else [])


def baseline(state, board):
    """지금 걸린 곳을 기준 배치로 삼을 때 (새로 정할 {공구: 후크들}, 자리를 내줄 공구들). 후크 하나에 공구 하나만 둔다."""
    now = hanging(state)
    if not now:
        raise PlaceError("걸려 있다고 아는 공구가 없어 기준 배치로 삼을 수 없어요.")
    for h in state["hooks"]:
        if len(h["tools"]) > 1:
            raise PlaceError(f"{h['no']}번에 공구가 겹쳐 있어 기준 배치로 삼을 수 없어요. 후크 하나에 공구 하나만 걸어 주세요.")
    for tool, ids in now.items():
        ok, _, _, why = board.fit(tool, ids)
        if ok is False:
            raise PlaceError(f"{named(tool, '은는')} 지금 걸린 곳을 자리로 정할 수 없어요. {why}.")
    used = {i for ids in now.values() for i in ids}
    homes = {t: ids for t, ids in now.items() if set(state["homes"].get(t, [])) != set(ids)}
    return homes, sorted(t for t, ids in state["homes"].items() if t not in now and used & set(ids))


def spare(state, board, tool, taken):
    """자리 없는 공구를 걸 빈 후크들. 비었다고 확인했고 다른 공구 자리가 아닌 곳만 고른다. 없으면 빈 목록"""
    free = {h["id"] for h in state["hooks"] if h["state"] == EMPTY and not h["tools"]} - taken
    return next((ids for ids, _, way in board.choices(tool) if free >= set(ids) and board.sizes[way]["way"] in ("head", "hole")), [])


def tidy(state, board, target):
    """제자리에 없는 공구들 [{"tool", "to": 후크들, "why": 로봇이 못 거는 까닭, "new": 새로 고른 자리인지}]. target은 {공구: 후크들}.
    위치만 보고 앞뒤 순서는 보지 않는다. 로봇이 할 수 있는 것부터"""
    by, now, out = {h["id"]: h for h in state["hooks"]}, hanging(state), []
    for tool, ids in target.items():
        if set(now.get(tool, [])) == set(ids):
            continue
        why = ""
        if not all(i in by for i in ids):
            why = "그 후크가 이제 없어요"
        elif tool in now:
            why = f"지금 {told(by[i]['no'] for i in now[tool])}에 걸려 있는데 옮겨 거는 동작이 아직 없어요"
        elif any(t["tool"] != tool for i in ids for t in by[i]["tools"]):
            other = next(t["tool"] for i in ids for t in by[i]["tools"] if t["tool"] != tool)
            why = f"그 자리에 {named(other, '이가')} 걸려 있어요"
        elif any(by[i]["state"] == FULL for i in ids):
            why = "그 자리에 모르는 물건이 있어요"
        elif set(state["homes"].get(tool, [])) != set(ids):
            why = "저장한 곳이 지금 정해 둔 자리와 달라요"
        else:
            ok, _, way, _ = board.fit(tool, ids)
            if not ok or board.sizes[way]["way"] not in ("head", "hole"):
                why = "아직 로봇이 걸 줄 몰라요"
        out.append({"tool": tool, "to": ids, "why": why})
    taken = {i for ids in [*state["homes"].values(), *target.values()] for i in ids}
    for t in [*now, *(r["tool"] for r in state["lying"] if r["place"] != STAND)]:
        if t in target:
            continue
        ids = []
        if t in now:
            why = "정해 둔 자리가 없어요"
        elif state["homes"].get(t):
            why = "저장한 상태에는 없던 공구예요"
        elif board.fit(t, [])[0] is None:
            why = "치수를 몰라 걸 수 없어요"
        else:
            ids = spare(state, board, t, taken)
            taken |= set(ids)
            why = "" if ids else "걸 수 있는 빈 후크가 없어요"
        out.append({"tool": t, "to": ids, "why": why, "new": True})
    return sorted(out, key=lambda s: bool(s["why"]))


def tidy_words(state, steps):
    """(말, 물어볼 공구나 "")"""
    if not steps and strange(state):
        return f"{told(strange(state))}에 모르는 물건이 있어요. 직접 확인해 주세요.", ""
    if not steps:
        return ("모두 제자리에 있어요." if state["homes"] else "정해 둔 자리가 아직 없어요. \"앞으로 망치는 3번에 걸어 놔\"처럼 먼저 정해 주세요."), ""
    no = {h["id"]: h["no"] for h in state["hooks"]}
    hard = " ".join(f"{named(s['tool'], '은는')} 직접 정리해 주세요. {s['why']}." for s in steps if s["why"])
    easy = [s for s in steps if not s["why"]]
    if not easy:
        return hard, ""
    first = easy[0]
    more = f" 다음은 {', '.join(NAMES.get(s['tool'], s['tool']) for s in easy[1:])}예요." if easy[1:] else ""
    where = told(no[i] for i in first["to"])
    where = f"빈 {where}을 자리로 정하고 거기" if first.get("new") else where
    ask = f"{named(first['tool'], '을를')} {where}에 걸까요? 책상 위에 있으면 \"응\"이라고 말해 주세요."
    return " ".join(filter(None, (ask + more, hard))), first["tool"]
