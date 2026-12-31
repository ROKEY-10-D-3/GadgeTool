"""공구를 등록하고, 고치고, 지우고, 되돌린다. ROS 없이 동작한다. 사람이 쓰는 명령은 tool_cli.py다(docs/tool_db.md).

공구 하나를 두 DB에 나눠 적는다.
  MongoDB    gadgetool.tools. 이름, 분류, 정리 방식, 걸기 치수(hang), 길이와 무게, 색, 건넬 방향
  Neo4j      Tool과 분류(IS_A), 부르는 말(Alias), 할 수 있는 작업(NEEDS), 색(look_*)과 건넬 방향(give)
걸 수 있는 후크(CAN_HANG_ON)와 정한 자리(HOME)는 places.py가 만든다.

두 DB를 한 번에 바꿀 수는 없으므로 바꾸기 전에 gadgetool.tool_changes에 앞뒤 내용을 적는다.
도중에 실패하면 앞의 내용으로 되돌린다. 되돌리지도 못하면 기록이 started로 남고, repair가 그것을 보고 마무리한다.

걸 때 재는 값(NEED)은 꼭 받는다. 사람이 맞춰 온 값(BORROW)은 같은 분류에서 거는 방식이 같은 공구의 것을 빌리고 borrowed에 남긴다."""
from dataclasses import dataclass, field
import json
import re
import time

from gt_voice.tool_repo import SCHEMA, RepoError, ToolRepo

NAME = re.compile(r"[a-z][a-z0-9_]*")
# 거는 방식마다 꼭 재야 하는 치수(mm). hang.py가 이 값들을 읽는다(docs/hang.md)
NEED = {"hole": ("hole", "thick", "width", "grip"),
        "fork": ("gap", "thick", "width", "grip"),
        "head": ("neck", "left", "right", "thick", "handle", "seat", "grip", "width")}
# 재지 않으면 같은 분류의 다른 공구에서 빌려 오는 값. 사람이 맞춘 자리(nudge ...)는 빌리지 않는다.
# nudge가 있으면 로봇이 묻지 않고 끼우므로(board_return), 한 번도 안 맞춘 공구를 남의 값으로 끼우게 된다
BORROW = ("down", "body", "shape", "clear", "foot", "error", "feel", "pull_deep")
TUNED = ("drop", "ring")      # 사람이 자리를 맞춘 뒤에만 로봇이 끼우는 구멍 모양(board_return.TIGHT)
GIVE = ("handle", "head")     # 사람에게 건넬 때 손잡이 쪽이 후크에 걸리는지(handle), 머리 쪽인지(head)
STORES = ("hook", "holder", "desk")      # 후크에 걸기, 꽂이에 꽂기, 책상에 두기(stores.py)
BUSY = 60.0                   # 시작한 지 이만큼(초) 안 된 변경은 끊긴 것으로 보지 않는다
COLOR = re.compile("검은|검정|까만|파란|파랑|빨간|빨강|노란|노랑|초록|녹색|주황|회색|은색|흰|하얀|분홍|보라")


class StoreError(Exception):
    """사용자에게 그대로 보여 줄 까닭"""


@dataclass
class NewTool:
    id: str                   # 영어 이름. monkey_wrench_blue처럼. 코드와 DB가 이 이름으로 찾는다
    group: str                # 분류(Group) 이름. YOLO 이름과 같다
    ko: str                   # 화면과 음성에 쓰는 한국어 이름
    hang: dict = field(default_factory=dict)      # 거는 방식(way)과 잰 치수. 후크에 거는 공구만
    item: dict = field(default_factory=dict)      # length_mm, width_mm, weight_g, holes ... tool_grab이 잰 값
    aliases: tuple = ()       # 이 공구만 부르는 말. 한국어 이름과 분류의 부르는 말(몽키 ...)은 저절로 붙는다
    look: dict = field(default_factory=dict)      # 같은 분류에서 가르는 색. {"color": "blue", "vivid": 170}
    give: str = ""            # GIVE 가운데 하나. 비면 head로 본다
    store: str = "hook"       # STORES 가운데 하나


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 2000


def check(tool):
    """틀린 곳을 한국어 문장 목록으로. 비면 저장해도 된다."""
    bad = []
    if not NAME.fullmatch(tool.id or "") or tool.id.endswith("_small"):
        bad.append(f"이름은 영어 소문자, 숫자, _만 쓰고 _small로 끝나지 않아야 합니다: {tool.id!r}")
    if not tool.group:
        bad.append("분류가 없습니다")
    if not (tool.ko or "").strip():
        bad.append("한국어 이름이 없습니다")
    if tool.store not in STORES:
        bad.append(f"정리 방식은 {', '.join(STORES)} 가운데 하나입니다: {tool.store!r}")
    way = tool.hang.get("way")
    if tool.store == "hook" or tool.hang:
        if way not in NEED:
            bad.append(f"거는 방식(way)은 {', '.join(NEED)} 가운데 하나입니다: {way!r}")
        else:
            bad += [f"{key} 치수(mm)가 없거나 잘못되었습니다" for key in NEED[way] if not number(tool.hang.get(key))]
    if tool.store == "holder" and not number(tool.item.get("length_mm")):
        bad.append("꽂이에 꽂는 공구는 길이 length_mm가 있어야 합니다")
    if tool.give and tool.give not in GIVE:
        bad.append(f"건넬 방향은 {', '.join(GIVE)} 가운데 하나입니다: {tool.give!r}")
    return bad


def fill(tool, others):
    """(걸기 치수, 빌린 값). others는 같은 분류 공구의 {이름: 걸기 치수}. 거는 방식이 같고 잰 치수가 가장 비슷한 공구 하나에서만 빌린다.
    여럿에서 섞어 빌리면 어느 공구와도 맞지 않는 값이 된다."""
    hang, borrowed = dict(tool.hang), {}
    need = NEED.get(hang.get("way"), ())
    far = lambda sizes: sum(abs(sizes[k] - hang[k]) / hang[k] if number(sizes.get(k)) and number(hang.get(k)) else 1.0 for k in need)
    near = {name: sizes for name, sizes in others.items() if hang and name != tool.id and sizes.get("way") == hang.get("way")}
    if near:
        name = min(sorted(near), key=lambda n: far(near[n]))
        borrowed = {key: name for key in BORROW if key not in hang and key in near[name]}
        hang |= {key: near[name][key] for key in borrowed}
        if hang.get("shape") not in TUNED and "error" in borrowed:      # 사람이 맞춰야 하는 모양이 아니면 원래 허용 오차(hang.ERROR)로 본다
            del hang["error"], borrowed["error"]
    return hang, borrowed


def spoken(words):
    """부르는 말은 띄어쓰기 없이 적는다. 음성 쪽이 띄어쓰기를 빼고 찾는다."""
    return list(dict.fromkeys(w for w in (re.sub(r"\s", "", word) for word in words) if w))


# Neo4j ----------------------------------------------------------------------
FACTS = """MATCH (t:Tool {name: $id})
RETURN {props: properties(t), group: head([(t)-[:IS_A]->(g:Group) | g.name]),
        aliases: [(a:Alias)-[:REFERS_TO]->(t) | a.text],
        needs: [(j:Job)-[n:NEEDS]->(t) | {job: j.name, props: properties(n)}],
        homes: [(t)-[r:HOME]->(h:Hook) | {id: h.id, props: properties(r)}]}"""
GROUP = """MATCH (g:Group {name: $group}) RETURN g.ko,
[(t:Tool)-[:IS_A]->(g) | {name: t.name, ko: t.ko, aliases: [(a:Alias)-[:REFERS_TO]->(t) | a.text],
 needs: [(j:Job)-[n:NEEDS]->(t) | {job: j.name, props: properties(n)}]}]"""
# 공구를 적어 둔 상태(state)와 똑같게 만든다. 노드를 지웠다 만들지 않으므로 걸린 곳(HANGS_ON)이 남는다
SET_TOOL = ["MATCH (g:Group {name: $group}) MERGE (t:Tool {name: $id}) SET t = $props MERGE (t)-[:IS_A]->(g)",
            "MATCH (t:Tool {name: $id})-[r:IS_A]->(g:Group) WHERE g.name <> $group DELETE r",
            "MATCH (a:Alias)-[r:REFERS_TO]->(t:Tool {name: $id}) WHERE NOT a.text IN $aliases DELETE r",
            "MATCH (t:Tool {name: $id}) UNWIND $aliases AS text MERGE (a:Alias {text: text}) MERGE (a)-[:REFERS_TO]->(t)",
            "MATCH (:Job)-[r:NEEDS]->(t:Tool {name: $id}) DELETE r",
            "MATCH (t:Tool {name: $id}) UNWIND $needs AS n MATCH (j:Job {name: n.job}) CREATE (j)-[m:NEEDS]->(t) SET m = n.props",
            "MATCH (t:Tool {name: $id}) UNWIND $homes AS o MATCH (h:Hook {id: o.id}) MERGE (t)-[r:HOME]->(h) SET r = o.props"]
DROP_TOOL = "MATCH (t:Tool {name: $id}) DETACH DELETE t"
DROP_ALIASES = "MATCH (a:Alias) WHERE NOT (a)-[:REFERS_TO]->() DELETE a"


class ToolStore:
    """graph는 places.Graph처럼 run(*(문장, 값))을 가진 객체. 한 번에 보낸 문장은 모두 되거나 모두 안 된다."""

    def __init__(self, graph, repo=None, clock=time.time):
        self.graph, self.repo, self.clock = graph, repo or ToolRepo(clock=clock), clock

    def _ask(self, *statements):
        try:
            return self.graph.run(*statements)
        except Exception as error:
            raise StoreError(f"Neo4j: {error}") from error

    def _mongo(self, work, *values):
        try:
            return work(*values)
        except RepoError as error:
            raise StoreError(str(error)) from error

    def get(self, tool_id):
        """공구 문서. 없거나 지운 공구면 None"""
        doc = self._mongo(self.repo.doc, tool_id)
        return None if doc is None or doc.get("removed") else doc

    def facts(self, tool_id):
        """Neo4j에 있는 이 공구의 상태. 없으면 None"""
        (rows,) = self._ask((FACTS, {"id": tool_id}))
        if not rows:
            return None
        out = rows[0][0]
        return {**out, **{k: sorted(out[k], key=lambda v: json.dumps(v, sort_keys=True)) for k in ("aliases", "homes", "needs")}}

    def group(self, name):
        """(분류의 한국어 이름, 그 안의 공구들)"""
        (rows,) = self._ask((GROUP, {"group": name}))
        if not rows:
            raise StoreError(f"DB에 없는 분류입니다: {name}")
        return rows[0][0], rows[0][1]

    def common(self, group, tool_id=""):
        """분류를 부르는 말. 이 말을 새 공구에도 붙여야 "몽키 줘"에 어느 몽키인지 되묻는다.
        분류와 이름이 같은 공구의 부르는 말에서 그 공구만의 이름(검은몽키)을 뺀 것이다."""
        ko, tools = self.group(group)
        base = next((t for t in tools if t["name"] == group and t["name"] != tool_id), None)
        if not base:
            return spoken([ko or ""])
        own = spoken([base["ko"] or ""]) if base["ko"] != ko else []
        return sorted(a for a in base["aliases"] if a not in own and not COLOR.match(a))

    def _write(self, tool_id, state):
        if state is None:
            return self._ask((DROP_TOOL, {"id": tool_id}), (DROP_ALIASES, {}))
        values = {"homes": [], **state, "id": tool_id}
        return self._ask(*((s, values) for s in SET_TOOL), (DROP_ALIASES, {}))

    def _change(self, tool_id, action, old_doc, doc, state, mongo_first=False):
        """old_doc을 보고 정한 (doc, state)로 두 DB를 바꾼다. 실패하면 앞의 내용으로 되돌리고 StoreError. (알릴 말들)을 돌려준다."""
        old_state = self.facts(tool_id)
        change = self._mongo(self.repo.begin, tool_id, action, old_doc, doc, {"before": old_state, "after": state})
        if self._mongo(self.repo.doc, tool_id) != old_doc:
            self._mongo(self.repo.finish, change, "cancelled")
            raise StoreError("그사이 다른 곳에서 이 공구를 바꿨습니다. 지금 값을 보고 다시 해 주세요.")
        steps = [lambda: self._write(tool_id, state), lambda: self._mongo(self.repo.put, tool_id, doc)]
        try:
            for step in reversed(steps) if mongo_first else steps:
                step()
        except StoreError as error:                          # 답만 끊기고 실제로는 써졌을 수도 있어 둘 다 되돌린다
            try:
                self._put_back(change, tool_id, old_doc, old_state)
            except StoreError as again:
                raise StoreError(f"{error} 되돌리지도 못했습니다({again}). DB가 켜지면 gt-tool doctor --fix를 실행하세요.") from error
            raise StoreError(f"{error} 바꾸기 전으로 되돌렸습니다.") from error
        try:
            self.repo.finish(change, "done")
        except RepoError:
            return ["저장은 됐지만 끝났다는 기록을 남기지 못했습니다. gt-tool doctor --fix가 정리합니다."]
        return []

    def _put_back(self, change, tool_id, doc, state):
        self._write(tool_id, state)
        self._mongo(self.repo.put, tool_id, doc)
        self._mongo(self.repo.finish, change, "cancelled")

    def plan(self, tool, scene_sizes=None, replace=False):
        """저장할 (문서, Neo4j 상태). 아무것도 쓰지 않는다. 화면에 보여 주고 확인받을 때 쓴다."""
        bad = check(tool)
        if bad:
            raise StoreError("; ".join(bad))
        old, facts = self.get(tool.id), self.facts(tool.id)
        if not replace and (old or facts):
            raise StoreError(f"이미 있는 이름입니다: {tool.id}")
        ko, others = self.group(tool.group)
        sizes, docs = scene_sizes or {}, self._mongo(self.repo.docs)
        near = {}
        for t in others:
            doc = docs.get(t["name"]) or {}
            got = doc.get("hang") or ({} if doc else sizes.get(t["name"], {}))
            if got and not doc.get("removed"):
                near[t["name"]] = got
        hang, borrowed = fill(tool, near)
        now = self.clock()
        doc = {**(old or {}), **tool.item, "id": tool.id, "schema_version": SCHEMA, "kind": tool.group, "ko": tool.ko.strip(), "store": tool.store,
               "look": dict(tool.look), "give": tool.give, "borrowed": borrowed, "verified": False,
               "registered_at": (old or {}).get("registered_at", now), "updated_at": now}
        doc.pop("hang", None)
        if hang:
            doc["hang"] = hang
        same = [t for t in others if t["name"] != tool.id]
        base = next((t for t in same if t["name"] == tool.group), same[0] if same else {"needs": []})
        facts = facts or {"props": {}, "homes": [], "aliases": []}
        props = {k: v for k, v in facts["props"].items() if not k.startswith("look_") and k != "give"}
        props |= {"name": tool.id, "kind": tool.group, "ko": doc["ko"], "registered_at": doc["registered_at"], **{f"look_{k}": v for k, v in tool.look.items()}}
        if tool.give:
            props["give"] = tool.give
        aliases = sorted(set(spoken([tool.ko, *tool.aliases])) | set(self.common(tool.group, tool.id)))
        # 하나뿐인 공구를 다시 적을 때는 물려받을 곳이 없으니 하던 작업을 그대로 둔다
        needs = base["needs"] if same else facts.get("needs", [])
        doc = json.loads(json.dumps(doc))                    # DB에서 읽은 것과 견줄 수 있게 tuple을 list로
        return doc, {"props": props, "group": tool.group, "aliases": aliases, "needs": needs, "homes": facts["homes"]}

    def save(self, tool, scene_sizes=None, *, replace=False):
        """등록한다. (공구 문서). 실패하면 StoreError이고 바꾸기 전 그대로다."""
        old = self._mongo(self.repo.doc, tool.id)
        doc, state = self.plan(tool, scene_sizes, replace)
        self.notes = self._change(tool.id, "등록", old, doc, state)
        return doc

    def edit(self, tool_id, values=None, aliases=None):
        """문서의 일부를 고친다. values의 "hang.hole"은 걸기 치수 하나다. None이면 그 항목을 뺀다. aliases는 부르는 말 전체."""
        old, facts = self.get(tool_id), self.facts(tool_id)
        if not old:
            raise StoreError(f"MongoDB에 없는 공구입니다: {tool_id}")
        if not facts:
            raise StoreError(f"Neo4j에 없는 공구입니다: {tool_id}. gt-tool doctor로 확인하세요.")
        doc = json.loads(json.dumps(old))
        for key, value in (values or {}).items():
            *path, last = key.split(".")
            at = doc
            for part in path:
                at = at.setdefault(part, {})
                if not isinstance(at, dict):
                    raise StoreError(f"고칠 수 없는 항목입니다: {key}")
            if value is None:
                at.pop(last, None)
            else:
                at[last] = value
            if path == ["hang"]:
                doc.get("borrowed", {}).pop(last, None)
        if doc["id"] != tool_id or doc.get("kind") != old.get("kind"):
            raise StoreError("이름(id)과 분류는 고칠 수 없습니다. 지우고 다시 등록하세요.")
        if doc.get("hang") != old.get("hang") or doc.get("store") != old.get("store"):
            doc["verified"] = False
            bad = check(NewTool(tool_id, doc["kind"], doc.get("ko", ""), doc.get("hang") or {}, doc, look=doc.get("look") or {}, give=doc.get("give") or "", store=doc.get("store", "hook")))
        else:                                                # 치수를 아직 안 잰 공구도 이름은 고칠 수 있다
            bad = [] if (doc.get("ko") or "").strip() else ["한국어 이름이 없습니다"]
            if (doc.get("give") or "") not in ("", *GIVE):
                bad.append(f"건넬 방향은 {', '.join(GIVE)} 가운데 하나입니다")
        if bad:
            raise StoreError("; ".join(bad))
        doc["updated_at"] = self.clock()
        look = {f"look_{k}": v for k, v in (doc.get("look") or {}).items()}
        props = {k: v for k, v in facts["props"].items() if not k.startswith("look_") and k != "give"} | {"ko": doc["ko"], **look}
        if doc.get("give"):
            props["give"] = doc["give"]
        names = spoken(aliases) if aliases is not None else facts["aliases"]
        if doc["ko"] != old.get("ko"):                       # 이름을 바꾸면 새 이름으로도 부를 수 있어야 한다
            names = [a for a in names if a not in spoken([old.get("ko") or ""])] + spoken([doc["ko"]])
        if not names:
            raise StoreError("부르는 말이 하나는 있어야 합니다.")
        self.notes = self._change(tool_id, "고침", old, doc, {**facts, "props": props, "aliases": sorted(set(names))})
        return doc

    def remove(self, tool_id):
        """지운다. 문서 자리에 지움 표시를 남겨 원래 있던 공구도 빠지게 한다. 지우기 전 내용은 변경 기록에 있어 undo로 되살린다."""
        old = self.get(tool_id)
        if not old and not self.facts(tool_id):
            raise StoreError(f"없는 공구입니다: {tool_id}")
        # 표시가 먼저다. 도중에 끊겨도 로봇이 반쯤 지워진 공구를 집으러 가지 않는다
        self.notes = self._change(tool_id, "지움", old, {"id": tool_id, "removed": True, "updated_at": self.clock()}, None, mongo_first=True)

    def last(self, tool_id):
        """되돌릴 수 있는 마지막 변경. 없으면 StoreError"""
        if self._mongo(self.repo.changes, tool_id, "started"):
            raise StoreError(f"{tool_id}에 끝나지 않은 변경이 있습니다. 먼저 gt-tool doctor --fix를 실행하세요.")
        last = next((c for c in self._mongo(self.repo.changes, tool_id, "done") if c["action"] != "되돌림"), None)
        if not last:
            raise StoreError(f"되돌릴 변경이 없습니다: {tool_id}")
        if last["action"] == "seed":
            raise StoreError("처음 옮긴 값이라 더 되돌릴 것이 없습니다. 지우려면 remove를 쓰세요.")
        return last

    def undo(self, tool_id):
        """마지막 변경을 되돌린다. 되돌린 변경의 이름. 두 번 부르면 그 앞의 변경을 되돌린다."""
        last = self.last(tool_id)
        if self._mongo(self.repo.doc, tool_id) != last["after"]:
            raise StoreError("그 뒤에 다른 곳에서 값이 바뀌어 되돌리지 않았습니다. show로 지금 값을 확인하세요.")
        now = self.facts(tool_id)
        graph = last.get("graph")
        state = graph["before"] if graph else now            # 맞춘 자리처럼 MongoDB만 바꾼 변경은 Neo4j를 그대로 둔다
        if state and now:                                    # 그사이 정한 자리와 sync가 적은 치수는 지금 것을 지킨다
            state = {**state, "homes": now["homes"]}
        self.notes = self._change(tool_id, "되돌림", last["after"], last["before"], state, mongo_first=state is None)
        self._mongo(self.repo.finish, last["_id"], "undone")
        return last["action"]

    def repair(self, fix=False):
        """도중에 끊긴 변경들을 찾아 [(공구, 할 일)]로. fix면 실제로 한다. 두 DB가 모두 바뀌었으면 마치고, 아니면 앞의 내용으로 되돌린다."""
        out = []
        for change in self._mongo(self.repo.changes, None, "started"):
            tool, graph = change["tool"], change.get("graph")
            if self.clock() - change["at"] < BUSY:
                out.append((tool, f"{change['action']}: 지금 누가 바꾸는 중일 수 있어 그대로 둠. 1분 뒤에 다시 확인하세요"))
                continue
            facts = self.facts(tool) if graph else None
            wrote = self._mongo(self.repo.doc, tool) == change["after"] and (not graph or same_state(facts, graph["after"]))
            out.append((tool, f"{change['action']}: " + ("다 써졌으니 끝난 것으로 적기" if wrote else "바꾸기 전으로 되돌리기")))
            if fix and wrote:
                self._mongo(self.repo.finish, change["_id"], "done")
            elif fix and graph:
                self._put_back(change["_id"], tool, change["before"], graph["before"])
            elif fix:
                self._mongo(self.repo.put, tool, change["before"])
                self._mongo(self.repo.finish, change["_id"], "cancelled")
        return out


def same_state(a, b):
    """걸린 자리와 sync가 적는 치수는 빼고, 등록이 적는 것만 본다."""
    if not a or not b:
        return a is b or not a and not b
    keep = lambda s: (s["group"], sorted(s["aliases"]), {k: v for k, v in s["props"].items() if k in ("name", "kind", "ko", "give") or k.startswith("look_")},
                      sorted(json.dumps(n, sort_keys=True) for n in s["needs"]))
    return keep(a) == keep(b)
