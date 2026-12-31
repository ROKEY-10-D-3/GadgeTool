"""새로 등록한 공구를 저장한다. register_tool.py가 말하는 store의 실제 몸이다. ROS 없이 동작한다.

공구 한 종류를 세 곳에 나눠 적는다.
  Neo4j      이름(Tool), 한국어 이름, 부르는 말(Alias), 분류(IS_A Group), 할 수 있는 작업(NEEDS: 같은 분류의 공구에서 물려받음),
             알아보는 색(look_*)과 건넬 방향(give)
  공구 파일   ITEMS/<id>.json. tool_known.py가 읽는 길이·폭·무게에 더해, 걸 때 쓰는 치수(hang)를 담는다
걸 수 있는 후크(CAN_HANG_ON)와 집 자리(HOME)는 places.py가 sync와 set_home에서 만든다.
지울 때는 공구 파일 자리에 {"id", "removed": true}만 남긴다. gt_voice.tools와 hang.py가 이 표시를 보고 원래 있던 공구도 뺀다.
등록과 지우기는 프로그램을 다시 켜야 음성과 걸기에 반영된다(gt_voice.tools.NAMES를 켤 때 읽는다).

잰 값(구멍, 두께, 폭, 잡는 곳까지 거리 ...)은 등록하며 받는다. 사람이 맞춰 온 값(nudge, error, foot ...)은
같은 분류에서 거는 방식이 같은 공구의 값을 빌린다. 빌린 값은 borrowed에 어디서 왔는지 남긴다.

공구 파일을 임시 이름으로 먼저 쓰고, Neo4j가 되면 진짜 이름으로 바꾼다. Neo4j가 안 되면 임시 파일만 지운다.
"""
from dataclasses import dataclass, field
import json
import os
import re
import time

ITEMS = os.path.join(os.path.expanduser(os.getenv("GT_DATA_DIR", "~/gadgetool_data")), "tools")
NAME = re.compile(r"[a-z][a-z0-9_]*")
# 거는 방식마다 꼭 재야 하는 치수(mm). hang.py가 이 값들을 읽는다(docs/hang.md)
NEED = {"hole": ("hole", "thick", "width", "grip"),
        "fork": ("gap", "thick", "width", "grip"),
        "head": ("neck", "left", "right", "thick", "handle", "seat", "grip", "width")}
# 재지 않으면 같은 분류의 다른 공구에서 빌려 오는 값
BORROW = ("down", "body", "shape", "clear", "foot", "error", "feel", "nudge", "nudge_close", "nudge_hook", "pull_deep")
GIVE = ("handle", "head")     # 사람에게 건넬 때 손잡이 쪽이 후크에 걸리는지(handle), 머리 쪽인지(head)


class StoreError(Exception):
    pass


@dataclass
class NewTool:
    id: str                   # 영어 이름. monkey_wrench_blue처럼. 코드와 DB가 이 이름으로 찾는다
    group: str                # 분류(Group) 이름. YOLO 이름과 같다
    ko: str                   # 화면과 음성에 쓰는 한국어 이름
    hang: dict                # 거는 방식(way)과 잰 치수
    item: dict = field(default_factory=dict)      # length_mm, width_mm, weight_g, holes ... tool_grab이 잰 값
    aliases: tuple = ()       # 부르는 말. 분류의 부르는 말(몽키 ...)은 분류에 이미 있다
    look: dict = field(default_factory=dict)      # 같은 분류에서 가르는 색. {"color": "blue", "vivid": 170}
    give: str = ""            # GIVE 가운데 하나. 비면 분류의 다른 공구를 따른다


def check(tool):
    """틀린 곳을 한국어 문장 목록으로. 비면 저장해도 된다."""
    bad = []
    if not NAME.fullmatch(tool.id or ""):
        bad.append(f"이름은 영어 소문자, 숫자, _만 씁니다: {tool.id!r}")
    if not tool.group:
        bad.append("분류가 없습니다")
    if not tool.ko:
        bad.append("한국어 이름이 없습니다")
    way = tool.hang.get("way")
    if way not in NEED:
        bad.append(f"거는 방식(way)은 {', '.join(NEED)} 가운데 하나입니다: {way!r}")
    else:
        for key in NEED[way]:
            v = tool.hang.get(key)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                bad.append(f"{key} 치수(mm)가 없거나 0 이하입니다")
    if tool.give and tool.give not in GIVE:
        bad.append(f"건넬 방향은 {', '.join(GIVE)} 가운데 하나입니다: {tool.give!r}")
    return bad


def fill(tool, others):
    """(걸기 치수, 빌린 값). others는 같은 분류 공구의 {이름: 걸기 치수}. 거는 방식이 같은 공구에서만 빌린다."""
    hang, borrowed = dict(tool.hang), {}
    for name in sorted(others):
        sizes = others[name]
        if name == tool.id or sizes.get("way") != hang.get("way"):
            continue
        for key in BORROW:
            if key not in hang and key in sizes:
                hang[key], borrowed[key] = sizes[key], name
    return hang, borrowed


NEW_TOOL = """MATCH (g:Group {name: $group}) MERGE (t:Tool {name: $id})
SET t.kind = $group, t.ko = $ko, t.registered_at = $at, t += $props MERGE (t)-[:IS_A]->(g)"""
ALIASES = """MATCH (t:Tool {name: $id}) UNWIND $aliases AS text
MERGE (a:Alias {text: text}) MERGE (a)-[:REFERS_TO]->(t)"""
# 같은 분류의 다른 공구가 하는 작업을 같은 조건으로 물려받는다
INHERIT = """MATCH (t:Tool {name: $id})-[:IS_A]->(:Group)<-[:IS_A]-(o:Tool)<-[n:NEEDS]-(j:Job) WHERE o <> t
WITH t, j, collect(n)[0] AS n MERGE (j)-[m:NEEDS]->(t) SET m.present = n.present, m.absent = n.absent"""
FACTS = """MATCH (t:Tool {name: $id}) OPTIONAL MATCH (t)-[:IS_A]->(g:Group)
OPTIONAL MATCH (a:Alias)-[:REFERS_TO]->(t) WHERE NOT (a)-[:REFERS_TO]->(:Tool {name: g.name})
WITH t, g, collect(DISTINCT a.text) AS aliases
OPTIONAL MATCH (j:Job)-[n:NEEDS]->(t)
RETURN properties(t), g.name, aliases, collect(DISTINCT [j.name, n.present, n.absent])"""
REMOVE = ["MATCH (t:Tool {name: $id}) DETACH DELETE t",
          "MATCH (a:Alias) WHERE NOT (a)-[:REFERS_TO]->() DELETE a"]


class ToolStore:
    """graph는 places.Graph처럼 run(*(문장, 값))을 가진 객체. 한 번에 보낸 문장은 모두 되거나 모두 안 된다."""

    def __init__(self, graph, folder=ITEMS, clock=time.time):
        self.graph, self.folder, self.clock = graph, folder, clock

    def path(self, tool_id):
        return os.path.join(self.folder, tool_id + ".json")

    def get(self, tool_id):
        try:
            with open(self.path(tool_id), encoding="utf-8") as f:
                item = json.load(f)
        except FileNotFoundError:
            return None
        return None if item.get("removed") is True else item

    def group_sizes(self, group, scene_sizes):
        """같은 분류 공구들의 걸기 치수. tools.json(scene_sizes)과 등록된 공구 파일 둘 다 본다. 분류가 DB에 없으면 StoreError"""
        (rows,) = self.graph.run(("MATCH (g:Group {name: $group}) OPTIONAL MATCH (t:Tool)-[:IS_A]->(g) RETURN g.name, collect(t.name)",
                                  {"group": group}))
        if not rows:
            raise StoreError(f"DB에 없는 분류입니다: {group}")
        out = {}
        for name in rows[0][1]:
            item = self.get(name) or {}
            if name in scene_sizes or "hang" in item:
                out[name] = {**scene_sizes.get(name, {}), **item.get("hang", {})}
        return out

    def save(self, tool, scene_sizes=None, *, replace=False):
        """등록한다. (공구 파일에 쓴 내용). 틀린 값이 있거나 DB가 안 되면 StoreError이고 아무것도 남지 않는다."""
        bad = check(tool)
        if bad:
            raise StoreError("; ".join(bad))
        if not replace and (self.get(tool.id) is not None or self.graph.run(
                ("MATCH (t:Tool {name: $id}) RETURN t.name", {"id": tool.id}))[0]):
            raise StoreError(f"이미 있는 이름입니다: {tool.id}")
        hang, borrowed = fill(tool, self.group_sizes(tool.group, scene_sizes or {}))
        at = self.clock()
        props = {f"look_{k}": v for k, v in tool.look.items()}
        if tool.give:
            props["give"] = tool.give
        record = {**tool.item, "id": tool.id, "kind": tool.group, "ko": tool.ko, "hang": hang,
                  "look": dict(tool.look), "give": tool.give,
                  "borrowed": borrowed, "registered_at": at}
        os.makedirs(self.folder, exist_ok=True)
        temp = self.path(tool.id) + ".new"
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
            f.write("\n")
        try:
            self.graph.run((NEW_TOOL, {"id": tool.id, "group": tool.group, "ko": tool.ko, "at": at, "props": props}),
                           (ALIASES, {"id": tool.id, "aliases": list(tool.aliases)}),
                           (INHERIT, {"id": tool.id}))
        except Exception as error:
            os.remove(temp)
            raise StoreError(f"DB에 넣지 못해 등록하지 않았습니다: {error}") from error
        os.replace(temp, self.path(tool.id))
        return record

    def remove(self, tool_id, backup):
        """DB와 공구 파일에서 지운다. 지우기 전의 내용은 backup 폴더에 <id>_시각.json으로 남긴다. (남긴 파일). 없는 공구면 StoreError"""
        (rows,) = self.graph.run((FACTS, {"id": tool_id}))
        item = self.get(tool_id)
        os.makedirs(self.folder, exist_ok=True)
        if not rows and item is None:
            raise StoreError(f"없는 공구입니다: {tool_id}")
        props, group, aliases, jobs = rows[0] if rows else ({}, None, [], [])
        os.makedirs(backup, exist_ok=True)
        saved = os.path.join(backup, f"{tool_id}_{time.strftime('%m%d_%H%M%S', time.localtime(self.clock()))}.json")
        with open(saved, "w", encoding="utf-8") as f:
            json.dump({"tool": props, "group": group, "aliases": aliases, "needs": [j for j in jobs if j[0]], "item": item},
                      f, ensure_ascii=False, indent=2)
            f.write("\n")
        self.graph.run(*[(s, {"id": tool_id}) for s in REMOVE])
        # 파일을 지우지 않고 표시만 남긴다. 원래 있던 공구(tools.json, gt_voice.tools)도 음성과 걸기에서 빠진다
        with open(self.path(tool_id), "w", encoding="utf-8") as f:
            json.dump({"id": tool_id, "removed": True, "backup": saved}, f, ensure_ascii=False)
            f.write("\n")
        return saved
