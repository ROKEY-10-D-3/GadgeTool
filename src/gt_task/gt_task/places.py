"""후크 번호, 공구마다 정해 둔 자리, 지금 걸린 공구를 Neo4j에 둔다(docs/places.md). 로봇은 움직이지 않는다.

  python3 -m gt_task.places sync                     hooks.json의 후크를 DB에 맞춘다. 번호와 자리는 지우지 않는다
  python3 -m gt_task.places show                     지금 상태
  python3 -m gt_task.places home hammer 2 3          망치 자리를 2, 3번 후크로 정한다
  bin/rack-scan 스캔폴더 [--write]                    스캔에서 걸린 공구를 찾아 보여 주고, --write면 DB에 남긴다

모양과 좌표는 docs/scene의 파일이 원본이고, 번호와 자리와 걸린 공구는 DB가 원본이다."""
import argparse
import base64
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

from rclpy.logging import get_logger

from gt_control.rack import hang
from gt_voice.command import distinct_names
from gt_voice.tool_repo import snapshot
from gt_voice.tools import NAMES

log = get_logger("places")
SCENE = os.environ.get("GT_SCENE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../docs/scene")
FULL, EMPTY, UNKNOWN = "있음", "비어 있음", "확인 못 함"
STAND = "꽂이"                # 드라이버와 쇠줄을 꽂아 두는 곳. lies의 place로 적는다


class PlaceError(Exception):
    """사용자에게 그대로 보여 줄 이유"""


class NoRecord(PlaceError):
    """달라는 공구나 그 앞을 가린 공구가 어디 있는지 기록이 없다. 걸이판을 찍어 찾는 give_task라면 가져올 수 있다."""


def named(tool, after):
    """공구 이름에 받침에 맞는 조사를 붙인다. after: '은는', '이가', '을를'"""
    name = NAMES.get(tool, tool)
    return name + after[0 if (ord(name[-1]) - 0xAC00) % 28 else 1]


# 말 ----------------------------------------------------------------------------
KOREAN = {c: str(i + 1) for i, c in enumerate("일이삼사오육칠팔구")}
_NUM = "(?:[0-9]+|[일이삼사오육칠팔구])"
_NUMBERS = re.compile(f"{_NUM}(?:번(?:후크)?(?:하고|이랑|랑|과|와)?|하고|이랑|랑|과|와|{_NUM})*(?<=번)|{_NUM}(?:번|하고|이랑|랑|과|와|{_NUM})*번")
_PLEASE = "(?:놔|놓아|놔둬|둬|두어|줘|줄래|주세요|놔줘|놓아줘|둬줘|놔주세요|두세요|놓으세요|놔요|둬요|해|해줘|해줘요|해주세요|해놔|해둬|해두세요)?"
_PUT = "(?:놔|놓아|놔둬|둬|두어|놔줘|놓아줘|둬줘|놔주세요|두세요|놓으세요|놔요|둬요)"
# 걸이판을 부르는 말. "작업대 위에 놔줘"의 작업대는 책상이라, 걸거나 확인하라는 말에서만 걸이판으로 본다
RACK = "공구걸이대|공구걸이판|공구걸이|걸이대|걸이판|거치대|거치판|타공판|타공보드|페그보드|공구대|공구판|공구보드|작업판|걸이"
BENCH = "작업대"
_ON_RACK = re.compile(f"(?:{RACK}|{BENCH}(?=(?:에다가|에다|에)?(?:좀)?(?:[걸꽂꼽끼]|$)))(?:에다가|에다|에|의)?(?!있)")
_VERB = "걸어|걸쳐|꽂아|꼽아|끼워"      # 말한 방식이 달라도 뜻은 제자리에 두라는 것 하나다(stores.py)
_HANG = re.compile("(?:을|를|은|는|이|가|도|좀|이제|다시|사이|후크|연필꽂이|꽂이|자리|제자리|원래|로|에|에다|에다가)*"
                   f"(?:(?:{_VERB}|보관|정리){_PLEASE}|(?:갖다|가져다){_PUT}|(?:제자리|원래자리)(?:에|에다|에다가|로)(?:좀)?(?:{_PUT}|놓아주세요|넣어{_PLEASE}))")     # "갖다줘"는 달라는 말이다
_HOME = re.compile("(?:자리)?(?:을|를|은|는|이|가|도|좀|이제|앞으로)*(?:자리)?(?:은|는|를)?(?:후크)?(?:사이)?(?:후크)?(?:에|에다|에다가|로|으로)?"
                   f"(?:(?:{_VERB}|보관|정리|정){_PLEASE}|(?:갖다|가져다){_PUT}|둬|놔|이야|야|이다|입니다|이에요|예요)?")


def split(digits, known):
    """'23'이 있는 번호면 23번, 아니면 2번과 3번으로 읽는다."""
    return [int(digits)] if int(digits) in known or len(digits) == 1 else [int(d) for d in digits]


def understand(text, aliases, known, last=""):
    """걸이에 관한 말이면 (home, 공구, 번호들), (return, 공구, 번호들), (ask, 되물을 말, []). 아니면 None.
    "3번에 걸어줘"는 지금 거는 return, "앞으로"나 "자리는"이 붙거나 거는 말이 없으면 자리를 정하는 home이다.
    last는 방금 걸라고 한 공구다. "아니, 5번에 걸어"처럼 이름 없이 고칠 때 쓴다.
    aliases는 {별명: 공구 이름 집합}, known은 있는 후크 번호들. 모르는 말이 섞이면 None이라 gt_voice가 되묻는다."""
    whole = re.sub(r"[\W_]", "", text)
    if _NUMBERS.search(whole):
        whole = re.sub("^아니(?:야|요)?", "", whole)
    pattern = "|".join(map(re.escape, sorted((re.sub(r"\s", "", a) for a in aliases), key=len, reverse=True)))
    plain = {re.sub(r"\s", "", a): t for a, t in aliases.items()}
    found = re.findall(pattern, whole) if pattern else []
    rest = re.sub(pattern, "", whole) if pattern else whole
    tools = set().union(*(plain[f] for f in found))
    number = _NUMBERS.search(rest)
    if number:
        rest = _ON_RACK.sub("", rest[:number.start()], count=1) + rest[number.end():]
        tools = tools or ({last} if last else set())
        if not _HOME.fullmatch(rest) or not tools:
            return None
        keep = re.search("앞으로|자리[은는를]|정(?!리)", rest) or not re.search(f"{_VERB}|보관|정리|갖다|가져다|둬|놔", rest)
    else:
        rest = _ON_RACK.sub("", rest, count=1)
    if not number and not _HANG.fullmatch(rest) or number and keep and re.search(r"[?？]\W*$", text) or re.search(rf"(?:놔|놓아|넣어|정리|{_VERB})\s*[?？]\W*$", text):      # 걸까 묻는 말
        return None
    if len(tools) > 1:
        if any(len(plain[f]) > 1 for f in found):
            return "ask", f"{distinct_names(tools, plain)} 중 어느 것을 걸까요?", []
        return "ask", "공구 하나씩 말해 주세요.", []
    if number:
        digits = re.findall("[0-9]+", "".join(KOREAN.get(c, c) for c in re.sub("이랑", " ", number.group())))
        nos = list(dict.fromkeys(n for d in digits for n in split(d, known)))
        missing = [n for n in nos if n not in known]
        if missing:
            return "ask", f"{missing[0]}번 후크는 없어요. 있는 번호는 {', '.join(map(str, sorted(known)))}번이에요.", []
        return "home" if keep else "return", tools.pop(), nos
    if not tools:
        return "ask", "어떤 공구를 걸까요?", []
    return "return", tools.pop(), []


# 규칙 --------------------------------------------------------------------------
def revision(folder):
    return sha256(b"\0".join([*((Path(folder) / f).read_bytes() for f in ("hooks.json", "scene.json")), hang.stamp(folder)])).hexdigest()


def hook_id(row, cols):
    return f"r{row}c{cols[0]}-{cols[1]}"


class Board:
    """후크의 모양과 치수로 걸 수 있는지 판단한다. DB가 없어도 된다."""

    def __init__(self, folder=SCENE):
        self.folder, self.version = Path(folder), revision(folder)
        self.rack, self.sizes = hang.load(folder)
        with open(os.path.join(folder, "hooks.json")) as f:
            self.rows = json.load(f)["hooks"]
        with open(os.path.join(folder, "scene.json")) as f:
            scene = json.load(f)
        if self.version != revision(folder):
            raise PlaceError("걸이판을 읽는 동안 파일이 바뀌었어요.")
        self.scan, self.grid = scene["source"], scene["holes"]["list"]
        self.holes = [h["xyz"] for h in self.grid]
        self.facts = {"rows": max(h["row"] for h in self.grid) + 1, "cols": max(h["col"] for h in self.grid) + 1,
                      "pitch": scene["holes"]["pitch"], "lean": scene["rack"]["lean"], "point": scene["rack"]["point"],
                      "low": scene["rack"]["low"], "high": scene["rack"]["high"]}
        self.hooks = {}
        for row, shape in zip(self.rows, self.rack.hooks):
            self.hooks[hook_id(row["row"], row["cols"])] = {
                "row": row["row"], "cols": row["cols"], "kind": row["type"], "xyz": [round(float(v), 1) for v in shape[1]], "shape": shape}
        # 로봇이 볼 때 위에서부터, 왼쪽에서 오른쪽으로
        self.order = sorted(self.hooks, key=lambda i: (self.hooks[i]["row"], self.hooks[i]["cols"][0]))

    def fit(self, tool, ids):
        """(걸 수 있는지, 여유, 방법, 설명). 치수를 모르는 공구는 걸 수 있는지가 None이다."""
        ways = [k for k in self.sizes if k == tool or k == tool + "_small"]
        if not ways:
            return None, None, "", "공구 치수를 재지 않아 걸리는지 알 수 없습니다"
        ids = sorted(ids, key=self.order.index)
        best = None
        for key in ways:
            size, need = self.sizes[key], 2 if self.sizes[key]["way"] == "head" else 1
            if len(ids) != need:
                got = (False, None, key, "후크 하나에 거는 공구입니다" if need == 1 else "머리를 얹는 공구라 이웃한 후크 두 개가 필요합니다")
            else:
                shapes = [self.hooks[i]["shape"] for i in ids]
                if need == 2 and abs((shapes[0][1] - shapes[1][1]) @ self.rack.u) > 5:
                    got = (False, None, key, "두 후크의 높이가 다릅니다")
                else:
                    f = hang.fit(size, shapes)
                    got = (f.ok, round(float(f.margin), 1), key, f.why)
            if best is None or (got[0], got[1] or -1e3) > (best[0], best[1] or -1e3):
                best = got
        return best

    def choices(self, tool):
        """걸 수 있는 [(후크들, 여유, 방법)]. 여유가 큰 것부터"""
        order = [[i] for i in self.order] + [[a, b] for a, b in zip(self.order, self.order[1:])]
        out = [(ids, *self.fit(tool, ids)[1:3]) for ids in order if self.fit(tool, ids)[0]]
        return sorted(out, key=lambda o: -o[1])


# DB ---------------------------------------------------------------------------
class Graph:
    """Neo4j HTTP API. 한 번에 보낸 문장은 모두 되거나 모두 안 된다."""

    def __init__(self, url=None, password=None):
        self.url = (url or os.environ.get("NEO4J_HTTP_URL", "http://localhost:7474")) + "/db/neo4j/tx/commit"
        token = base64.b64encode(f"neo4j:{password or os.environ.get('NEO4J_PASSWORD', '')}".encode()).decode()
        self.headers = {"Authorization": f"Basic {token}", "Content-Type": "application/json"}

    def run(self, *statements):
        body = json.dumps({"statements": [{"statement": s, "parameters": p} for s, p in statements]}).encode()
        for wait in (0.1, 0.3, None):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, body, self.headers), timeout=3.0) as r:
                    reply = json.load(r)
            except (OSError, ValueError) as error:
                why = "비밀번호가 맞지 않습니다" if getattr(error, "code", 0) == 401 else "Neo4j가 켜져 있는지 확인하세요"
                raise PlaceError(f"DB에 연결하지 못했습니다. {why}.") from error
            # 둘이 함께 쓰다 서로 기다리면(deadlock) Neo4j가 한쪽을 통째로 물린다. 아무것도 안 써졌으므로 잠깐 뒤에 다시 보낸다
            if wait is None or not reply["errors"] or not reply["errors"][0].get("code", "").startswith("Neo.TransientError.Transaction"):
                break
            time.sleep(wait)
        if reply["errors"]:
            raise PlaceError(f"DB 오류: {reply['errors'][0]['message'][:200]}")
        return [[d["row"] for d in r["data"]] for r in reply["results"]]


LEFT = """MATCH (t:Tool {name: $tool})-[:HANGS_ON]->(h:Hook)
OPTIONAL MATCH (other:Tool)-[r:HANGS_ON]->(h) WHERE other <> t
SET r.depth = 0, h.state = CASE WHEN r IS NULL THEN $state ELSE $full END, h.checked_at = $at"""
CLEAR_HANGS = "MATCH (t:Tool {name: $tool})-[r:HANGS_ON|LIES_ON|BLOCKS]-() DELETE r"
HANG_ON = """MATCH (t:Tool {name: $tool}) UNWIND $ids AS id MATCH (k:Hook {id: id})
MERGE (t)-[h:HANGS_ON]->(k) SET h.seen_at = $at, h.by = $by, h.depth = CASE WHEN id IN $outer THEN 1 ELSE 0 END"""
BLOCK = """MATCH (a:Tool {name: $front}), (b:Tool {name: $back})
WHERE NOT EXISTS { MATCH (b)-[:BLOCKS*1..]->(a) }
MERGE (a)-[r:BLOCKS]->(b) SET r.how = $how, r.by = $by, r.seen_at = $at RETURN a.name"""


# 구멍 번호를 1부터 세던 DB를 0부터로 한 번만 바꾼다. 새 id가 다른 후크의 옛 id와 같을 수 있어 옛 id부터 비운다.
OLD_IDS = "MATCH (k:Rack {name: 'main'}) WHERE k.first_hole IS NULL MATCH (h:Hook) WHERE h.row IS NOT NULL SET h.id = 'old ' + h.id"
FROM_ZERO = """MATCH (k:Rack {name: 'main'}) WHERE k.first_hole IS NULL MATCH (h:Hook) WHERE h.row IS NOT NULL
SET h.row = h.row - 1, h.cols = [c IN h.cols | c - 1]
SET h.id = 'r' + toString(h.row) + 'c' + toString(h.cols[0]) + '-' + toString(h.cols[1])"""


class Places:
    def __init__(self, graph=None, board=None):
        self.graph, self.board = graph or Graph(), board or Board()

    def sync(self, edit=None):
        """파일의 후크를 DB에 맞춘다. 있던 번호는 두고 새 후크만 다음 번호를 받는다. 없어진 후크는 active=false로 남긴다."""
        b = self.board
        *_, old = self.graph.run((OLD_IDS, {}), (FROM_ZERO, {}), ("MATCH (k:Rack {name: 'main'}) SET k.first_hole = 0", {}), ("MATCH (h:Hook) RETURN h.id, h.no", {}))
        number = {i: n for i, n in old if i in b.hooks and n is not None}
        rename = []
        if edit:
            # 번호와 HOME이 같은 노드에 남도록 id만 바꾼다. 서로 자리를 바꿔도 되게 먼저 비운다.
            # 응답만 끊겨 같은 저장을 다시 맞추는 경우 두 번 옮기지 않는다.
            number = edit["numbers"]
            rename = [
                ("""MATCH (k:Rack {name: 'main'}) WHERE coalesce(k.hook_edit, '') <> $token
                    UNWIND $clear AS id MATCH (h:Hook {id: id}) SET h.id = $token + id""", edit),
                ("""UNWIND $moves AS m MATCH (h:Hook) WHERE h.id = $token + m.src SET h.id = m.dest""", edit),
                ("MATCH (k:Rack {name: 'main'}) SET k.hook_edit = $token, k.hooks_kept = $kept", dict(edit, kept=b.order))]
        free = (n for n in range(1, 1000) if n not in number.values())
        rows = [{"id": i, "no": number.get(i) or next(free), **{k: b.hooks[i][k] for k in ("row", "cols", "kind", "xyz")}} for i in b.order]
        holes = [{"id": f"r{h['row']}c{h['col']}", **h} for h in b.grid]
        plugs = [{"hook": r["id"], "hole": f"r{r['row']}c{c}"} for r in rows for c in r["cols"]]
        size = {"bent": {"rod": hang.ROD, "reach": hang.REACH, "rise": hang.RISE}, "straight": {"rod": hang.ROD, "reach": hang.FLAT, "rise": 0.0}}
        names = list(NAMES)
        ways, sizes, gone = self._tool_rows(names)
        if snapshot().source == "copy":                      # 사본은 옛것일 수 있다. 그사이 지운 공구를 되살리거나 고친 치수를 되돌리지 않는다
            log.warning("MongoDB에 닿지 않아 후크만 맞춥니다. 공구 이름과 치수는 DB에 있는 것을 그대로 둡니다.")
            names, sizes = [], []
        for label, key in (("Tool", "name"), ("Hook", "id"), ("Rack", "name"), ("Place", "name"), ("Hole", "id")):      # 제약은 따로 보내야 한다
            self.graph.run((f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE", {}))
        self.graph.run(
            ("UNWIND $names AS n MERGE (:Tool {name: n})", {"names": names}),
            ("UNWIND $rows AS r MATCH (t:Tool {name: r.tool}) SET t += $gone SET t += r.size", {"rows": sizes, "gone": gone}),
            ("MERGE (r:Rack {name: 'main'}) SET r.scan = $scan, r.normal = $n, r.first_hole = 0, r += $facts",
             {"scan": b.scan, "n": b.rack.n.tolist(), "facts": b.facts}),
            *rename,
            ("MATCH (h:Hook) WHERE NOT h.id IN $ids SET h.active = false, h.no = null", {"ids": b.order}),
            ("""UNWIND $rows AS r MERGE (h:Hook {id: r.id}) SET h.no = r.no, h.row = r.row, h.cols = r.cols, h.kind = r.kind,
                h.xyz = r.xyz, h.scan = $scan, h.active = true, h.state = coalesce(h.state, $unknown)
                WITH h MATCH (k:Rack {name: 'main'}) MERGE (h)-[:ON]->(k)""", {"rows": rows, "scan": b.scan, "unknown": UNKNOWN}),
            ("MATCH (o:Hole) WHERE NOT o.id IN $ids DETACH DELETE o", {"ids": [h["id"] for h in holes]}),
            ("""MATCH (k:Rack {name: 'main'}) UNWIND $rows AS r MERGE (o:Hole {id: r.id})
                SET o.row = r.row, o.col = r.col, o.xyz = r.xyz MERGE (o)-[:OF]->(k)""", {"rows": holes}),
            ("MATCH (:Hook)-[r:PLUGGED_IN]->(:Hole) DELETE r", {}),
            ("UNWIND $rows AS r MATCH (h:Hook {id: r.hook}), (o:Hole {id: r.hole}) CREATE (h)-[:PLUGGED_IN]->(o)", {"rows": plugs}),
            ("UNWIND $rows AS r MATCH (h:Hook {id: r.id}) SET h += r.size", {"rows": [{"id": r["id"], "size": size[r["kind"]]} for r in rows]}),
            ("MATCH (:Tool)-[c:CAN_HANG_ON]->(:Hook) DELETE c", {}),
            ("""UNWIND $rows AS r MATCH (t:Tool {name: r.tool}), (h:Hook {id: r.id})
                CREATE (t)-[:CAN_HANG_ON {pair: r.pair, margin: r.margin, way: r.way}]->(h)""", {"rows": ways}))
        return self.state()

    def _tool_rows(self, names):
        """(걸 수 있는 후크들, 치수들, 먼저 비울 치수 항목). 치수의 원본은 MongoDB이고 Neo4j에는 화면에서 보려고 베껴 둔다. 작은 렌치(wrench_small)는 wrench에 small_hole처럼 적는다"""
        b = self.board
        ways = [{"tool": t, "id": i, "pair": "+".join(ids), "margin": m, "way": w} for t in names for ids, m, w in b.choices(t) for i in ids]
        sizes = [{"tool": t, "size": {**b.sizes.get(t, {}), **{f"small_{k}": v for k, v in b.sizes.get(t + "_small", {}).items()}}} for t in names]
        # 치수 항목만 비운다. 사람이 Tool에 넣은 다른 값은 그대로 둔다
        return ways, sizes, dict.fromkeys({k for size in b.sizes.values() for k in size} | {k for r in sizes for k in r["size"]})

    def sync_tool(self, tool):
        """공구 하나의 치수와 걸 수 있는 후크만 DB에 맞춘다. 후크 목록은 바꾸지 않는다. 못 맞췄으면 까닭을 돌려준다."""
        if {h["id"] for h in self.state()["hooks"]} != set(self.board.hooks):
            return "이 PC의 후크 목록(hooks.json)이 DB와 달라 걸 수 있는 후크를 계산하지 않았습니다. 후크 목록을 맞춘 뒤 다시 하세요"
        ways, sizes, gone = self._tool_rows([tool])
        self.graph.run(("UNWIND $rows AS r MATCH (t:Tool {name: r.tool}) SET t += $gone SET t += r.size", {"rows": sizes, "gone": gone}),
                       ("MATCH (:Tool {name: $tool})-[c:CAN_HANG_ON]->(:Hook) DELETE c", {"tool": tool}),
                       ("""UNWIND $rows AS r MATCH (t:Tool {name: r.tool}), (h:Hook {id: r.id})
                CREATE (t)-[:CAN_HANG_ON {pair: r.pair, margin: r.margin, way: r.way}]->(h)""", {"rows": ways}))
        return ""

    def state(self):
        hooks, homes, hung, lying, blocks = self.graph.run(
            ("MATCH (h:Hook) WHERE h.active RETURN h.id, h.no, h.kind, h.row, h.cols, h.xyz, h.state, h.checked_at ORDER BY h.no", {}),
            ("MATCH (t:Tool)-[:HOME]->(h:Hook) RETURN t.name, h.id, h.active, h.no ORDER BY h.no", {}),
            ("MATCH (t:Tool)-[r:HANGS_ON]->(h:Hook) RETURN t.name, h.id, r.seen_at, r.by, coalesce(r.depth, 0) AS depth ORDER BY depth", {}),
            ("MATCH (t:Tool)-[r:LIES_ON]->(p:Place) RETURN t.name, p.name, r.seen_at, r.by", {}),
            ("MATCH (a:Tool)-[r:BLOCKS]->(b:Tool) RETURN a.name, b.name, r.how, r.seen_at, r.by", {}))
        out = {"hooks": [dict(zip(("id", "no", "kind", "row", "cols", "xyz", "state", "checked_at"), h), tools=[]) for h in hooks],
               "blocks": [dict(zip(("front", "back", "how", "seen_at", "by"), r)) for r in blocks],
               "homes": {}, "lost": [], "lying": [dict(zip(("tool", "place", "seen_at", "by"), r)) for r in lying]}
        by = {h["id"]: h for h in out["hooks"]}
        for tool, i, active, _ in homes:
            (out["homes"].setdefault(tool, []) if active else out["lost"]).append(i if active else tool)
        for tool, i, at, who, depth in hung:
            if i in by:
                by[i]["tools"].append({"tool": tool, "seen_at": at, "by": who, "depth": depth})
        return out

    def saw_hooks(self, at, gone, new, hidden=()):
        """걸이판 사진에서 본 후크를 남긴다. 목록은 사람이 저장하라고 할 때만 바뀐다. new는 [(행, (왼쪽 열, 오른쪽 열))], hidden은 공구에 가려 못 본 것"""
        self.graph.run(("MATCH (k:Rack {name: 'main'}) SET k.look_at = $at, k.look_gone = $gone, k.look_new = $new, k.look_hidden = $hidden",
                        {"at": at, "gone": sorted(gone), "new": [hook_id(r, c) for r, c in new], "hidden": sorted(hidden)}))

    def looked(self):
        """마지막으로 본 후크 {"at", "gone", "new", "hidden"}. 없으면 None"""
        [rows] = self.graph.run(("MATCH (k:Rack {name: 'main'}) RETURN k.look_at, k.look_gone, k.look_new, k.look_hidden", {}))
        return dict(zip(("at", "gone", "new", "hidden"), rows[0])) if rows and rows[0][0] else None

    def chosen_hooks(self):
        """사람이 저장한 후크 목록(hooks.json의 모양). DB가 그 뒤에 다른 목록으로 바뀌었으면 None"""
        [kept], hooks = self.graph.run(("MATCH (k:Rack {name: 'main'}) RETURN k.hooks_kept", {}),
                                       ("MATCH (h:Hook) WHERE h.active RETURN h.id, h.row, h.cols, h.kind ORDER BY h.row, h.cols[0]", {}))
        if not kept or not kept[0] or sorted(kept[0]) != sorted(h[0] for h in hooks):
            return None
        return [{"row": r, "cols": c, "type": k} for _, r, c, k in hooks]

    def save(self, by):
        """지금 아는 걸이판 상태를 따로 남긴다. 나중에 비교하거나 그때대로 정리할 때 쓴다."""
        hooks = [{"id": h["id"], "state": h["state"], "tools": [t["tool"] for t in h["tools"]], "checked_at": h["checked_at"]} for h in self.state()["hooks"]]
        if not any(h["tools"] or h["state"] != UNKNOWN for h in hooks):
            raise PlaceError("걸이판에 무엇이 있는지 아직 몰라 저장할 것이 없어요. 스캔하거나 화면에서 먼저 알려 주세요.")
        self.graph.run(("""MATCH (k:Rack {name: 'main'}) CREATE (s:Snapshot {at: $at, by: $by})-[:OF]->(k)
            WITH s UNWIND $hooks AS r MATCH (h:Hook {id: r.id})
            CREATE (s)-[:SAW {state: r.state, tools: r.tools, checked_at: r.checked_at}]->(h)""", {"at": time.time(), "by": by, "hooks": hooks}))

    def saved(self):
        """마지막으로 저장한 상태 {"at", "hooks": {후크: {"state", "tools"}}}. 없으면 None"""
        [rows] = self.graph.run(("""MATCH (s:Snapshot) WITH s ORDER BY s.at DESC LIMIT 1
            MATCH (s)-[r:SAW]->(h:Hook) RETURN s.at, h.id, r.state, r.tools""", {}))
        return {"at": rows[0][0], "hooks": {i: {"state": state, "tools": tools} for _, i, state, tools in rows}} if rows else None

    def ids(self, nos):
        table = {h["no"]: h["id"] for h in self.state()["hooks"]}
        for n in nos:
            if n not in table:
                raise PlaceError(f"{n}번 후크는 없습니다.")
        return [table[n] for n in dict.fromkeys(nos)]

    def renumber(self, hook, no):
        """후크의 번호를 바꾼다. 쓰던 번호면 서로 바꾼다."""
        hooks = {h["id"]: h["no"] for h in self.state()["hooks"]}
        if hook not in hooks or type(no) is not int or not 1 <= no <= 99:
            raise PlaceError("후크나 번호가 잘못되었습니다. 번호는 1부터 99까지입니다.")
        other = next((i for i, n in hooks.items() if n == no and i != hook), None)
        rows = [{"id": hook, "no": no}] + ([{"id": other, "no": hooks[hook]}] if other else [])
        self.graph.run(("UNWIND $rows AS r MATCH (h:Hook {id: r.id}) SET h.no = r.no", {"rows": rows}))

    def set_home(self, tool, ids):
        """공구의 자리를 정한다. ids가 비면 자리를 지운다. 걸리지 않거나 다른 공구의 자리면 PlaceError. 설명을 돌려준다."""
        if tool not in NAMES:
            raise PlaceError("모르는 공구입니다.")
        ids = list(dict.fromkeys(ids))
        if any(i not in self.board.hooks for i in ids) or len(ids) > 2:
            raise PlaceError("후크는 있는 것 가운데 두 개까지 고를 수 있습니다.")
        why = ""
        if ids:
            ok, margin, _, text = self.board.fit(tool, ids)
            if ok is False:
                raise PlaceError(f"{named(tool, '은는')} 그 자리에 걸 수 없습니다. {text}.")
            taken = [t for t, h in self.state()["homes"].items() if t != tool and set(h) & set(ids)]
            if taken:
                raise PlaceError(f"그 후크는 {NAMES.get(taken[0], taken[0])} 자리입니다. 먼저 {NAMES.get(taken[0], taken[0])} 자리를 바꿔 주세요.")
            why = text if ok is None else f"여유 ±{margin}mm"
        self.graph.run(("MATCH (t:Tool {name: $tool}) OPTIONAL MATCH (t)-[r:HOME]->() DELETE r", {"tool": tool}),
                       ("MATCH (t:Tool {name: $tool}) UNWIND $ids AS id MATCH (h:Hook {id: id}) MERGE (t)-[r:HOME]->(h) SET r.set_at = $at",
                        {"tool": tool, "ids": ids, "at": time.time()}))
        return why

    def set_homes(self, homes, dropped=()):
        """기준 배치를 한 번에 바꾼다. homes는 {공구: 후크들}, dropped는 자리를 지울 공구들. 나머지 공구의 자리는 둔다."""
        rows = [{"tool": t, "ids": ids} for t, ids in homes.items()]
        self.graph.run(("MATCH (t:Tool)-[r:HOME]->() WHERE t.name IN $tools DELETE r", {"tools": [*homes, *dropped]}),
                       ("UNWIND $rows AS row MATCH (t:Tool {name: row.tool}) UNWIND row.ids AS id MATCH (h:Hook {id: id}) MERGE (t)-[r:HOME]->(h) SET r.set_at = $at",
                        {"rows": rows, "at": time.time()}))

    def ready(self, tool, at=()):
        """걸어 달라는 말에 쓸 후크 번호들. at은 이번에만 걸 후크들이다. 자리가 없거나 다른 공구가 걸려 있으면 PlaceError"""
        now = self.state()
        ids, name = list(at) or now["homes"].get(tool, []), NAMES.get(tool, tool)
        if not ids:
            raise PlaceError(f"{name} 자리가 아직 없어요. \"앞으로 {name} 2번에 걸어 놔\"처럼 먼저 정해 주세요.")
        if not set(ids) <= set(self.board.hooks):
            raise PlaceError("DB의 후크가 지금 파일과 달라요. python3 -m gt_task.places sync를 먼저 해 주세요.")
        ok, _, _, why = self.board.fit(tool, ids)
        if not ok:
            raise PlaceError(f"{named(tool, '을를')} 그 자리에 걸 수 있는지 확인되지 않았어요. {why}.")
        by = {h["id"]: h for h in now["hooks"]}
        for i in ids:
            for t in by[i]["tools"]:
                raise PlaceError(f"{named(tool, '은는')} 이미 {by[i]['no']}번에 걸려 있어요." if t["tool"] == tool
                                 else f"{by[i]['no']}번에 {named(t['tool'], '이가')} 걸려 있어요. 먼저 치워 주세요.")
            if by[i]["state"] == FULL:
                raise PlaceError(f"{by[i]['no']}번에 모르는 물건이 있어요. 먼저 확인해 주세요.")
        return [by[i]["no"] for i in ids]

    def blocks(self, front, back, how, by, at=None):
        if front not in NAMES or back not in NAMES or how not in ("hook", "front", "table"):
            raise PlaceError("공구나 가리는 방법이 잘못되었습니다.")
        if front == back:
            raise PlaceError("공구가 자기 자신을 가릴 수 없습니다.")
        [rows] = self.graph.run((BLOCK, {"front": front, "back": back, "how": how, "by": by, "at": time.time() if at is None else at}))
        if not rows:
            raise PlaceError("가림 관계가 순환하거나 DB에 공구가 없습니다.")

    def unblock(self, front, back):
        self.graph.run(("MATCH (:Tool {name: $front})-[r:BLOCKS]->(:Tool {name: $back}) DELETE r", {"front": front, "back": back}))

    def take_plan(self, tool):
        """목표까지 이어지는 각 경로의 첫 두 공구를 모아 앞 공구부터 정렬한다."""
        [pairs] = self.graph.run(("""MATCH p = (:Tool)-[:BLOCKS*1..]->(:Tool {name: $tool})
            RETURN DISTINCT nodes(p)[0].name AS front, nodes(p)[1].name AS back ORDER BY front, back""", {"tool": tool}))
        order = TopologicalSorter()
        order.add(tool)
        for front, back in pairs:
            order.add(back, front)
        try:
            tools = list(order.static_order())
        except CycleError:
            raise PlaceError("가림 관계가 순환합니다. 앞뒤를 다시 확인해 주세요.") from None
        if len(tools) > 4:
            raise PlaceError("목표까지 공구가 4개를 넘습니다. 앞 공구를 먼저 치워 주세요.")

        now = self.state()
        free = {h["id"] for h in now["hooks"] if h["state"] == EMPTY and not h["tools"]}
        plan = []
        for name in tools:
            hung = [(h["id"], t["seen_at"]) for h in now["hooks"] for t in h["tools"] if t["tool"] == name]
            times = [at for _, at in hung] or [r["seen_at"] for r in now["lying"] if r["tool"] == name and r["place"] in ("책상", "table")]
            if not times:
                raise NoRecord(f"{NAMES.get(name, name)} 위치를 모릅니다. 걸려 있으면 화면의 걸이판에서 알려 주세요.")
            step = {"tool": name, "from": [i for i, _ in hung], "to": "table"}
            if any(at is None or time.time() - at >= 600 for at in times):
                step["recheck"] = True
            if name != tool:
                reserved = {i for t, ids in now["homes"].items() if t != name for i in ids}
                for ids, _, _ in self.board.choices(name):
                    if set(ids) <= free - reserved:
                        step["to"] = ids
                        free.difference_update(ids)
                        break
            plan.append(step)
        return plan

    def hung(self, tool, ids, by, at=None, *, front=False):
        """앞에 겹쳐 걸린 것을 사람이 확인했을 때만 front=True. ids가 비면 걸려 있지 않다."""
        ids = list(dict.fromkeys(ids))
        if tool not in NAMES or len(ids) > 2 or any(i not in self.board.hooks for i in ids):
            raise PlaceError("공구나 후크가 잘못되었습니다. 후크는 두 개까지입니다.")
        if len(ids) > 1 and (sizes := [v["way"] for k, v in self.board.sizes.items() if k in (tool, tool + "_small")]) and "head" not in sizes:
            raise PlaceError(f"{named(tool, '은는')} 후크 하나에 거는 공구예요. 후크를 하나만 골라 주세요.")      # 이렇게 적히면 다른 공구까지 못 가져온다
        at = time.time() if at is None else at
        outer, backs = [], set()
        for h in self.state()["hooks"]:
            if h["id"] not in ids:
                continue
            other = [t["tool"] for t in h["tools"] if t["tool"] != tool]
            if len(other) >= 2:
                raise PlaceError("한 후크에는 공구 두 개까지만 걸 수 있습니다.")
            if other:
                if front is not True:
                    raise PlaceError(f"그 후크에는 {named(other[0], '이가')} 걸려 있습니다. 먼저 {named(other[0], '을를')} 걸려 있지 않다고 해 주세요.")
                outer.append(h["id"])
                backs.update(other)
        self.graph.run((LEFT, {"tool": tool, "state": EMPTY, "full": FULL, "at": at}), (CLEAR_HANGS, {"tool": tool}),
                       (HANG_ON, {"tool": tool, "ids": ids, "at": at, "by": by, "outer": outer}),
                       ("MATCH (h:Hook) WHERE h.id IN $ids SET h.state = $full, h.checked_at = $at", {"ids": ids, "full": FULL, "at": at}),
                       *((BLOCK, {"front": tool, "back": back, "how": "hook", "by": by, "at": at}) for back in backs))

    def empty(self, hook):
        """그 후크만 비었다고 확인했다. 두 후크에 걸쳤던 공구도 위치를 모르게 된다."""
        if not isinstance(hook, str) or hook not in self.board.hooks:
            raise PlaceError("없는 후크입니다.")
        at = time.time()
        self.graph.run(("""MATCH (h:Hook {id: $id}) WHERE h.active
            SET h.state = $empty, h.checked_at = $at
            WITH h MATCH (t:Tool)-[:HANGS_ON]->(h)
            WITH h, collect(t) AS gone
            UNWIND gone AS t
            OPTIONAL MATCH (t)-[:HANGS_ON]->(k:Hook) WHERE k <> h
            OPTIONAL MATCH (other:Tool)-[r:HANGS_ON]->(k) WHERE NOT other IN gone
            SET r.depth = 0, k.state = CASE WHEN r IS NULL THEN $unknown ELSE $full END, k.checked_at = $at
            WITH DISTINCT t MATCH (t)-[link:HANGS_ON|LIES_ON|BLOCKS]-()
            WITH DISTINCT link DELETE link""", {"id": hook, "empty": EMPTY, "unknown": UNKNOWN, "full": FULL, "at": at}))

    def lost(self, tool, ids):
        """옮기다 실패해 공구가 어디 있는지 모를 때. 걸려던 후크도 비었다고 하지 않는다."""
        if not isinstance(tool, str) or tool not in NAMES:
            raise PlaceError("모르는 공구입니다.")
        at = time.time()
        self.graph.run((LEFT, {"tool": tool, "state": UNKNOWN, "full": FULL, "at": at}), (CLEAR_HANGS, {"tool": tool}),
                       ("MATCH (h:Hook) WHERE h.id IN $ids SET h.state = $unknown, h.checked_at = $at", {"ids": ids, "unknown": UNKNOWN, "at": at}))

    def hung_unseen(self, tool, ids, by):
        """걸고 돌아왔지만 걸린 것을 보지는 못했다. 자리는 적되 후크는 확인 못 함으로 두어, 다음에 뺄 때 묻고 카메라로 잰다."""
        ids = list(dict.fromkeys(ids))
        if tool not in NAMES or not ids or len(ids) > 2 or any(i not in self.board.hooks for i in ids):
            raise PlaceError("공구나 후크가 잘못되었습니다. 후크는 두 개까지입니다.")
        at = time.time()
        self.graph.run((LEFT, {"tool": tool, "state": EMPTY, "full": FULL, "at": at}), (CLEAR_HANGS, {"tool": tool}),
                       (HANG_ON, {"tool": tool, "ids": ids, "at": at, "by": by, "outer": []}),
                       ("MATCH (h:Hook) WHERE h.id IN $ids SET h.state = $unknown, h.checked_at = $at", {"ids": ids, "unknown": UNKNOWN, "at": at}))

    def lies(self, tool, place, by, at=None, left=UNKNOWN):
        """책상처럼 후크가 아닌 곳에서 봤을 때. left는 걸려 있던 후크의 새 상태"""
        if not isinstance(tool, str) or tool not in NAMES:
            raise PlaceError("모르는 공구입니다.")
        at = time.time() if at is None else at
        self.graph.run((LEFT, {"tool": tool, "state": left, "full": FULL, "at": at}), (CLEAR_HANGS, {"tool": tool}),
                       ("MATCH (t:Tool {name: $tool}) MERGE (p:Place {name: $place}) MERGE (t)-[r:LIES_ON]->(p) SET r.seen_at = $at, r.by = $by",
                        {"tool": tool, "place": place, "by": by, "at": at}))

    def record(self, seen):
        """rack_scan의 결과 {"at": 찍은 시각, "tools": {공구: 후크들}, "hooks": {후크: 상태}}를 한 번에 남긴다.
        확인 못 한 후크는 전에 알던 것을 지우지 않는다. 비어 있는 것을 확인한 후크의 공구만 지운다. 더 새로운 기록은 덮지 않는다."""
        at, by, work = seen["at"], "스캔", []
        changed = {i for i, state in seen["hooks"].items() if state != UNKNOWN}
        used = [i for ids in seen["tools"].values() for i in ids]
        if len(used) != len(set(used)):
            raise PlaceError("겹쳐 걸린 공구는 사람이 앞뒤를 확인해 주세요.")
        newer, locations = self.graph.run(
            ("MATCH (h:Hook) WHERE h.checked_at > $at RETURN count(h)", {"at": at}),
            ("MATCH (t:Tool)-[r:HANGS_ON|LIES_ON]->(h) RETURN t.name, CASE WHEN h:Hook THEN h.id END, r.seen_at", {}))
        if newer[0][0] or any(ts is not None and ts > at and (tool in seen["tools"] or i in changed) for tool, i, ts in locations):
            raise PlaceError("이 스캔보다 나중에 확인한 기록이 있어 덮지 않았습니다.")
        for tool in seen["tools"]:
            work.append((LEFT, {"tool": tool, "state": UNKNOWN, "full": FULL, "at": at}))
        for hook, state in seen["hooks"].items():
            if hook in changed:
                work.append(("MATCH (t:Tool)-[r:HANGS_ON]->(:Hook {id: $id}) OPTIONAL MATCH (t)-[b:BLOCKS]-() DELETE r, b", {"id": hook}))
            work.append(("MATCH (h:Hook {id: $id}) SET h.state = $state, h.checked_at = $at", {"id": hook, "state": state, "at": at}))
        for tool, ids in seen["tools"].items():
            work += [(CLEAR_HANGS, {"tool": tool}), (HANG_ON, {"tool": tool, "ids": ids, "at": at, "by": by, "outer": []})]
        self.graph.run(*work)


def words(state):
    no = {h["id"]: h["no"] for h in state["hooks"]}
    when = lambda t: time.strftime("%m-%d %H:%M", time.localtime(t)) if t else "확인한 적 없음"
    out = [f"{h['no']}번 {'휜' if h['kind'] == 'bent' else '곧은'} 후크({h['row']}행 {h['cols'][0]}-{h['cols'][1]}열): "
           + (", ".join(NAMES.get(t["tool"], t["tool"]) for t in h["tools"]) or h["state"]) + f", {when(h['checked_at'])}" for h in state["hooks"]]
    out += [f"{NAMES.get(t, t)} 자리: {', '.join(str(no[i]) for i in ids)}번" for t, ids in state["homes"].items()]
    return out + [f"{NAMES.get(r["tool"], r["tool"])}: {r['place']}에 있음({r['by']}, {when(r['seen_at'])})" for r in state["lying"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("sync", "show", "home", "scan"))
    p.add_argument("rest", nargs="*")
    p.add_argument("--write", action="store_true")
    p.add_argument("--tools", help="scan: rack_scan이 만든 tools.json")
    a = p.parse_args()
    try:
        if a.what == "scan":
            from gt_vision.rack_scan import judge
            board = Board()
            found = None
            if a.tools:
                with open(a.tools) as f:
                    found = json.load(f)
            seen = judge(a.rest[0], board, found)
            log.info(f"찍은 시각 {time.strftime('%m-%d %H:%M', time.localtime(seen['at']))}, 공구 {seen['tools'] or '없음'}, 후크 {seen['hooks']}")
            for note in seen["notes"]:
                log.info(note)
            if not a.write:
                return
            places = Places(board=board)
            places.sync()
            places.record(seen)
        else:
            places = Places()
            if a.what == "sync":
                places.sync()
            elif a.what == "home":
                log.info(places.set_home(a.rest[0], places.ids([int(n) for n in a.rest[1:]])) or "자리를 지웠습니다")
        for line in words(places.state()):
            log.info(line)
    except (PlaceError, IndexError, ValueError, OSError) as error:
        log.error(str(error))
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
