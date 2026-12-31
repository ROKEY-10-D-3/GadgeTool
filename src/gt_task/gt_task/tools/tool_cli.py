"""공구를 보고, 등록하고, 고치고, 지우고, 되돌린다(docs/tool_db.md). 로봇은 움직이지 않는다.

  bin/gt-tool list                          공구 목록
  bin/gt-tool show 공구                      값 전부와 걸 수 있는 후크
  bin/gt-tool add [기록폴더]                  새 공구를 등록한다. tool_grab의 기록에서 잰 값을 채우고 나머지를 묻는다
  bin/gt-tool edit 공구 hang.hole=13.2 ko="파란 몽키" [--alias 말 ...]
  bin/gt-tool remove 공구                    지운다. 걸이판에서 실제로 빼는 일은 사람이 한다
  bin/gt-tool undo 공구                      마지막 변경을 되돌린다
  bin/gt-tool verify 공구                    실기로 확인했다고 적는다
  bin/gt-tool seed [--check]                원래 공구 12개를 MongoDB에 넣는다. 있는 것은 건드리지 않는다
  bin/gt-tool doctor [--fix]                두 DB가 맞는지, 끊긴 변경이 있는지 본다

쓰기 전에 어느 DB인지 보여 주고 묻는다. --yes면 묻지 않는다."""
import argparse
import json
import time

from gt_control.rack import hang
from gt_control.common.photo_eyes import HUES
from gt_task import stores
from gt_task.tools import tool_seed
from gt_task.places import Board, Graph, PlaceError
from gt_task.tools.tool_form import GIVES, STORE, WAY, WORDS, free_name, measured, records, settle, warnings
from gt_task.tools.tool_store import NEED, NewTool, StoreError, ToolStore, spoken
from gt_voice import tool_repo, tools
from gt_voice.command import SPOKEN

YES = ("예", "네", "응", "y", "yes")


class Cancel(Exception):
    """사용자가 그만둠"""


def say(text=""):
    print(text, flush=True)


def ask(question, default=None, make=str, wrong="다시 적어 주세요."):
    """한 줄을 받는다. 그냥 Enter면 default, q면 그만둔다."""
    hint = f" [{default}]" if default not in (None, "") else ""
    while True:
        try:
            text = input(f"{question}{hint}: ").strip()
        except (EOFError, KeyboardInterrupt) as error:
            raise Cancel from error
        if text.lower() in ("q", "ㅂ"):
            raise Cancel
        if not text and default is not None:
            return default
        try:
            if text:
                return make(text)
        except ValueError:
            pass
        say(f"  {wrong}")


def choose(question, table, default):
    """table은 {값: 설명}. 번호나 값으로 고른다."""
    keys = list(table)
    say(question + ": " + ", ".join(f"{n} {table[k]}" for n, k in enumerate(keys, 1)))

    def pick(text):
        if text in keys:
            return text
        if not text.isdigit() or not 1 <= int(text) <= len(keys):
            raise ValueError
        return keys[int(text) - 1]
    return ask("  번호", default, pick, f"1부터 {len(keys)}까지의 번호를 적어 주세요.")


def value(text):
    """13.2는 숫자, true와 [3, -2]도 그대로 읽는다. 비우면 그 항목을 뺀다(None). 나머지는 글자"""
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def pairs(words):
    out = {}
    for word in words:
        key, mark, text = word.partition("=")
        if not mark or not key:
            raise StoreError(f"항목=값으로 적어 주세요: {word}")
        out[key] = value(text)
    return out


class Cli:
    def __init__(self, store=None, yes=False):
        self.store, self.yes = store or ToolStore(Graph()), yes

    # 보여 주기 ----------------------------------------------------------------
    def list(self):
        docs = self.docs()
        for tool, ko in sorted(tools.NAMES.items()):
            doc = docs.get(tool)
            if not doc:
                note = "MongoDB에 없음(gt-tool seed)"
            elif doc.get("store") == "hook" and not doc.get("hang"):
                note = "걸기 치수를 아직 안 잼"
            else:
                note = "실기 확인 전" if doc.get("verified") is False else ""
            say(f"{tool:<20} {ko}  ({STORE.get((doc or {}).get('store'), '-')}){'  ' + note if note else ''}")
        gone = [t for t, d in docs.items() if d.get("removed")]
        if gone:
            say(f"지운 공구: {', '.join(gone)}  (되살리기: gt-tool undo 공구)")

    def docs(self):
        now = tool_repo.refresh(force=True)
        tools.refresh()
        if now.source != "mongo":
            say(f"MongoDB에 닿지 않아 사본의 값입니다({tool_repo.shown_address()}).")
        return now.items

    def show(self, tool):
        doc = self.docs().get(tool)
        if not doc:
            raise StoreError(f"MongoDB에 없는 공구입니다: {tool}")
        self.card(doc)
        try:
            facts = self.store.facts(tool)
            say(f"부르는 말: {', '.join(facts['aliases'])}" if facts else "Neo4j에 없습니다. gt-tool doctor로 확인하세요.")
        except StoreError as why:
            say(str(why))
        self.hooks(tool)

    def card(self, doc):
        if doc.get("removed"):
            say(f"{doc['id']}: 지운 공구")
            return
        say(f"{doc['id']} ({doc['ko']}), 분류 {doc['kind']}, {STORE.get(doc.get('store'), doc.get('store'))}")
        for key, title in (("hang", "걸기"), ("hang_small", "작은 것 걸기")):
            size = doc.get(key)
            if size:
                say(f"  {title}: {WAY.get(size.get('way'), size.get('way'))}")
                for k, v in size.items():
                    if k != "way":
                        lent = (doc.get("borrowed") or {}).get(k) if key == "hang" else None
                        say(f"    {WORDS.get(k, k)} ({key}.{k}) = {v}" + (f"  ← {lent}에서 빌림" if lent else ""))
        for key, title in (("length_mm", "길이"), ("width_mm", "폭"), ("height_mm", "두께(누웠을 때)"), ("weight_g", "무게")):
            if doc.get(key) is not None:
                say(f"  {title} ({key}) = {doc[key]}")
        if doc.get("give"):
            say(f"  후크에 걸리는 쪽 (give) = {doc['give']} ({GIVES.get(doc['give'], '?')})")
        if doc.get("look"):
            say(f"  알아보는 색 (look) = {json.dumps(doc['look'], ensure_ascii=False)}")

    def hooks(self, tool):
        board = Board()
        if stores.how(board, tool) != "hook":
            return []
        found = board.choices(tool)
        if tool not in board.sizes:
            say("걸기 치수를 아직 안 재서 걸 수 있는 후크를 모릅니다.")
        else:
            say("걸 수 있는 후크: " + (", ".join(f"{'+'.join(ids)}(여유 ±{m}mm)" for ids, m, _ in found) or "없음. 치수를 확인하세요"))
        return found

    # 바꾸기 ------------------------------------------------------------------
    def confirm(self, what):
        say(f"\n쓸 곳: MongoDB {tool_repo.shown_address()}, Neo4j {getattr(self.store.graph, 'url', '').split('/db/')[0]}")
        if not self.yes and ask(f"{what} [예/아니요]").lower() not in YES:
            raise Cancel

    def after(self, tool):
        for note in settle(self.store, tool):
            say(note)

    def add(self, record=None, given=(), aliases=()):
        given = pairs(given)
        self.docs()
        found = measured(record) if record else self.pick_record()
        new = self.fill_in({**found, **given}, list(aliases))
        doc, state = self.store.plan(new, hang.written(tool_seed.SCENE)[0])
        say("\n이렇게 등록합니다.")
        self.card(doc)
        say(f"  부르는 말: {', '.join(state['aliases'])}")
        for warning in warnings(self.store, doc, state):
            say(f"  주의: {warning}")
        self.confirm("저장할까요?")
        doc = self.store.save(new, hang.written(tool_seed.SCENE)[0])
        say(f"저장했습니다: {doc['id']} ({doc['ko']})")
        self.after(doc["id"])
        if self.hooks(doc["id"]):
            say(f"자리를 정하려면: python3 -m gt_task.places home {doc['id']} 후크번호")
        say(f"실기로 확인한 뒤: gt-tool verify {doc['id']}")

    def pick_record(self):
        found = records()
        if self.yes or not found:
            return {}
        say("잰 기록(새 것부터). 없이 하려면 그냥 Enter")
        for n, (path, meta) in enumerate(found[:9], 1):
            say(f"  {n} {meta.get('time', '')} {meta.get('tool') or ''}  {(meta.get('grab') or {}).get('weight_g', '?')}g  {path.name}")
        n = ask("번호", 0, lambda t: int(t) if 1 <= int(t) <= min(9, len(found)) else int("x"), "목록에 있는 번호를 적어 주세요.")
        return measured(found[n - 1][0]) if n else {}

    def fill_in(self, got, aliases):
        """빈 값을 묻는다. 묻지 않기로 했으면(--yes) check가 빠진 것을 알려 준다."""
        q = (lambda text, default=None, make=str, wrong="": default) if self.yes else ask
        pick = (lambda text, table, default: default) if self.yes else choose
        size = lambda text: float(text) if 0 < float(text) < 2000 else float("x")
        docs = tool_repo.snapshot().items
        kinds = sorted({d["kind"] for d in docs.values() if d.get("kind")} or {tool_seed.KIND.get(t, t) for t in tools.BUILT_IN})
        group = got.pop("kind", None) or pick("분류(YOLO가 부르는 이름)", {k: tools.BUILT_IN.get(k, k) for k in kinds}, None)
        ko = got.pop("ko", None) or q("한국어 이름(예: 빨간 몽키)")
        name = got.pop("id", None) or q("영어 이름(소문자와 _)", free_name(group) if group else None)
        store = got.pop("store", None) or pick("정리 방식", STORE, "hook")
        sizes = {k[5:]: got.pop(k) for k in [*got] if k.startswith("hang.")}
        if store == "hook":
            sizes["way"] = sizes.get("way") or pick("거는 방식", WAY, "hole")
            for key in NEED.get(sizes["way"], ()):
                if key in sizes and not self.yes:
                    sizes[key] = q(f"{WORDS[key]} mm (잰 값)", sizes[key], size, "0보다 큰 숫자를 적어 주세요.")
                elif key not in sizes and not self.yes:
                    sizes[key] = q(f"{WORDS[key]} mm", None, size, "0보다 큰 숫자를 적어 주세요. 그만두려면 q")
            give = got.pop("give", None) or pick("걸었을 때 후크에 걸리는 쪽", GIVES, None)
        else:
            sizes, give = {}, got.pop("give", None)
            if store == "holder" and "length_mm" not in got:
                got["length_mm"] = q("전체 길이 mm", None, size, "0보다 큰 숫자를 적어 주세요.")
        look = got.pop("look", None) or {}
        if not look and any(d.get("kind") == group and not d.get("removed") for d in docs.values()):
            say("같은 분류의 공구가 이미 있습니다. 카메라는 색으로만 둘을 가립니다.")
            color = pick("색", {**{c: words[0] + ("" if c in HUES else "(말로만 구별)") for c, (words, _) in SPOKEN.items()}, "none": "없음"}, "none")
            look = {} if color == "none" else {"color": color}
        if not aliases and not self.yes:
            aliases = [a for a in q("따로 부르는 말(쉼표로 나눔, 없으면 Enter)", "").split(",") if a.strip()]
        return NewTool(name or "", group or "", ko or "", sizes, {k: v for k, v in got.items() if v is not None}, tuple(aliases), look, give or "", store)

    def edit(self, tool, changes, aliases=None):
        changes = pairs(changes)
        if not changes and aliases is None:
            raise StoreError("고칠 것을 항목=값으로 적어 주세요. 항목 이름은 gt-tool show에 나옵니다.")
        old = self.store.get(tool)
        if not old:
            raise StoreError(f"MongoDB에 없는 공구입니다: {tool}")
        for key, new in changes.items():
            now = old
            for part in key.split("."):
                now = now.get(part) if isinstance(now, dict) else None
            say(f"  {key}: {now} → {new if new is not None else '(뺌)'}")
        if aliases is not None:
            say(f"  부르는 말: {', '.join(spoken(aliases))}")
        self.confirm("고칠까요?")
        self.store.edit(tool, changes, aliases)
        say("고쳤습니다.")
        self.after(tool)

    def remove(self, tool):
        doc, facts = self.store.get(tool), self.store.facts(tool)
        if not doc and not facts:
            raise StoreError(f"없는 공구입니다: {tool}")
        if doc:
            self.card(doc)
        if facts and facts["homes"]:
            say(f"  정한 자리: {', '.join(h['id'] for h in facts['homes'])}")
        say("걸이판에 걸려 있으면 사람이 먼저 빼 주세요. 로봇은 지운 공구를 모르는 물건으로 봅니다.")
        self.confirm("지울까요?")
        self.store.remove(tool)
        say(f"지웠습니다. 되살리기: gt-tool undo {tool}")
        self.after(tool)

    def undo(self, tool):
        last = self.store.last(tool)
        say(f"{time.strftime('%m-%d %H:%M', time.localtime(last['at']))}의 '{last['action']}'을(를) 되돌립니다.")
        self.confirm("되돌릴까요?")
        self.store.undo(tool)
        say("되돌렸습니다.")
        self.after(tool)

    def verify(self, tool):
        self.confirm(f"{tool}을(를) 실제 로봇으로 걸고 건네 봤다고 적을까요?")
        self.store.edit(tool, {"verified": True})
        say("적었습니다. docs/field_test.md에도 결과와 커밋을 남겨 주세요.")
        self.after(tool)

    def seed(self, only_check=False):
        left = tool_seed.missing(self.store.repo)
        say(f"MongoDB에 넣을 공구: {', '.join(left) or '없음'}")
        differ = tool_seed.compare(self.store.repo)
        for line in differ:
            say(f"  파일과 다름: {line}")
        if not differ:
            say("옮기기 전과 뒤의 값이 모두 같습니다.")
        if only_check or not left:
            return
        self.confirm("넣을까요?")
        say(f"넣었습니다: {', '.join(tool_seed.seed(self.store.repo))}")
        tools.refresh(force=True)

    # 점검 --------------------------------------------------------------------
    def doctor(self, fix=False):
        """이상한 곳의 수. fix면 고칠 수 있는 것을 고친다."""
        say(f"MongoDB {tool_repo.shown_address()}, Neo4j {getattr(self.store.graph, 'url', '').split('/db/')[0]}")
        bad = 0
        if fix:
            self.confirm("고칠 수 있는 것을 고칠까요?")
        for tool, what in self.store.repair(fix):
            bad += 1
            say(f"끊긴 변경  {tool}  {what}")
        docs = self.store.repo.docs()
        (rows,) = self.store.graph.run(("MATCH (t:Tool) RETURN t.name", {}))
        nodes = {r[0] for r in rows}
        for tool in sorted({*docs, *nodes}):
            doc, facts = docs.get(tool), self.store.facts(tool) if tool in nodes else None
            for what, mend in self.wrong(tool, doc, facts):
                bad += 1
                say(f"다름  {tool}  {what}" + ("" if mend else "  (직접 고쳐야 함)"))
                if fix and mend:
                    mend()
                    say("      고쳤습니다.")
        if fix:
            tools.refresh(force=True)
        for tool, doc in docs.items():
            if not doc.get("removed") and doc.get("store") == "hook" and not doc.get("hang"):
                say(f"알림  {tool}  걸기 치수를 아직 안 쟀습니다.")
        say("이상 없습니다." if not bad else f"{bad}곳" + ("을 처리했습니다. 한 번 더 doctor로 확인하세요." if fix else "이 다릅니다. 고치려면 gt-tool doctor --fix"))
        return 0 if fix else bad

    def wrong(self, tool, doc, facts):
        """[(다른 점, 고치는 함수나 None)]"""
        if not doc:
            return [("MongoDB에 없습니다. gt-tool seed로 넣으세요." if tool in tools.BUILT_IN else "MongoDB에 없습니다.", None)]
        if doc.get("removed"):
            return [("지운 공구인데 Neo4j에 남아 있습니다(옛 코드의 화면이 되살린 것일 수 있음).", lambda: self.store._write(tool, None))] if facts else []
        if not facts:
            last = next((c["graph"]["after"] for c in self.store.repo.changes(tool, "done") if c.get("graph") and c["graph"]["after"]), None)
            return [("Neo4j에 없습니다." + ("" if last else " db/tools.cypher를 다시 넣으세요."), last and (lambda: self.store._write(tool, last)))]
        out = []
        props = facts["props"]
        want = {"ko": doc["ko"], "kind": doc["kind"]}
        if doc.get("source") != "seed" or doc.get("updated_at"):          # 옮긴 그대로인 공구는 Neo4j에 색과 방향을 적은 적이 없다
            want |= {f"look_{k}": v for k, v in (doc.get("look") or {}).items()} | ({"give": doc["give"]} if doc.get("give") else {})
        differ = {k: v for k, v in want.items() if props.get(k) != v}
        if differ:
            out.append((f"Neo4j의 값이 다릅니다: {', '.join(f'{k} {props.get(k)}→{v}' for k, v in differ.items())}",
                        lambda: self.store._write(tool, {**facts, "props": {**props, **differ}})))
        if not facts["aliases"]:
            out.append(("부르는 말이 없어 음성으로 부를 수 없습니다. edit --alias로 넣으세요.", None))
        if not facts["group"]:
            out.append(("분류가 없습니다. db/tools.cypher를 다시 넣으세요.", None))
        return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="gt-tool", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yes", action="store_true", help="묻지 않는다")
    sub = p.add_subparsers(dest="what", required=True, metavar="명령")
    for name in ("list", "show", "remove", "undo", "verify", "add", "edit", "seed", "doctor"):
        s = sub.add_parser(name)
        s.add_argument("--yes", action="store_true", default=argparse.SUPPRESS, help="묻지 않는다")
        if name in ("show", "remove", "undo", "verify", "edit"):
            s.add_argument("tool")
        if name == "add":
            s.add_argument("record", nargs="?", help="tool_grab의 기록 폴더. 없으면 목록에서 고른다")
            s.add_argument("--set", nargs="+", action="extend", default=[], metavar="항목=값", help="묻지 않고 채울 값. 예: id=monkey_red ko=\"빨간 몽키\" kind=monkey_wrench hang.thick=8")
            s.add_argument("--alias", nargs="+", action="extend", default=[], metavar="말")
        if name == "edit":
            s.add_argument("changes", nargs="*", metavar="항목=값")
            s.add_argument("--alias", nargs="+", action="extend", metavar="말", help="부르는 말을 모두 이것으로 바꾼다")
        if name == "seed":
            s.add_argument("--check", action="store_true", help="넣지 않고 무엇을 넣을지와 전후 차이만 본다")
        if name == "doctor":
            s.add_argument("--fix", action="store_true")
    a = p.parse_args(argv)
    cli = Cli(yes=a.yes)
    work = {"list": cli.list, "show": lambda: cli.show(a.tool), "remove": lambda: cli.remove(a.tool), "undo": lambda: cli.undo(a.tool),
            "verify": lambda: cli.verify(a.tool), "add": lambda: cli.add(a.record, a.set, a.alias), "edit": lambda: cli.edit(a.tool, a.changes, a.alias),
            "seed": lambda: cli.seed(a.check), "doctor": lambda: cli.doctor(a.fix)}[a.what]
    try:
        return 1 if work() else 0
    except Cancel:
        say("\n그만둡니다. 바꾼 것이 없습니다.")
        return 1
    except (StoreError, PlaceError, tool_repo.RepoError, OSError) as why:
        say(f"안 됨: {why}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
