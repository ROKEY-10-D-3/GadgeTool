"""공구 값을 보고, 등록하고, 고치고, 지우고, 되돌리는 화면(/tools). 검사와 저장은 gt_task.tools.tool_store가 한다(docs/tool_db.md). 로봇은 움직이지 않는다."""
import re

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from gt_control.rack import hang
from gt_control.common.photo_eyes import HUES
from gt_task import stores
from gt_task.tools import tool_form, tool_seed
from gt_task.places import Board, PlaceError
from gt_task.tools.tool_store import COLOR, NEED, NewTool, StoreError, ToolStore
from gt_voice import tool_repo, tools
from gt_voice.command import SPOKEN


EDIT = {"ko", "store", "give", "look", "length_mm", "weight_g", "hang.way", *(f"{box}.{key}" for box in ("hang", "hang_small") for key in tool_form.WORDS)}


class New(BaseModel):
    """등록 화면의 내용. item에는 길이와 무게처럼 걸기와 상관없는 값이 온다."""
    id: str = ""
    kind: str = ""
    ko: str = ""
    store: str = "hook"
    hang: dict = {}
    item: dict = {}
    aliases: list[str] = []
    look: dict = {}
    give: str = ""

    def tool(self):
        return NewTool(self.id, self.kind, self.ko, self.hang, self.item, tuple(self.aliases), self.look, self.give, self.store)


class Edit(BaseModel):
    changes: dict = {}                                       # {"hang.hole": 13.2, "weight_g": None}. None이면 그 값을 뺀다
    aliases: list[str] | None = None


def summary(name, doc, names):
    """목록 한 줄"""
    if not doc:
        note = "아직 DB에 없음"
    elif doc.get("store") == "hook" and not doc.get("hang"):
        note = "치수 안 잼"
    else:
        note = "실기 확인 전" if doc.get("verified") is False else ""
    return {"id": name, "ko": names.get(name, name), "kind": (doc or {}).get("kind", ""), "store": (doc or {}).get("store", ""),
            "color": ((doc or {}).get("look") or {}).get("color", ""), "note": note, "removed": bool(doc and doc.get("removed"))}


def mount(app, desk, allowed, local, pages):
    """allowed(headers)는 다른 웹사이트가 보낸 요청인지, local(request)은 서버를 켠 노트북에서 연 화면인지 본다."""
    def check(request, write=False):
        if not allowed(request.headers):
            raise HTTPException(403)
        if write and not local(request):
            raise HTTPException(403, "공구를 고치는 일은 서버를 켠 노트북에서만 돼요.")

    def store():
        if desk.shelf.places is None:
            raise HTTPException(503, "지금은 DB를 쓰지 않고 켰어요.")
        return ToolStore(desk.shelf.places.graph)

    def told(work):
        """안 된 까닭을 화면에 그대로 보여 준다."""
        try:
            return work()
        except (StoreError, PlaceError, tool_repo.RepoError) as why:
            text = re.sub(r"\b([a-z_]+)(?= 치수)", lambda m: tool_form.WORDS.get(m[1], m[1]), str(why))      # thick 치수 → 두께 치수
            raise HTTPException(409, text) from why

    def finish(at, tool, text):
        notes = tool_form.settle(at, tool)
        desk.shelf.renew()                                   # 5초를 기다리지 않고 켜 둔 화면에 바로 반영한다
        desk.say("info", f"공구 {text}: {tool}")
        return {"notes": notes}

    @app.get("/tools")
    def page(request: Request):
        check(request)
        return FileResponse(pages / "toolbox.html")

    @app.get("/tools/list")
    def every(request: Request):
        check(request)
        tools.refresh()
        now = tool_repo.snapshot()
        names = dict(tools.NAMES)
        docs = now.items
        rows = [summary(t, docs.get(t), names) for t in sorted(names, key=names.get)]
        rows += [summary(t, d, tools.BUILT_IN) for t, d in docs.items() if d.get("removed")]
        kinds = sorted({d["kind"] for d in docs.values() if d.get("kind")} | {tool_seed.KIND.get(t, t) for t in tools.BUILT_IN})
        records = [{"id": path.name, "time": meta.get("time", ""), "tool": meta.get("tool") or "", "weight_g": meta["grab"].get("weight_g")}
                   for path, meta in tool_form.records()[:20]]
        return {"tools": rows, "live": now.source == "mongo", "local": local(request), "address": tool_repo.shown_address(), "records": records,
                "kinds": {k: COLOR.sub("", tools.BUILT_IN.get(k, k)).strip() for k in kinds}, "words": tool_form.WORDS, "ways": tool_form.WAY, "need": NEED,
                "stores": tool_form.STORE, "gives": tool_form.GIVES, "colors": {c: w[0] for c, (w, _) in SPOKEN.items()}, "seen": list(HUES)}

    @app.get("/tools/record/{record}")
    def record(record: str, request: Request):
        check(request)
        if record not in {path.name for path, _ in tool_form.records()}:      # 다른 파일을 읽지 못하게 한다
            raise HTTPException(404)
        return told(lambda: tool_form.measured(record))

    @app.get("/tools/one/{tool}")
    def one(tool: str, request: Request):
        check(request)
        at = store()

        def work():
            doc = at.repo.doc(tool)
            if not doc:
                raise StoreError("아직 DB에 없는 공구예요. 터미널에서 bin/gt-tool seed를 한 번 실행하세요.")
            facts, board = at.facts(tool), Board()
            try:
                last = at.last(tool)
            except StoreError:                               # 되돌릴 것이 없으면 단추를 안 보인다
                last = None
            hooks = None
            if not doc.get("removed") and doc.get("store") == "hook" and tool in board.sizes:
                numbers = {h["id"]: h["no"] for h in desk.shelf.now.get("hooks", [])}
                hooks = [{"nos": [numbers.get(i, i) for i in ids], "margin": margin} for ids, margin, _ in board.choices(tool)]
            return {"doc": doc, "aliases": facts["aliases"] if facts else [], "hooks": hooks, "last": last and {"action": last["action"], "at": last["at"]},
                    "robot": stores.refusal(board, tool) if not doc.get("removed") else ""}
        return told(work)

    @app.post("/tools/preview")
    def preview(new: New, request: Request):
        """저장하지 않고, 저장될 값과 주의할 점만 본다."""
        check(request)
        at = store()

        def work():
            doc, state = at.plan(new.tool(), hang.written(tool_seed.SCENE)[0])
            return {"doc": doc, "aliases": state["aliases"], "warnings": tool_form.warnings(at, doc, state)}
        return told(work)

    @app.get("/tools/free/{kind}")
    def free(kind: str, request: Request):
        check(request)
        return {"id": tool_form.free_name(kind)}

    @app.post("/tools/add")
    def add(new: New, request: Request):
        check(request, write=True)
        at = store()
        doc = told(lambda: at.save(new.tool(), hang.written(tool_seed.SCENE)[0]))
        return finish(at, doc["id"], "등록")

    @app.post("/tools/one/{tool}/{what}")
    def change(tool: str, what: str, request: Request, edit: Edit | None = None):
        check(request, write=True)
        at = store()
        if edit and not set(edit.changes) <= EDIT:
            raise HTTPException(409, "화면에서 고칠 수 없는 항목이에요.")
        works = {"edit": ("고침", lambda: at.edit(tool, edit.changes if edit else {}, edit.aliases if edit else None)), "remove": ("지움", lambda: at.remove(tool)),
                 "undo": ("되돌림", lambda: at.undo(tool)), "verify": ("실기 확인", lambda: at.edit(tool, {"verified": True}))}
        if what not in works:
            raise HTTPException(404)
        text, work = works[what]
        told(work)
        return finish(at, tool, text)
