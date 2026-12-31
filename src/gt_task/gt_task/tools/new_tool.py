"""말로 하는 새 공구 등록. 잰 기록에 이름을 붙이고, 모자란 것을 묻고, 사람이 "응"이라고 한 것만 저장한다.

두께는 로봇이 재지 못한다. 걸 자리의 여유를 계산하는 값이라 짐작하거나 빌리지 않고 사람에게 묻는다."""
from dataclasses import dataclass, field
import time

from gt_control.rack import hang
from gt_task.places import Graph, named
from gt_task.tools import tool_form, tool_seed
from gt_task.tools.tool_store import NewTool, StoreError, ToolStore, spoken
from gt_vision.tool_name import KINDS, suggest
from gt_voice import tools
from gt_voice.tools import NAMES

FRESH = 300.0                 # 잰 지 이만큼(초) 지나면 잊는다. 두께를 재서 답할 틈은 준다
THICK = 0.5, 60.0             # 두께로 받는 범위(mm)
SURE = "등록할까요?"          # 이 말로 끝나면 화면이 "응"을 등록하라는 말로 듣는다


@dataclass
class Draft:
    """재고 나서 저장하기 전의 새 공구"""
    kind: str                 # YOLO가 부른 이름. 모르면 빈 문자열
    ko: str
    id: str
    color: str | None = None
    found: dict = field(default_factory=dict)      # tool_form.measured의 값
    at: float = field(default_factory=time.monotonic)

    def fresh(self):
        return time.monotonic() - self.at < FRESH

    def tell(self, words):
        """사람이 말한 "이름|두께"를 더한다."""
        name, _, thick = words.partition("|")
        if name:
            if spoken([name])[0] in spoken(NAMES.values()):
                raise StoreError(f"{named(name, '은는')} 이미 있는 이름이에요. 다른 이름으로 말해 주세요.")
            self.ko = name
            kind = next((k for k, ko in sorted(KINDS.items(), key=lambda v: -len(v[1])) if spoken([ko])[0] in spoken([name])[0]), self.kind)
            if kind != self.kind:
                self.kind, self.id = kind, tool_form.free_name(kind)
        if thick:
            if not THICK[0] <= float(thick) <= THICK[1]:
                raise StoreError(f"두께 {thick}밀리는 맞지 않아 보여요. 다시 말해 주세요.")
            self.found["hang.thick"] = float(thick)

    def missing(self):
        if not self.kind:
            return '무슨 공구인지 모르겠어요. "빨간 망치로 등록해 줘"처럼 이름을 말해 주세요.'
        if "hang.hole" in self.found and "hang.thick" not in self.found:
            return '두께는 제가 재지 못해요. 걸리는 곳의 두께를 재서 "두께 5밀리로 등록해 줘"처럼 말해 주세요.'
        return ""

    def tool(self):
        """저장할 모양. 구멍을 찾지 못했으면 후크에 걸 치수가 없으므로 책상에 두는 공구로 적는다."""
        hook = "hang.hole" in self.found
        sizes = {k[5:]: v for k, v in self.found.items() if k.startswith("hang.")} if hook else {}
        item = {k: v for k, v in self.found.items() if not k.startswith("hang.")}
        return NewTool(self.id, self.kind, self.ko, sizes, item, look={"color": self.color} if self.color else {}, store="hook" if hook else "desk")

    def question(self, store=None):
        """잰 것을 알리고 모자란 것이나 등록할지를 묻는 말. 저장할 수 없는 공구면 StoreError"""
        got = self.found
        parts = [f"구멍 {got['hang.hole']:.0f}mm" if "hang.hole" in got else "구멍은 못 찾음"]
        parts += [f"두께 {got['hang.thick']:g}mm"] if "hang.thick" in got else []
        parts += [f"무게 {got['weight_g']:.0f}g쯤"] if got.get("weight_g") else []
        said = f"{self.ko or '새 공구'}: {', '.join(parts)}. "
        if why := self.missing():
            return said + why
        store = store or ToolStore(Graph())
        notes = tool_form.warnings(store, *store.plan(self.tool(), hang.written(tool_seed.SCENE)[0]))      # 헷갈릴 만한 것은 저장하기 전에 알린다
        if "hang.hole" not in got:
            notes.append("후크에는 걸지 못하고 책상에 두는 공구로 적어요." + (" 두께는 적지 않아요." if "hang.thick" in got else ""))
        return " ".join([said.strip(), *notes, f"이 이름으로 {SURE}"])

    def save(self, store=None):
        """두 DB에 등록하고 알릴 말을 돌려준다. 실패하면 StoreError이고 바꾸기 전 그대로다."""
        store = store or ToolStore(Graph())
        store.save(self.tool(), hang.written(tool_seed.SCENE)[0])
        notes = tool_form.settle(store, self.id)
        return " ".join([f"{named(self.ko, '을를')} 등록했어요.", *notes])


def draft(folder, seen):
    """잰 기록 폴더와 (YOLO 이름, 사진, 윤곽)으로 만든 Draft"""
    kind, bgr, outline = seen
    tools.refresh()
    if kind in KINDS:
        name = suggest(kind, bgr, outline, [*NAMES, *NAMES.values()])
        out = Draft(kind, name.ko, name.name, name.color, tool_form.measured(folder))
    else:
        out = Draft("", "", "", None, tool_form.measured(folder))
    return out
