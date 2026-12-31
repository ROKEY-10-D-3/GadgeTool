"""공구를 등록하고 고치는 화면(gt_ui.tool_page)과 명령(tool_cli)이 함께 쓰는 것: 항목 이름, 잰 기록 읽기, 경고, 저장한 뒤 맞추기."""
import json
from pathlib import Path

from gt_control.common.photo_eyes import HUES
from gt_task.places import Board, PlaceError, Places
from gt_task.tools.tool_store import StoreError, spoken
from gt_voice import tool_repo, tools

RECORDS = Path(__file__).resolve().parents[4] / "docs/devlog/files"
WORDS = {"hole": "구멍 지름", "thick": "두께(걸었을 때 후크 방향)", "width": "잡는 곳의 폭", "grip": "거는 곳에서 잡는 곳까지", "gap": "손잡이 사이 틈",
         "down": "거는 곳에서 아래 끝까지", "shape": "구멍 모양", "error": "허용 오차", "nudge": "사람이 맞춘 자리(오른쪽, 위)", "nudge_hook": "맞춘 후크",
         "neck": "목의 폭", "left": "왼쪽으로 나온 길이", "right": "오른쪽으로 나온 길이", "handle": "손잡이 폭", "seat": "머리 밑면이 얹히는 폭",
         "body": "자루 전체의 폭", "foot": "아래쪽 머리의 폭", "clear": "책상에서 집을 때 손끝과 바닥 사이", "pull_deep": "뺄 때 무는 깊이"}
WAY = {"hole": "구멍을 후크에 끼움", "head": "머리를 후크 두 개에 걸침", "fork": "벌어진 손잡이 사이로 걸침"}
STORE = {"hook": "후크에 걸기", "holder": "꽂이에 꽂기", "desk": "책상에 두기"}
GIVES = {"handle": "손잡이 쪽", "head": "머리 쪽"}


def free_name(group):
    """아직 안 쓴 영어 이름. 예: hammer_2"""
    n = 2
    while f"{group}_{n}" in {*tools.NAMES, *tool_repo.snapshot().items}:
        n += 1
    return f"{group}_{n}"


def warnings(store, doc, state):
    """저장하기 전에 사람에게 알려 줄 것들. store.plan의 결과를 받는다."""
    docs = {t: d for t, d in tool_repo.snapshot().items.items() if t != doc["id"] and not d.get("removed")}
    out = [f"{t}와 한국어 이름이 같습니다." for t, d in docs.items() if spoken([d.get("ko", "")]) == spoken([doc["ko"]])]
    same = [d for d in docs.values() if d.get("kind") == doc["kind"]]
    color = (doc.get("look") or {}).get("color")
    if same and color not in HUES:
        out.append("같은 분류의 다른 공구와 카메라로 가릴 수 없습니다. 로봇이 둘을 바꿔 집을 수 있습니다.")
    out += [f"{d['id']}와 알아보는 색이 같습니다." for d in same if color and (d.get("look") or {}).get("color") == color]
    others = store.graph.run(("MATCH (a:Alias)-[:REFERS_TO]->(x) WHERE a.text IN $texts AND coalesce(x.kind, '') <> $kind RETURN a.text, collect(x.name)",
                                   {"texts": state["aliases"], "kind": doc["kind"]}))[0]
    out += [f"'{text}'는 {', '.join(names)}도 가리킵니다." for text, names in others]
    out += [f"부르는 말 '{a}'는 한 글자라 다른 말과 섞이기 쉽습니다." for a in state["aliases"] if len(a) == 1 and doc["kind"] != "saw"]
    if doc["store"] == "holder":
        out.append("꽂이의 칸은 코드(holder_put.PLACE)에 정해져 있어, 로봇은 새 공구를 아직 꽂지 못합니다.")
    return out


def settle(store, tool):
    """저장한 뒤 이 프로그램의 이름표와 사본, DB의 걸 수 있는 후크를 맞추고, 알릴 말들을 돌려준다. 저장은 이미 끝났으므로 실패해도 예외를 내지 않는다."""
    notes = list(store.notes)
    tools.refresh(force=True)
    if tool in tools.NAMES:
        try:
            why = Places(store.graph, Board()).sync_tool(tool)
        except (PlaceError, OSError, ValueError) as error:
            why = str(error)
        if why:
            notes.append(f"공구는 저장했지만 걸 수 있는 후크를 DB에 적지 못했습니다. {why}.")
    return notes


# 잰 기록 --------------------------------------------------------------------
def records(folder=RECORDS):
    """[(폴더, meta)]. tool_grab이 끝까지 잰 것만, 새 것부터"""
    out = []
    for path in sorted(Path(folder).glob("*-tilt-*/meta.json"), reverse=True):
        try:
            meta = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and isinstance(meta.get("grab"), dict):
            out.append((path.parent, meta))
    return out


def measured(folder):
    """tool_grab의 기록에서 {항목: 값}. 두께와 길이는 재지 않으므로 없다."""
    path = Path(folder)
    if not path.exists() and (RECORDS / path).exists():
        path = RECORDS / path
    try:
        meta = json.loads(((path / "meta.json") if path.is_dir() else path).read_text())
        grab = meta["grab"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StoreError(f"tool_grab의 기록이 아닙니다: {folder}") from error
    out = {"record": path.name if path.is_dir() else path.parent.name}
    if grab.get("weight_g"):
        out["weight_g"] = grab["weight_g"]
    width = [w for w in meta.get("width") or [] if isinstance(w, (int, float))]
    if width:
        out["hang.width"] = round(sum(width) / len(width), 1)
    holes = [(h.get("width_mm") or 0, h, far) for h, far in zip(grab.get("holes") or [], grab.get("hole_to_grip_mm") or [])]
    if holes:
        wide, _, far = max(holes, key=lambda h: h[0])
        out |= {"holes": grab["holes"], "hang.grip": round(abs(far), 1), "hang.way": "hole"}
        if wide:
            out["hang.hole"] = wide
    return out
