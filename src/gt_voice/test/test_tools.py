"""공구 이름표와 DB에 넣는 db/tools.cypher가 같은지 본다."""
import re
from pathlib import Path

from gt_voice.tools import NAMES

CYPHER = (Path(__file__).resolve().parents[3] / 'db/tools.cypher').read_text()


def test_DB와_이름이_같음():
    rows = re.findall(r"\{tool: '(\w+)',(.*?)aliases: \['([^']+)'", CYPHER)
    names = {tool: (re.findall(r"ko: '([^']+)'", more) or [first])[0] for tool, more, first in rows}
    assert names == NAMES


def test_작업에_쓰는_공구도_이름표에_있음():
    assert set(re.findall(r"(?:tool|present|absent): '(\w+)'", CYPHER)) <= set(NAMES)


def test_DB의_공구_속성은_places가_남기는_것뿐():
    """이름은 여기서, 치수는 gt_task.places의 sync가 tools.json에서 넣는다."""
    assert set(re.findall(r'\bt\.(\w+) =', CYPHER)) <= {'name', 'kind', 'ko'}


def test_작업의_공구_분류는_DB에_있고_YOLO_이름이다():
    groups = set(re.findall(r"\{group: '(\w+)'", CYPHER))
    yolo = {'hammer', 'cutter', 'ruler', 'screwdriver', 'monkey_wrench', 'wrench', 'file', 'square', 'saw', 'pliers'}
    assert groups == yolo                                              # webcam_s14, tools12_s17 모델의 공구 10개
    assert set(re.findall(r"group: '(\w+)'\}", CYPHER)) | set(re.findall(r"group: '(\w+)',\s+present", CYPHER)) <= groups
