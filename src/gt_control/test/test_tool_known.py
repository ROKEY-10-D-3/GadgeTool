import json

import numpy as np
import pytest

from gt_control.measure import tool_known as tk

SPANNER = dict(id="wrench_01", kind="wrench", length_mm=206, width_mm=24, weight_g=285)
BIG = dict(id="wrench_02", kind="wrench", length_mm=250, width_mm=30, weight_g=410)


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def test_겹친_윤곽의_이름을_찍은_횟수로_평균냄():
    named = [(box(100, 100, 300, 140), "wrench", {"wrench": 0.9}),
             (box(105, 100, 300, 140), "wrench", {"wrench": 0.7, "monkey_wrench": 0.6}),
             (box(500, 100, 600, 140), "hammer", {"hammer": 0.95})]       # 다른 공구
    score = tk.kind_of(box(100, 100, 300, 140), named, (720, 1280))
    assert list(score) == ["wrench", "monkey_wrench"]
    assert score["wrench"] == pytest.approx(0.8) and score["monkey_wrench"] == pytest.approx(0.3)


@pytest.mark.parametrize("score, length, width, state, item", [
    ({"wrench": 0.8}, 208, 23, "known", "wrench_01"),
    ({"wrench": 0.8}, 230, 24, "new", None),                   # 같은 스패너 종류지만 길이가 다르다
    ({"wrench": 0.8}, 249, 31, "known", "wrench_02"),
    ({"monkey_wrench": 0.9}, 206, 24, "new", None),            # 크기는 같아도 종류가 다르다
    ({"wrench": 0.4}, 206, 24, "unsure", None),                # 확신이 낮다
    ({}, 206, 24, "unsure", None),                             # YOLO가 못 찾았다
])
def test_종류와_크기로_가름(score, length, width, state, item):
    m = tk.identify(score, length, width, [SPANNER, BIG])
    assert m.state == state and (m.item or {}).get("id") == item


def test_모를_때도_크기가_같은_등록_공구를_알려줌():
    assert "wrench_01" in tk.identify({}, 206, 24, [SPANNER]).why


@pytest.mark.parametrize("felt, same", [(285, True), (305, True), (320, False), (240, False)])
def test_무게는_10퍼센트_또는_15g까지_같음(felt, same):
    assert tk.weight_ok(SPANNER, felt) is same
    assert tk.weight_ok(dict(SPANNER, weight_g=100), 114) is True         # 작으면 15g까지
    assert tk.weight_ok(dict(SPANNER, weight_g=None), felt) is None


def test_등록_파일을_읽고_망가진_것은_따로_알림(tmp_path):
    (tmp_path / "wrench_01.json").write_text(json.dumps(dict(SPANNER, id=None)))
    (tmp_path / "bad.json").write_text("{")
    (tmp_path / "note.txt").write_text("x")
    items, bad = tk.load(str(tmp_path))
    assert [i["id"] for i in items] == ["wrench_01"] and [b[0] for b in bad] == ["bad.json"]
    assert tk.load(str(tmp_path / "없음")) == ([], [])


def test_다음_이름은_비어_있는_번호이고_덮어쓰지_않음(tmp_path):
    folder = str(tmp_path)
    assert tk.next_id("wrench", [], folder) == "wrench_01"
    tk.save_item(dict(SPANNER), folder)
    (tmp_path / "wrench_02.json").write_text("{")                      # 망가진 파일의 이름도 피한다
    items, _ = tk.load(folder)
    assert tk.next_id("wrench", items, folder) == "wrench_03"
    with pytest.raises(FileExistsError):
        tk.save_item(dict(SPANNER), folder)
    with pytest.raises(ValueError):
        tk.save_item(dict(SPANNER, id="스패너"), folder)
    assert json.loads((tmp_path / "wrench_01.json").read_text())["weight_g"] == 285


def test_등록된_무게중심은_머리_쪽_기준일_때만_씀():
    item = dict(SPANNER, center_mm=25.0, center_toward="head")
    assert tk.center_spot(item, True) == 25.0
    assert tk.center_spot(item, False) is None                         # 지금 머리를 몰라 화살표가 어느 쪽인지 모름
    assert tk.center_spot(dict(item, center_toward="arrow"), True) is None
    assert tk.center_spot(SPANNER, True) is None                       # 무게중심이 없는 등록 파일


def test_등록에서_빼면_지우지_않고_옮겨_둠(tmp_path):
    folder, keep = tmp_path / "tools", tmp_path / "tools_forgotten"
    tk.save_item(dict(SPANNER), str(folder))
    to = tk.forget("wrench_01", str(folder))
    assert tk.load(str(folder)) == ([], []) and to.startswith(str(keep)) and json.loads(open(to).read())["weight_g"] == 285
    tk.save_item(dict(SPANNER), str(folder))                            # 같은 이름으로 다시 등록하고 또 빼도 덮어쓰지 않는다
    tk.forget("wrench_01", str(folder), keep=str(keep / "b"))
    with pytest.raises(FileNotFoundError):
        tk.forget("wrench_01", str(folder))
    with pytest.raises(ValueError):
        tk.forget("../x", str(folder))


def test_명령으로_보고_뺌(tmp_path, capsys):
    folder = str(tmp_path / "tools")
    tk.save_item(dict(SPANNER), folder)
    tk.save_item(dict(BIG), folder)
    assert tk.main(["--folder", folder, "list"]) == 0 and "wrench_02" in capsys.readouterr().out
    assert tk.main(["--folder", folder, "forget", "wrench_01"]) == 0
    assert [i["id"] for i in tk.load(folder)[0]] == ["wrench_02"]
    assert tk.main(["--folder", folder, "forget", "없는것"]) == 1
    assert tk.main(["--folder", folder, "forget", "--all"]) == 0 and tk.load(folder) == ([], [])
    assert "없습니다" in (capsys.readouterr(), tk.main(["--folder", folder, "list"]), capsys.readouterr().out)[2]


@pytest.mark.parametrize("hang, text", [
    (None, "없음"), (dict(way="hole", hole=12.0, grip=92.0), "구멍 12.0mm, 구멍에서 무게중심까지 92.0mm"),
    (dict(way="head", grip=73.0), "머리 걸침"), (dict(way="fork"), "갈라진 사이 얹기"), (dict(way=None), "정하지 않음")])
def test_목록에_걸기_값을_짧게_보임(hang, text):
    assert text in tk.hang_text(hang)
