"""명령 한 번마다 무엇을 했고 얼마나 걸렸는지 남긴다(docs/places.md의 작업 기록). 로봇은 움직이지 않는다.

  python3 -m gt_task.runs show            파일의 기록으로 성공 횟수와 오래 걸린 단계를 본다
  python3 -m gt_task.runs send            파일의 기록을 Neo4j에 넣는다. 여러 번 해도 겹치지 않는다

작업 중에는 ~/gadgetool_data/runs의 파일에만 쓴다. DB가 느리거나 끊겨도 로봇과 정지는 기다리지 않는다."""
import argparse
import json
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

from rclpy.logging import get_logger

from gt_control.common import settings
from gt_task.places import NAMES, Graph, PlaceError
from gt_voice.command import ENDS

log = get_logger("runs")
WAIT = "확인 대기"            # 사람을 기다린 시간. 로봇이 쓴 시간과 따로 센다


def folder():
    return Path(settings.DATA_DIR) / "runs"


def commit():
    try:
        got = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=2)
        return got.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


class RunLog:
    """TaskState.tell이 알리는 단계를 그대로 받아 적는다. 못 적어도 작업은 이어 간다."""

    def __init__(self, by, clock=time.time):
        self.by, self.clock, self.commit = by, clock, commit()
        self.now, self.lock = None, threading.Lock()

    def start(self, action, tool):
        with self.lock:
            at = self.clock()
            self.now = dict(id=f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(at))}_{int(at * 1000) % 1000:03d}", by=self.by,
                            commit=self.commit, action=action, tool=tool, started=at, ended=None, result="", why="", steps=[], moves=[])
            self.write()                                         # 도중에 꺼져도 시작한 것은 남는다

    def step(self, kind, text):
        with self.lock:
            run = self.now
            if not run:
                return
            at = self.clock()
            if run["steps"] and run["steps"][-1]["sec"] is None:
                run["steps"][-1]["sec"] = round(at - run["steps"][-1]["at"], 2)
            if kind in ENDS:
                run.update(ended=at, result=kind, why=text)
                self.write()
                self.now = None
            elif not run["steps"] or (run["steps"][-1]["kind"], run["steps"][-1]["name"]) != (kind, text):
                run["steps"].append(dict(kind=kind, name=text, at=at, sec=None))
            else:
                run["steps"][-1]["sec"] = None                   # 같은 단계를 다시 알린 것이다

    def moved(self, tool, start, end, ok=True, why=""):
        """공구 하나를 옮긴 것. start, end는 후크 id 목록이나 자리 이름("책상", "작업자 손")"""
        with self.lock:
            if self.now:
                self.now["moves"].append(dict(tool=tool, start=start, end=end, ok=ok, why=why))

    def write(self):
        try:
            folder().mkdir(exist_ok=True)
            path = folder() / f"{self.now['id']}.json"
            part = path.with_suffix(".part")
            part.write_text(json.dumps(self.now, ensure_ascii=False, indent=1))
            part.replace(path)
        except OSError as why:
            log.warning(f"작업 기록을 쓰지 못했습니다: {why}")


def load():
    out = []
    for path in sorted(folder().glob("*.json")):
        try:
            out.append(json.loads(path.read_text()))
        except ValueError:
            log.warning(f"읽지 못한 기록: {path}")
    return out


def summary(runs):
    """[(작업, 공구, 횟수, 완료, 로봇이 쓴 시간의 가운데 값)]과 [(단계, 횟수, 평균 초)]. 사람을 기다린 시간은 뺀다."""
    groups, steps = defaultdict(list), defaultdict(list)
    for r in runs:
        groups[r["action"], r["tool"]].append(r)
        for s in r["steps"]:
            if s["kind"] != WAIT and s["sec"] is not None and r["result"] == "완료":
                steps[s["name"]].append(s["sec"])
    rows = []
    for (action, tool), rs in sorted(groups.items()):
        took = sorted(r["ended"] - r["started"] - sum(s["sec"] or 0 for s in r["steps"] if s["kind"] == WAIT) for r in rs if r["result"] == "완료")
        rows.append((action, tool, len(rs), len(took), round(took[len(took) // 2], 1) if took else None))
    return rows, sorted(((n, len(v), round(sum(v) / len(v), 1)) for n, v in steps.items()), key=lambda s: -s[1] * s[2])


# 명령 하나가 Run, 그 안에서 공구 하나를 옮긴 것이 Move, 시간을 잰 토막이 Step이다.
RUN = """MERGE (r:Run {id: $id}) SET r.by = $by, r.commit = $commit, r.action = $action, r.started = $started, r.ended = $ended,
    r.result = $result, r.why = $why
WITH r OPTIONAL MATCH (r)-[:HAD|DID]->(old) DETACH DELETE old"""
ASKED = "MATCH (r:Run {id: $id}), (t:Tool {name: $tool}) MERGE (r)-[:ASKED_FOR]->(t)"
STEPS = """MATCH (r:Run {id: $id}) UNWIND $steps AS s
CREATE (r)-[:HAD]->(:Step {no: s.no, kind: s.kind, name: s.name, at: s.at, sec: s.sec})"""
MOVES = """MATCH (r:Run {id: $id}) UNWIND $moves AS m MATCH (t:Tool {name: m.tool})
CREATE (r)-[:DID]->(v:Move {no: m.no, ok: m.ok, why: m.why})-[:OF_TOOL]->(t)
FOREACH (p IN m.from_place | MERGE (a:Place {name: p}) CREATE (v)-[:FROM]->(a))
FOREACH (p IN m.to_place | MERGE (b:Place {name: p}) CREATE (v)-[:TO]->(b))
WITH v, m OPTIONAL MATCH (f:Hook) WHERE f.id IN m.from_hooks
WITH v, m, collect(f) AS fs OPTIONAL MATCH (h:Hook) WHERE h.id IN m.to_hooks
WITH v, fs, collect(h) AS hs
FOREACH (f IN fs | CREATE (v)-[:FROM]->(f)) FOREACH (h IN hs | CREATE (v)-[:TO]->(h))"""


def statements(run):
    def split(at):
        return ([], [at]) if isinstance(at, str) else (list(at), [])
    moves = []
    for no, m in enumerate(run["moves"]):
        (fh, fp), (th, tp) = split(m["start"]), split(m["end"])
        moves.append(dict(no=no, tool=m["tool"], ok=m["ok"], why=m["why"], from_hooks=fh, from_place=fp, to_hooks=th, to_place=tp))
    head = {k: run[k] for k in ("id", "by", "commit", "action", "started", "ended", "result", "why")}
    return [(RUN, head), (ASKED, dict(id=run["id"], tool=run["tool"])),
            (STEPS, dict(id=run["id"], steps=[dict(s, no=i) for i, s in enumerate(run["steps"])])),
            (MOVES, dict(id=run["id"], moves=moves))]


def send(runs, graph):
    graph.run(("CREATE CONSTRAINT run_id IF NOT EXISTS FOR (r:Run) REQUIRE r.id IS UNIQUE", {}))
    for run in runs:
        graph.run(*statements(run))
    return len(runs)


def main():
    parser = argparse.ArgumentParser(prog="runs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("show", "send"))
    args = parser.parse_args()
    runs = load()
    if args.what == "send":
        try:
            log.info(f"{send(runs, Graph())}개를 DB에 넣었습니다.")
        except PlaceError as why:
            raise SystemExit(str(why)) from None
        return
    rows, steps = summary(runs)
    for action, tool, n, done, sec in rows:
        log.info(f"{action} {NAMES.get(tool, tool or '전부')}: {n}번 중 {done}번 완료" + (f", 로봇 시간 가운데 값 {sec}초" if sec is not None else ""))
    for name, n, sec in steps[:10]:
        log.info(f"  {sec}초 x {n}번  {name}")


if __name__ == "__main__":
    main()
