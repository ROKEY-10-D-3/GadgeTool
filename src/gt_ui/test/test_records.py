"""첫 화면의 공구 기록 칸이 DB 기록에서 자리를 읽고, 바뀐 공구를 찾는지 확인한다."""
import subprocess
from pathlib import Path


def test_spots_and_changes():
    subprocess.run(["node", "--input-type=module", "-e", """
        import assert from "node:assert/strict";
        import { readFileSync } from "node:fs";
        const code = readFileSync("records.js", "utf8");
        const { spots, changes } = await import("data:text/javascript," + encodeURIComponent(code));
        const hook = (no, ...tools) => ({ no, tools: tools.map((tool) => ({ tool })) });
        const before = spots({ hooks: [hook(2, "hammer"), hook(1, "hammer"), hook(3)], lying: [{ tool: "file", place: "꽂이" }] });
        assert.deepEqual(before, { hammer: "1·2번 후크", file: "꽂이" });
        assert.deepEqual(changes(before, before), []);
        const after = spots({ hooks: [hook(1), hook(2), hook(3, "wrench")], lying: [{ tool: "file", place: "꽂이" }] });
        assert.deepEqual(changes(before, after).sort(), ["hammer", "wrench"]);
        assert.deepEqual(spots({ ok: false }), {});
    """], cwd=Path(__file__).parents[1] / "static", check=True)
