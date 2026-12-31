"""걸이판 그림에서 고른 두 구멍이 그대로 저장 요청에 들어가는지 본다."""
import subprocess
from pathlib import Path

OLD = "--experimental-default-type=module"      # 새 Node에는 없는 옵션이고, 없어도 import를 알아본다
NODE = ["node", OLD if subprocess.run(["node", OLD, "-e", ""], capture_output=True).returncode == 0 else "--input-type=module", "-e"]


def test_board():
    subprocess.run([*NODE, """
        import assert from "node:assert/strict";
        import { board } from "./board.js";

        const nodes = {};
        function element() {
          return {
            children: [], classList: { toggle() {}, contains() { return false; } },
            addEventListener(type, work) { this[type] = work; },
            replaceChildren() { this.children = []; },
            append(item) { this.children.push(item); },
            setAttribute() {}, toggleAttribute() {}, querySelector() {}, focus() { this.onfocus(); },
          };
        }
        const get = id => nodes[id] ??= element();
        globalThis.document = { getElementById: get, createElement: element };
        globalThis.matchMedia = () => ({ matches: false });
        globalThis.DOMPoint = class {
          constructor(x, y) { this.x = x; this.y = y; }
          matrixTransform(fn) { return fn(this); }
        };
        const front = get("front"), gaps = get("gaps"), acts = get("acts");
        front.getScreenCTM = () => ({ inverse: () => p => ({ x: (p.x - 42) * 2, y: (p.y - 80) * 2 }) });
        const click = (text, parent = acts) => parent.children.find(b => b.textContent === text).onclick({detail: 1});
        const key = key => gaps.onkeydown({key, preventDefault() {}});

        for (const move of [false, true]) for (const [x, left] of [
          [-0.3, 0], [0.5, 0], [4.9, 4], [5.1, 5], [5.5, 5], [18.5, 18], [19.3, 18],
          ["keys", 5], ["touch", 5],
        ]) {
          let sent;
          const hooks = move ? [{id: "h", no: 7, row: 1, cols: [4, 5], kind: "bent", tools: []}] : [];
          board(msg => { sent = msg; }, () => {}).show({ok: true, hooks, homes: {}, lying: [], version: "v"}, true);
          click("후크 고치기");
          if (move) {
            front.click({target: {closest: () => ({dataset: {index: "0"}})}, preventDefault() {}});
            click("옮기기");
          }
          const label = "2행 " + left + "-" + (left + 1) + "열";
          if (x === "keys") {
            gaps.focus();
            if (!move) {
              key("ArrowDown");
              for (let i = 0; i < 4; i++) key("ArrowRight");
            }
            key("ArrowDown");
            key("ArrowRight");
            assert(get("layers").textContent.includes(label));
            key(move ? " " : "Enter");
          } else {
            const event = {detail: 1, clientX: 42 + (x === "touch" ? 4.5 : x) * 25.15 / 2, clientY: 80 + 1.8 * 25.15 / 2};
            gaps.onpointermove(event);
            if (x !== "touch") assert(get("layers").textContent.includes(label));
            gaps.onclick(event);
            if (x === "touch") click("오른쪽", acts.children[0]);
          }
          assert(get("about").textContent.includes(label));
          click(move ? "여기로 옮기기" : "휜 후크 추가");
          click("이대로 저장");
          assert.deepEqual(sent, {type: "hooks", version: "v",
            hooks: [{id: move ? "h" : null, row: 2, cols: [left, left + 1], kind: "bent"}]});
        }
    """], cwd=Path(__file__).parents[1] / "static", check=True)


def test_꽂이_칸의_상태와_버튼():
    subprocess.run([*NODE, """
        import assert from "node:assert/strict";
        import { board, cup } from "./board.js";

        const nodes = {};
        const element = () => ({
          children: [], classList: { toggle() {}, contains() { return false; } }, addEventListener() {},
          replaceChildren() { this.children = []; }, append(...items) { this.children.push(...items); },
          setAttribute() {}, toggleAttribute() {}, querySelector() {}, getBoundingClientRect() { return { top: 0 }; },
        });
        const get = id => nodes[id] ??= element();
        globalThis.document = { getElementById: get, createElement: element };
        globalThis.matchMedia = () => ({ matches: false });
        const labels = { file: "쇠줄", screwdriver: "드라이버" }, stand = [{ no: 1, tool: "file" }, { no: 2, tool: "screwdriver" }];
        const now = (...inside) => ({ ok: true, hooks: [], homes: {}, version: "v", stand, lying: inside.map(tool => ({ tool, place: "꽂이" })) });
        const open = (tool, ...inside) => {
          const said = [], rack = board(() => true, text => said.push(text));
          rack.names(labels); rack.show(now(...inside), false); rack.pick(tool);
          return { said, about: get("about").textContent, buttons: get("acts").children.map(b => b.textContent), acts: get("acts").children };
        };

        const inside = open("file", "file");
        assert(!inside.buttons.includes("로봇에게 꽂아 달라고 하기"));
        inside.acts.find(b => b.textContent === "로봇에게 가져다 달라고 하기").onclick();
        assert.deepEqual(inside.said, ["쇠줄 가져다줘"]);
        const blocked = open("screwdriver", "file");
        assert(blocked.about.includes("쇠줄을 먼저 빼 주세요") && blocked.buttons.includes("꽂이에 꽂혀 있어요"));
        assert(!open("screwdriver").about.includes("먼저"));
        assert(open("file").about.includes("드라이버를 먼저 꽂아"));
        assert(!open("file", "screwdriver").about.includes("먼저"));

        const drawn = cup(now("file"), labels, "file");
        assert(drawn.includes("꽂혀 있음") && drawn.includes("위치 모름") && drawn.includes('class="cell on"') && drawn.includes("tabindex"));
    """], cwd=Path(__file__).parents[1] / "static", check=True)
