// 걸이판을 마주 본 그림. 후크 번호, 정해 둔 자리(그림자), 지금 걸린 공구를 보여 주고 고친다.
import { $, notice } from "./common.js";
import { SHAPES } from "./tools.js";

export const PITCH = 25.15;                       // 구멍 간격(mm). 그림의 단위도 mm다
const HANG = { hammer: 36, monkey_wrench: 38, monkey_wrench_blue: 38, wrench: 34 };       // 걸린 그림에서 후크에 닿는 높이. 나머지는 위쪽 끝
const TURNED = { wrench: "rotate(180 50 86)" };      // tools.js의 그림과 달리 구멍 쪽을 위로 건다
const KIND = { bent: "휜 후크", straight: "곧은 후크" };
export const at = (hook) => [(hook.cols[0] + hook.cols[1]) / 2 * PITCH, hook.row * PITCH];
const told = (nos) => `${nos.join(", ")}번`;
const when = (t) => t ? new Date(t * 1000).toLocaleString("ko", { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" }) : "";

const STEPS = { ArrowLeft: [0, -1, "왼쪽"], ArrowRight: [0, 1, "오른쪽"], ArrowUp: [-1, 0, "위"], ArrowDown: [1, 0, "아래"] };

function gap(row, left) {
  left = Math.max(0, Math.min(18, left));
  return { row: Math.max(0, Math.min(19, row)), cols: [left, left + 1] };
}

function nearest(event) {
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform($("front").getScreenCTM().inverse());
  return gap(Math.round(point.y / PITCH), Math.floor(point.x / PITCH));
}

// spots는 걸린 후크들의 자리
export function figure(name, spots, look) {
  if (!spots.length) return "";
  const x = spots.reduce((sum, p) => sum + p[0], 0) / spots.length;
  return `<g class="${look}" transform="translate(${x - 55} ${spots[0][1] - (HANG[name] || 12) * 1.1}) scale(1.1)"><g transform="${TURNED[name] || ""}">${SHAPES[name] || ""}</g></g>`;
}

const inCup = (now, name) => now.lying.some((t) => t.tool === name && t.place === "꽂이");

function cupState(now, name) {
  const nos = now.hooks.filter((h) => h.tools.some((t) => t.tool === name)).map((h) => h.no);
  if (nos.length) return told(nos) + "에 걸림";
  const place = now.lying.find((t) => t.tool === name)?.place;
  return !place ? "위치 모름" : place === "꽂이" ? "꽂혀 있음" : (place === "table" ? "책상" : place) + "에 있음";
}

// 꽂이. 꽂혀 있으면 짙게, 아니면 옅게 그린다. 쇠줄 그림은 손잡이가 아래라 뒤집는다. chosen은 고른 공구다
export function cup(now, labels, chosen = "") {
  return (now.stand || []).map(({ no, tool }, i) => {
    const x = i * 150, on = chosen === tool, name = labels[tool] || tool, state = cupState(now, tool);
    const button = ` tabindex="0" role="button" aria-pressed="${on}" aria-label="꽂이 ${no}번 ${name}, ${state}"`;
    return `<g class="cell${on ? " on" : ""}" data-tool="${tool}"${button}><rect class="hit" x="${x}" y="0" width="150" height="100"/>
      <g class="${inCup(now, tool) ? "hung" : "home"}" transform="translate(${x + 48} 2) scale(.54)"><g transform="${tool === "file" ? "rotate(180 50 85)" : ""}">${SHAPES[tool] || ""}</g></g>
      <rect class="cup" x="${x + 2}" y="57" width="146" height="41"/><text x="${x + 75}" y="75">${no}번 ${name}</text><text class="cup-state" x="${x + 75}" y="92">${state}</text></g>`;
  }).join("");
}

export function board(send, write) {
  let now = { ok: false, note: "걸이판을 불러오는 중입니다." };
  let draft = null, local = false, robot = "";
  let labels = {};
  let tool = "";
  let hooks = [];                          // 고른 후크의 id
  let drawn = "", mode = "", pending = "", swap = 0;
  const label = (name) => labels[name] || name;
  const stale = (t) => !!t && Date.now() / 1000 - t >= 600;
  const stamp = (t, who) => [when(t) || "시각 모름", who || "확인자 모름", stale(t) ? "오래된 기록" : ""].filter(Boolean).join(" · ");
  const layers = (h) => h.tools.map((t) => (h.tools.length > 1 ? (t.depth ? "앞 " : "뒤 ") : "") + label(t.tool)).join(" / ");

  const byId = (id) => now.hooks.find((h) => h.id === id);
  const nos = (ids) => ids.map((id) => byId(id)?.no).filter(Boolean).sort((a, b) => a - b);
  const home = (name) => now.homes?.[name] || [];
  const hanging = (name) => now.hooks.filter((h) => h.tools.some((t) => t.tool === name)).map((h) => h.id);
  const spots = (ids) => ids.map(byId).filter(Boolean).map(at);
  const cell = (name) => now.stand?.find((c) => c.tool === name);
  const same = (a, b) => a.length === b.length && a.every((x) => b.includes(x));

  const spot = (h) => `${h.row}행 ${h.cols.join("-")}열`;
  const describe = (h) => spot(h) + " " + KIND[h.kind];
  const warning = () => robot === "fake" ? "연습용이어도 후크 파일은 실제로 바뀌어요." :
    robot === "remote" ? "로봇 노트북에도 같은 파일이 있어야 해요." : "";

  function editing(out) {
    const { items, selected, pair, moving } = draft;
    out += '<rect id="gaps" x="-18" y="-18" width="514" height="514" tabindex="0" role="button" aria-label="방향키로 구멍 사이를 고르고 Enter로 선택"/>';
    for (const [i, h] of items.entries()) {
      const [x, y] = at(h);
      out += `<g class="hook ${h.kind}${i === selected ? " on" : ""}" data-index="${i}" ${moving && i === selected ? 'pointer-events="none"' : 'tabindex="0"'} role="button" aria-label="${describe(h)}">
        <rect x="${x - 24}" y="${y - 11}" width="48" height="22" rx="${h.kind === "bent" ? 11 : 2}"/>
        <text x="${x}" y="${y + 6}">${h.no || "+"}</text></g>`;
    }
    if (pair) {
      const [x, y] = at(pair);
      out += `<rect class="preview" x="${x - 24}" y="${y - 11}" width="48" height="22" rx="10"/>`;
    }
    $("front").innerHTML = out + '<rect id="aim" class="preview" width="48" height="22" rx="10" visibility="hidden"/>';
    const gaps = $("gaps"), aim = $("aim");
    const hint = moving ? "옮길 두 구멍 사이를 누르세요." : "두 구멍 사이는 추가 · 후크는 이동, 종류 바꾸기, 빼기";
    $("layers").textContent = hint;
    let cursor = pair || (moving ? items[selected] : gap(0, 0));
    function show(place) {
      cursor = place;
      const [x, y] = at(place);
      aim.setAttribute("x", x - 24);
      aim.setAttribute("y", y - 11);
      aim.setAttribute("visibility", "visible");
      $("layers").textContent = spot(place) + " · 방향키로 이동, Enter로 선택";
    }
    function hide() {
      aim.setAttribute("visibility", "hidden");
      $("layers").textContent = hint;
    }
    gaps.onpointermove = (event) => show(nearest(event));
    gaps.onpointerleave = gaps.onblur = hide;
    gaps.onfocus = () => show(cursor);
    gaps.onclick = (event) => selectGap(event.detail ? nearest(event) : cursor);
    gaps.onkeydown = (event) => {
      const step = STEPS[event.key];
      if (step) {
        event.preventDefault();
        show(gap(cursor.row + step[0], cursor.cols[0] + step[1]));
      } else if (["Enter", " "].includes(event.key)) {
        event.preventDefault();
        selectGap(cursor);
        $("acts").querySelector(":scope > button")?.focus();
      }
    };
  }

  function update(selected = -1, moving = false, pair = null) {
    if (pending) return;
    Object.assign(draft, { selected, moving, pair });
    draw();
    $("panel").scrollTop = 0;
    if (matchMedia("(max-width: 860px)").matches) {
      if (moving && !pair) $("front").scrollIntoView({ block: "start" });
      else $("panel").scrollIntoView({ block: "nearest" });
    }
  }

  function selectGap({ row, cols }) {
    if (draft && now.ok) update(draft.moving ? draft.selected : -1, draft.moving, { row, cols });
  }

  function differences() {
    const lines = [];
    for (const old of draft.before) {
      const next = draft.items.find((h) => h.id === old.id);
      const what = [];
      if (!next) what.push("제거");
      else {
        if (spot(old) !== spot(next)) what.push("이동");
        if (old.kind !== next.kind) what.push("종류 바뀜");
      }
      if (!what.length) continue;
      const names = Object.keys(now.homes).filter((t) => home(t).includes(old.id)).map(label);
      lines.push(`${old.no}번 ${what.join(" · ")}  ${describe(old)} → ${next ? describe(next) : "없음"}` +
        (names.length ? "\n" + names.join(", ") + (next ? " 자리 확인 필요" : " 자리에서 빠짐") : ""));
    }
    for (const h of draft.items) if (!h.id) lines.push("추가  없음 → " + describe(h));
    return lines;
  }

  function editPanel() {
    const { items, selected, moving, pair, version } = draft;
    const h = items[selected];
    const lines = differences();
    $("chosen").textContent = "후크 고치기";
    $("about").textContent = "행과 열은 0부터 세요.\n" + warning();
    $("checked").textContent = lines.join("\n\n");
    if (version !== now.version) {
      $("about").textContent = "다른 곳에서 파일이 바뀌었어요. 그만두고 다시 시작해 주세요.";
    } else if (pair) {
      $("about").textContent += "\n" + (h ? spot(h) + " → " : "") + spot(pair);
      const arrows = document.createElement("div");
      arrows.className = "arrows";
      $("acts").append(arrows);
      for (const [dr, dc, text] of Object.values(STEPS)) {
        act(text, () => selectGap(gap(pair.row + dr, pair.cols[0] + dc)), "", arrows);
      }
      if (items.some((other) => other !== h && other.row === pair.row && other.cols.some((c) => pair.cols.includes(c))))
        $("about").textContent += " · 다른 후크와 겹쳐요.";
      else if (h) act("여기로 옮기기", () => { Object.assign(h, pair); update(); }, "main");
      else for (const [kind, name] of Object.entries(KIND))
        act(name + " 추가", () => { items.push({ id: null, ...pair, kind }); update(); });
      act("선택 취소", () => update());
    } else if (h) {
      $("about").textContent += "\n" + describe(h);
      if (moving) $("about").textContent += " · 옮길 두 구멍 사이를 누르세요.";
      else {
        const next = h.kind === "bent" ? "straight" : "bent";
        const occupied = h.id && byId(h.id)?.tools.length;
        if (occupied) $("about").textContent += "\n옮기거나 빼려면 먼저 공구를 치우고 기록을 고쳐 주세요.";
        else act("옮기기", () => { update(selected, true); $("gaps").focus({ preventScroll: true }); });
        act(KIND[next] + "로 바꾸기", () => { h.kind = next; update(); });
        if (!occupied) act("빼기", () => { items.splice(selected, 1); update(); }, "erase");
      }
      act("선택 취소", () => update());
    } else if (lines.length) {
      act("이대로 저장", () => save({ type: "hooks", version, hooks: items.map(({ id, row, cols, kind }) => ({ id, row, cols, kind })) }), "main");
    }
    act("그만두기", () => { draft = null; choose("", "", []); });
  }

  function front() {
    let out = '<rect class="sheet" x="-18" y="-18" width="514" height="514" rx="4"/>';
    for (let row = 0; row < 20; row++) for (let col = 0; col < 20; col++) out += `<circle class="pin" cx="${col * PITCH}" cy="${row * PITCH}" r="3.4"/>`;
    if (draft) return editing(out);
    for (const name of Object.keys(now.homes)) if (!same(home(name), hanging(name))) out += figure(name, spots(home(name)), "home");
    const stacked = now.hooks.filter((h) => h.tools.length > 1);
    $("layers").textContent = stacked.map((h) => `${h.no}번  ${layers(h)}`).join("\n");
    const ahead = new Set(stacked.flatMap((h) => h.tools.filter((t) => t.depth).map((t) => t.tool)));
    const names = new Set(now.hooks.flatMap((h) => h.tools.map((t) => t.tool)));
    for (const name of [...names].sort((a, b) => ahead.has(a) - ahead.has(b))) {
      if (!Object.hasOwn(SHAPES, name)) continue;
      const back = stacked.some((h) => h.tools.some((t) => t.tool === name && !t.depth));
      const look = ahead.has(name) ? "hung ahead" : back ? "hung back" : "hung";
      out += `<g data-tool="${name}" transform="translate(${back ? -16 : 0} 0)">${figure(name, spots(hanging(name)), look)}</g>`;
    }
    for (const hook of now.hooks) {
      const [x, y] = at(hook);
      const text = `${hook.no}번 ${KIND[hook.kind]}`;
      out += `<g class="hook ${hook.kind}${hooks.includes(hook.id) ? " on" : ""}" data-id="${hook.id}" tabindex="0" role="button" aria-pressed="${hooks.includes(hook.id)}" aria-label="${text}">
        <rect class="hit" x="${x - 25}" y="${y - 46}" width="50" height="72"/>
        <path class="moon" d="M${x - 15.5} ${y - 6}h31v6a15.5 15.5 0 0 1-31 0z"/><circle class="rod" cx="${x}" cy="${y}" r="4"/>
        <circle class="badge" cx="${x}" cy="${y - 26}" r="13"/><text x="${x}" y="${y - 20.5}">${hook.no}</text></g>`;
    }
    $("front").innerHTML = out;            // 서버가 만든 번호와 정해진 이름만 들어간다
  }

  function act(text, work, look = "", parent = $("acts")) {
    const button = document.createElement("button");
    button.textContent = text;
    button.className = look;
    button.disabled = !!pending;
    button.onclick = work;
    parent.append(button);
  }

  function choose(next, name = tool, ids = hooks) {
    mode = next; tool = name; hooks = ids;
    draw();
    $("panel").scrollTop = 0;
    const top = $("panel").getBoundingClientRect().top;
    if (matchMedia("(max-width: 860px)").matches && $("view").classList.contains("racked") && (top < $("task").offsetHeight || top > innerHeight - 280))
      $("panel").scrollIntoView({ block: "start" });
  }

  function save(message) {
    if (now.mark && !["hooks", "retry_hooks"].includes(message.type)) message = { ...message, mark: now.mark };      // 보고 있던 기록과 다르면 서버가 거절한다
    if (!pending && send(message)) { pending = message.type; draw(); }
  }

  function position(name) {
    const ids = hanging(name);
    if (ids.length) return told(nos(ids)) + "에 걸려 있음";
    const spot = now.lying.find((t) => t.tool === name)?.place;
    return spot === "table" ? "책상" : spot === "꽂이" ? "꽂이에 꽂혀 있음" : spot || "위치 모름";
  }

  function select(id) {
    if (!tool) return choose("", "", hooks.length === 1 && hooks[0] === id ? [] : [id]);
    if (!hooks.includes(id) && hooks.length >= 2) return notice("후크는 두 개까지예요. 고른 번호를 다시 누르면 빠져요.", true);
    const ids = hooks.includes(id) ? hooks.filter((h) => h !== id) : [...hooks, id];
    choose(mode === "home" ? "home" : "hung", tool, ids);
  }

  function numbers() {
    for (const hook of now.hooks) {
      const button = document.createElement("button");
      button.textContent = hook.no + "번";
      button.setAttribute("aria-pressed", hooks.includes(hook.id));
      button.onclick = () => select(hook.id);
      $("numbers").append(button);
    }
  }

  function toolPanel() {
    const mine = home(tool), hung = hanging(tool);
    const records = hung.map((id) => byId(id).tools.find((t) => t.tool === tool)).concat(now.lying.filter((t) => t.tool === tool));
    $("chosen").textContent = label(tool);
    $("about").textContent = position(tool) + (mine.length ? ` · 정한 자리 ${told(nos(mine))}` : " · 정한 자리 없음");
    $("checked").textContent = [...new Set(records.map((t) => stamp(t.seen_at, t.by)))].join("\n");
    if (mode === "gone" || mode === "clear") {
      $("about").textContent += mode === "gone" ? "\n지금 위치와 가림 기록을 지워요. 정한 자리는 남아요." : "\n정한 자리만 지워요. 지금 위치는 남아요.";
      act(mode === "gone" ? "위치 기록 지우기" : "정한 자리 지우기", () => save(mode === "gone" ? { type: "gone", tool } : { type: "home", tool, hooks: [] }), "erase");
      act("취소", () => choose(""));
      return;
    }
    if (mode === "lies") {
      $("about").textContent += "\n책상에 있다고 기록해요." + (hung.length ? ` ${told(nos(hung))}은 비었다고 바뀌어요.` : "");
      act("책상에 있어요", () => save({ type: "lies", tool }), "main");
      act("취소", () => choose(""));
      return;
    }
    if (mode === "hung" || mode === "home") {
      const place = mode === "home";
      $("about").textContent += "\n" + (place ? "정할 자리" : "지금 걸린 곳") + "의 후크를 고르세요. 망치는 두 개예요.";
      if (hooks.length) {
        const where = told(nos(hooks));
        const others = new Set(hooks.flatMap((id) => byId(id).tools.map((t) => t.tool)).filter((name) => name !== tool));
        if (!place && others.size) {
          $("about").textContent += `\n${where}에 ${[...others].map(label).join(", ")}도 있어요. 그 앞에 겹쳐 걸렸나요?`;
          act("앞에 겹쳐 걸렸어요", () => save({ type: "hung", tool, hooks, front: true }), "main");
        } else {
          act(where + (place ? "을 자리로 정하기" : "에 걸려 있어요"), () => save({ type: mode, tool, hooks }), "main");
        }
        if (!place && !same(mine, hooks)) act(where + "을 자리로 정하기", () => save({ type: "home", tool, hooks }));
      }
      act("취소", () => choose("", tool, []));
      return;
    }
    if (cell(tool)) {
      const there = inCup(now, tool);
      $("about").textContent = `${position(tool)} · 꽂이 ${cell(tool).no}번 칸에 두는 공구`;
      // 쇠줄이 1번 칸에 있으면 2번 칸에 손이 들어가지 못한다(gt_task/stand.py의 order)
      if (!there && tool === "screwdriver" && cell("file") && inCup(now, "file"))
        $("about").textContent += `\n${label("file")}이 꽂혀 있어 로봇 손이 들어갈 자리가 없어요. ${label("file")}을 먼저 빼 주세요.`;
      else if (!there && tool === "file" && cell("screwdriver") && !inCup(now, "screwdriver"))
        $("about").textContent += `\n${label("screwdriver")}도 꽂을 거면 ${label("screwdriver")}를 먼저 꽂아 주세요.`;
      if (there) act("로봇에게 가져다 달라고 하기", () => write(`${label(tool)} 가져다줘`), "main");
      else act("꽂이에 꽂혀 있어요", () => save({ type: "stands", tool }), "main");
      act("책상에 있어요", () => choose("lies"));
      act("어디 있는지 몰라요", () => choose("gone"));
      if (!there) act("로봇에게 꽂아 달라고 하기", () => write(`${label(tool)} 꽂아 줘`));
      act("다른 공구 보기", () => choose("", "", []));
      return;
    }
    act("여기 걸려 있어요", () => choose("hung"), "main");
    if (mine.length && !hung.length && mine.every((id) => byId(id)?.tools.length === 0))
      act(`정한 자리(${told(nos(mine))})에 걸려 있어요`, () => save({ type: "hung", tool, hooks: mine }));
    act("책상에 있어요", () => choose("lies"));
    act("어디 있는지 몰라요", () => choose("gone"));
    act("자리 정하기", () => choose("home"));
    if (mine.length) act("자리 지우기", () => choose("clear"));
    if (mine.length && !hung.length) act("로봇에게 자리에 걸어 달라고 하기", () => write(`${label(tool)} 걸어 놔`));
    act("다른 공구 보기", () => choose("", "", []));
  }

  function panel() {
    for (const id of ["acts", "numbers", "places", "checked"]) $(id).replaceChildren();
    if (!now.ok) {
      $("chosen").textContent = "걸이판을 볼 수 없어요";
      $("about").textContent = now.note;
      if (local && now.retry) act("DB 다시 맞추기", () => save({ type: "retry_hooks" }));
      return;
    }
    if (draft) return editPanel();
    if (local && !mode && !tool && !hooks.length) act("후크 고치기", (event) => {
      $("hook-note").textContent = "";
      draft = { version: now.version, before: now.hooks, selected: -1, items: now.hooks.map((h) => ({ ...h })) };
      draw();
      if (!event.detail) $("gaps").focus();
      $("panel").scrollTop = 0;
      if (matchMedia("(max-width: 860px)").matches) $("front").scrollIntoView({ block: "start" });
    });
    if (["", "hung", "home"].includes(mode) && !cell(tool)) numbers();
    if (tool) return toolPanel();
    if (hooks.length === 1) {
      const hook = byId(hooks[0]);
      $("chosen").textContent = `${hook.no}번 ${KIND[hook.kind]}`;
      $("about").textContent = `${hook.row}행 ${hook.cols.join("-")}열 · ${layers(hook) || hook.state}`;
      $("checked").textContent = hook.tools.length ? hook.tools.map((t) => `${label(t.tool)} · ${stamp(t.seen_at, t.by)}`).join("\n") : stamp(hook.checked_at, hook.checked_by);
      if (mode === "empty") {
        for (const t of hook.tools) $("about").textContent += `\n${label(t.tool)} (${position(t.tool)}) 위치와 가림 기록을 지워요.`;
        $("about").textContent += `\n${hook.no}번만 비었다고 기록해요. 정한 자리는 남아요.`;
        act(`${hook.no}번 비어 있음 확인`, () => save({ type: "empty", hook: hook.id }), "erase");
      } else if (mode === "number") {
        for (const other of now.hooks) if (other !== hook) act(`${other.no}번과 번호 바꾸기`, () => { swap = other.no; choose("swap"); });
      } else if (mode === "swap") {
        $("about").textContent += `\n${hook.no}번과 ${swap}번의 번호를 맞바꿔요. 실제 판에 붙인 번호와 말로 부르는 번호도 같아야 해요.`;
        act(`${hook.no}번 ↔ ${swap}번 바꾸기`, () => save({ type: "number", hook: hook.id, no: swap }), "main");
      } else if (mode === "pick") {
        $("about").textContent += "\n아래에서 공구를 고르세요.";
      } else {
        act("비어 있어요", () => choose("empty"));
        act("공구가 걸려 있어요", () => choose("pick"), "main");
        act("번호 바꾸기", () => choose("number"));
      }
      act("취소", () => choose("", "", []));
      if (mode !== "pick") return;
    } else {
      $("chosen").textContent = hooks.length ? told(nos(hooks)) + " 후크" : "후크와 공구 자리";
      $("about").textContent = "공구나 후크 번호를 누르면 기록을 고칠 수 있어요.";
      if (!hooks.length) {
        act("지금 상태 저장해 놔", () => write("거치대 상태 저장해 놔"));
        act("정리해 줘", () => write("정리해 줘"));
      }
      const last = Math.max(0, ...now.hooks.map((h) => h.checked_at || 0));
      const unknown = now.hooks.filter((h) => h.state === "확인 못 함" && !h.tools.length).map((h) => h.no);
      $("checked").textContent = [last ? `마지막 확인 ${when(last)}${stale(last) ? " · 오래된 기록" : ""}` : "", unknown.length ? `${told(unknown)}은 지금 상태를 몰라요.` : "",
        now.saved ? `${when(now.saved.at)}에 저장한 상태${now.saved.changes.length ? "에서: " + now.saved.changes.join(" ") : "와 같음"}` : ""].filter(Boolean).join("\n");
    }
    for (const name of Object.keys(labels)) {
      const row = document.createElement("li"), button = document.createElement("button"), side = document.createElement("span");
      button.textContent = label(name);
      side.textContent = position(name) + (cell(name) ? ` · 꽂이 ${cell(name).no}번 칸` : home(name).length ? ` · 자리 ${told(nos(home(name)))}` : "");
      button.append(side);
      button.onclick = () => pick(name);
      row.append(button);
      $("places").append(row);
    }
  }

  function draw() {
    const ages = now.ok && [...now.hooks, ...now.lying, ...now.hooks.flatMap((h) => h.tools)].map((r) => stale(r.seen_at || r.checked_at));
    const key = JSON.stringify([now, tool, hooks, labels, mode, pending, ages, draft, local, robot]);
    if (key === drawn) return;
    drawn = key;
    const focus = document.activeElement?.dataset?.id, held = document.activeElement?.closest?.("#cup .cell")?.dataset.tool;
    $("front").classList.toggle("editing", !!draft);
    $("front").toggleAttribute("hidden", !now.ok);
    if (now.ok) front(); else $("layers").textContent = "";
    $("cup").toggleAttribute("hidden", !now.ok || !!draft || !now.stand?.length);
    $("cup").innerHTML = now.ok ? cup(now, labels, tool) : "";
    panel();
    if (focus) $("front").querySelector(`[data-id="${focus}"]`)?.focus({ preventScroll: true });
    if (held) $("cup").querySelector(`[data-tool="${held}"]`)?.focus({ preventScroll: true });
    if ($("view").classList.contains("racked")) for (const button of $("tools").children) button.classList.toggle("on", button.dataset.name === tool);
  }

  function pick(name) {
    if (draft) return;
    if (tool === name) return choose("", "", []);
    const ids = !tool && now.ok && !cell(name) ? hooks : [];
    choose(ids.length ? "hung" : "", name, ids);
  }

  function press(event) {
    if (event.type === "keydown" && !["Enter", " "].includes(event.key)) return;
    if (draft) {
      if (pending || !now.ok) return;
      const i = event.target.closest?.("[data-index]")?.dataset.index;
      if (i !== undefined) {
        event.preventDefault();
        if (draft.moving) return notice("다른 후크와 겹쳐요. 빈 두 구멍 사이를 눌러 주세요.", true);
        update(+i);
        if (event.type === "keydown") $("acts").firstElementChild?.focus();
      }
      return;
    }
    const id = event.target.closest?.("[data-id]")?.dataset.id;
    const name = event.target.closest?.("[data-tool]")?.dataset.tool;
    if (!id && !name) return;
    event.preventDefault();
    if (id) select(id); else pick(name);
  }
  $("front").addEventListener("click", press);
  $("front").addEventListener("keydown", press);
  $("cup").addEventListener("click", press);
  $("cup").addEventListener("keydown", press);
  $("see-board").addEventListener("click", () => { drawn = ""; draw(); });
  return {
    pick,
    point(ids) { if (!draft) choose("", "", now.ok ? ids.filter(byId) : []); },
    names(all) { labels = all; draw(); },
    result(data) {
      if (!pending || data.of !== pending) return;
      pending = "";
      if (data.type === "refused") return draw();     // common.js가 거절한 이유를 그대로 보여 준다
      if (["hooks", "retry_hooks"].includes(data.of)) {
        draft = null;
        $("hook-note").textContent = (data.note || "후크 파일과 DB를 맞췄어요.") + " " + warning();
        notice($("hook-note").textContent, !!data.note);
      } else notice("걸이판 기록을 고쳤어요.");
      choose("", tool, tool ? [] : hooks);
    },
    closed() { draft = null; local = false; pending = ""; mode = ""; hooks = []; draw(); },
    show(shelf, here, how) {
      local = here; robot = how;
      if (!local) draft = null;
      if (now.retry && shelf.ok) $("hook-note").textContent = "후크 파일과 DB를 다시 맞췄어요. " + warning();
      if (["gone", "clear", "empty", "lies", "swap"].includes(mode) && JSON.stringify(now) !== JSON.stringify(shelf)) mode = "";
      now = shelf;
      hooks = now.ok ? hooks.filter(byId) : [];
      draw();
    },
  };
}
