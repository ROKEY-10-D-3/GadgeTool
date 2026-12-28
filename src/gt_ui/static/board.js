// 걸이판을 마주 본 그림. 후크 번호, 정해 둔 자리(그림자), 지금 걸린 공구를 보여 주고 고친다.
import { $ } from "./common.js";
import { SHAPES } from "./tools.js";

const PITCH = 25.15;                       // 구멍 간격(mm). 그림의 단위도 mm다
const HANG = { hammer: 36, monkey_wrench: 38, wrench: 34 };       // 걸린 그림에서 후크에 닿는 높이. 나머지는 위쪽 끝
const TURNED = { wrench: "rotate(180 50 86)" };      // tools.js의 그림과 달리 구멍 쪽을 위로 건다
const KIND = { bent: "휜 후크", straight: "곧은 후크" };
const at = (hook) => [(hook.cols[0] + hook.cols[1]) / 2 * PITCH, hook.row * PITCH];
const told = (nos) => `${nos.join(", ")}번`;
const when = (t) => t ? new Date(t * 1000).toLocaleString("ko", { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" }) : "";

export function board(send, write) {
  let now = { ok: false, note: "걸이판을 불러오는 중입니다." };
  let labels = {};
  let tool = "";
  let hooks = [];                          // 고른 후크의 id
  let drawn = "";

  const byId = (id) => now.hooks.find((h) => h.id === id);
  const nos = (ids) => ids.map((id) => byId(id)?.no).filter(Boolean).sort((a, b) => a - b);
  const home = (name) => now.homes?.[name] || [];
  const hanging = (name) => now.hooks.filter((h) => h.tools.some((t) => t.tool === name)).map((h) => h.id);
  const same = (a, b) => a.length === b.length && a.every((x) => b.includes(x));

  function figure(name, ids, look) {
    const spots = ids.map(byId).filter(Boolean).map(at);
    if (!spots.length) return "";
    const x = spots.reduce((sum, p) => sum + p[0], 0) / spots.length;
    return `<g class="${look}" transform="translate(${x - 55} ${spots[0][1] - (HANG[name] || 12) * 1.1}) scale(1.1)"><g transform="${TURNED[name] || ""}">${SHAPES[name] || ""}</g></g>`;
  }

  function front() {
    let out = '<rect class="sheet" x="-18" y="-18" width="514" height="514" rx="4"/>';
    for (let row = 0; row < 20; row++) for (let col = 0; col < 20; col++) out += `<circle class="pin" cx="${col * PITCH}" cy="${row * PITCH}" r="3.4"/>`;
    for (const name of Object.keys(now.homes)) if (!same(home(name), hanging(name))) out += figure(name, home(name), "home");
    for (const name of new Set(now.hooks.flatMap((h) => h.tools.map((t) => t.tool)))) out += figure(name, hanging(name), "hung");
    for (const hook of now.hooks) {
      const [x, y] = at(hook);
      const text = `${hook.no}번 ${KIND[hook.kind]}, ${hook.tools.map((t) => labels[t.tool]).join(", ") || hook.state}`;
      out += `<g class="hook ${hook.kind}${hooks.includes(hook.id) ? " on" : ""}" data-id="${hook.id}" tabindex="0" role="button" aria-pressed="${hooks.includes(hook.id)}" aria-label="${text}">
        <rect class="hit" x="${x - 25}" y="${y - 46}" width="50" height="72"/>
        <path class="moon" d="M${x - 15.5} ${y - 6}h31v6a15.5 15.5 0 0 1-31 0z"/><circle class="rod" cx="${x}" cy="${y}" r="4"/>
        <circle class="badge" cx="${x}" cy="${y - 26}" r="13"/><text x="${x}" y="${y - 20.5}">${hook.no}</text></g>`;
    }
    $("front").innerHTML = out;            // 서버가 만든 번호와 정해진 이름만 들어간다
  }

  function act(text, work, main = false, off = false) {
    const button = document.createElement("button");
    button.textContent = text;
    button.disabled = off;
    if (main) button.className = "main";
    button.onclick = work;
    $("acts").append(button);
  }

  function panel() {
    $("acts").replaceChildren();
    $("places").replaceChildren();
    $("checked").textContent = "";
    if (!now.ok) { $("chosen").textContent = "걸이판을 볼 수 없어요"; $("about").textContent = now.note; return; }
    if (tool) {
      const mine = home(tool), hung = hanging(tool), lies = now.lying.find((l) => l.tool === tool);
      $("chosen").textContent = labels[tool];
      $("about").textContent = [mine.length ? `자리는 ${told(nos(mine))}` : "자리가 아직 없어요. 그림에서 후크를 고르세요.",
        hung.length ? `지금 ${told(nos(hung))}에 걸려 있음` : lies ? `${when(lies.seen_at)}에 ${lies.place}에서 봄` : ""].filter(Boolean).join("\n");
      if (hooks.length && !same(hooks, mine)) act(`${told(nos(hooks))}을 자리로 정하기`, () => send({ type: "home", tool, hooks }), true);
      if (mine.length && !hung.length) act("자리에 걸어 놔", () => write(`${labels[tool]} 걸어 놔`), same(hooks, mine));
      if (hooks.length && !same(hooks, hung)) act(`지금 ${told(nos(hooks))}에 걸려 있어요`, () => send({ type: "hung", tool, hooks }));
      if (hung.length) act("지금은 걸려 있지 않아요", () => send({ type: "hung", tool, hooks: [] }));
      if (mine.length) act("자리 지우기", () => send({ type: "home", tool, hooks: [] }));
      act("다른 공구 보기", () => { tool = ""; hooks = []; draw(); });
      return;
    }
    if (hooks.length === 1) {
      const hook = byId(hooks[0]);
      $("chosen").textContent = `${hook.no}번 ${KIND[hook.kind]}`;
      $("about").textContent = `${hook.row}행 ${hook.cols.join("-")}열, ${hook.tools.map((t) => labels[t.tool]).join(", ") || hook.state}\n걸 공구를 아래에서 고르거나 번호를 바꾸세요.`;
      for (const other of now.hooks) if (other !== hook) act(`${other.no}번으로 바꾸기`, () => send({ type: "number", hook: hook.id, no: other.no }));
    } else {
      $("chosen").textContent = hooks.length ? `${told(nos(hooks))} 후크` : "후크와 공구 자리";
      $("about").textContent = hooks.length ? "여기에 걸 공구를 아래에서 고르세요." : "공구를 고르고 후크를 누르면 자리를 정할 수 있어요. 머리를 얹는 공구는 후크 두 개를 고르세요.";
    }
    if (!hooks.length) {                   // 누르면 같은 뜻의 말을 대신 써 준다
      act("지금 상태 저장해 놔", () => write("거치대 상태 저장해 놔"));
      act("정리해 줘", () => write("정리해 줘"));
    }
    for (const name of Object.keys(now.homes).sort((a, b) => nos(home(a))[0] - nos(home(b))[0])) {
      const row = document.createElement("li"), button = document.createElement("button"), side = document.createElement("span");
      button.textContent = labels[name];
      side.textContent = `${told(nos(home(name)))}${hanging(name).length ? ", 걸려 있음" : ""}`;
      button.append(side);
      button.onclick = () => pick(name);
      row.append(button);
      $("places").append(row);
    }
    const last = Math.max(0, ...now.hooks.map((h) => h.checked_at || 0));
    const unknown = now.hooks.filter((h) => h.state === "확인 못 함" && !h.tools.length).map((h) => h.no);
    $("checked").textContent = [last ? `마지막 확인 ${when(last)}` : "", unknown.length ? `${told(unknown)}은 지금 상태를 몰라요. 스캔하거나 직접 알려 주세요.` : "",
      now.saved ? `${when(now.saved.at)}에 저장한 상태${now.saved.changes.length ? "에서: " + now.saved.changes.join(" ") : "와 같음"}` : ""].filter(Boolean).join("\n");
  }

  function draw() {
    const key = JSON.stringify([now, tool, hooks, labels]);
    if (key === drawn) return;             // 0.4초마다 오므로 바뀐 때만 그린다. 누르던 버튼과 초점이 남는다
    drawn = key;
    const focus = document.activeElement?.dataset?.id;
    $("front").toggleAttribute("hidden", !now.ok);
    if (now.ok) front();
    panel();
    if (focus) $("front").querySelector(`[data-id="${focus}"]`)?.focus();
    if ($("view").classList.contains("racked")) for (const button of $("tools").children) button.classList.toggle("on", button.dataset.name === tool);
  }

  function pick(name) {
    if (tool !== name) { tool = name; if (now.ok && (home(name).length || !hooks.length)) hooks = [...home(name)]; } else { tool = ""; hooks = []; }
    draw();
  }

  function press(event) {
    const id = event.target.closest?.("[data-id]")?.dataset.id;
    if (!id || event.type === "keydown" && !["Enter", " "].includes(event.key)) return;
    event.preventDefault();
    hooks = hooks.includes(id) ? hooks.filter((h) => h !== id) : [...hooks, id].slice(-2);
    draw();
  }
  $("front").addEventListener("click", press);
  $("front").addEventListener("keydown", press);
  $("see-board").addEventListener("click", () => { drawn = ""; draw(); });
  return {
    pick,
    point(ids) { tool = ""; hooks = now.ok ? ids.filter(byId) : []; draw(); },      // 말로 물은 후크를 짚어 준다
    names(all) { labels = all; draw(); },
    show(shelf) {
      now = shelf;
      if (now.ok) hooks = hooks.filter(byId);
      draw();
    },
  };
}
