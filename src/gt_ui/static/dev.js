// 개발 화면. 무엇이 꺼져 있는지, 로봇이 무엇을 하는지, 걸이판 기록이 어떤지만 보여 준다.
import { $, camera, connect, ear_text, notice } from "./common.js";
import { PITCH, at, figure } from "./board.js";
import { force, microphone } from "./graph.js";
import { overlay } from "./seen.js";

const MODES = { fake: "연습용 · 로봇 연결 안 함", virtual: "가상 로봇", remote: "유선으로 로봇 PC를 보는 모드", real: "로봇 PC에서 실행" };
const show = camera($("image"), $("empty")), mark = overlay($("image"));
const { tools, code } = await (await fetch("/setup")).json();
$("code").textContent = code;
const hear = microphone($("mic"), $("mic-note")), push = force($("push"), $("push-now"), $("push-note"));
let mode = "";
let drawn = "", rows = "", mic = null, health = [];

const make = (tag, text = "", look = "") => Object.assign(document.createElement(tag), { textContent: text, className: look });
const when = (t) => new Date(t * 1000).toLocaleString("ko", { month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" });

function links() {
  const all = mic ? [...health, mic] : health, key = JSON.stringify(all);
  if (key === rows) return;                 // 바뀌지 않았으면 그대로 둬야 명령을 골라 복사할 수 있다
  rows = key;
  const off = all.filter((h) => !h.ok).length;
  $("count").textContent = off ? `${off}개 꺼짐` : "모두 켜짐";
  $("health").replaceChildren(...all.map((h) => {
    const row = make("li", "", h.ok ? "" : "off"), name = make("b", h.name);
    name.append(make("span", h.ok ? "켜짐" : "꺼짐"));
    row.append(name, make("p", h.ok ? h.why : h.note || h.why));
    if (!h.ok && h.fix) row.append(make("code", h.fix));
    return row;
  }));
}

function rack(now) {
  const key = JSON.stringify(now);
  if (key === drawn) return;
  drawn = key;
  $("rack").toggleAttribute("hidden", !now.ok);
  if (!now.ok) { $("rack-note").textContent = now.note; $("hung").textContent = ""; return; }
  const where = (name) => now.hooks.filter((h) => h.tools.some((t) => t.tool === name));
  const homes = (name) => now.hooks.filter((h) => (now.homes[name] || []).includes(h.id));
  const nos = (hooks) => hooks.map((h) => h.no).sort((a, b) => a - b).join(", ") + "번";
  let out = '<rect class="sheet" x="-18" y="-18" width="514" height="514" rx="4"/>';
  for (let i = 0; i < 400; i++) out += `<circle class="pin" cx="${(i % 20) * PITCH}" cy="${Math.floor(i / 20) * PITCH}" r="3"/>`;
  for (const name of Object.keys(now.homes)) if (nos(homes(name)) !== nos(where(name))) out += figure(name, homes(name).map(at), "home");
  const names = [...new Set(now.hooks.flatMap((h) => h.tools.map((t) => t.tool)))];
  for (const name of names) out += figure(name, where(name).map(at), "hung");
  for (const h of now.hooks) {
    const [x, y] = at(h);
    out += `<circle class="rod" cx="${x}" cy="${y}" r="5"/><circle class="badge ${h.state === "확인 못 함" ? "unknown" : ""}" cx="${x}" cy="${y - 24}" r="13"/><text x="${x}" y="${y - 18.5}">${h.no}</text>`;
  }
  $("rack").innerHTML = out;                // 서버가 만든 번호와 정해진 이름만 들어간다
  const last = Math.max(0, ...now.hooks.map((h) => h.checked_at || 0));
  $("rack-note").textContent = (last ? `DB 기록이며 ${when(last)}에 마지막으로 확인했어요.` : "아직 확인한 기록이 없어요.") + " 옅은 그림은 정한 자리예요.";
  $("hung").textContent = [...names.map((n) => `${tools[n] || n}: ${nos(where(n))}`), ...now.lying.map((t) => `${tools[t.tool] || t.tool}: ${t.place}`)].join("\n");
}

function add(item) {
  const row = make("li", "", item.kind || item.level), body = make("div");
  if (item.heard) body.append(make("q", item.heard));
  body.append(item.answer || item.text);
  row.append(make("time", item.time), body);
  $("log").append(row);
  while ($("log").children.length > 200) $("log").firstChild.remove();
}

const send = connect("/ws/user", {
  state(now) {
    mode = now.mode;
    $("mode").textContent = MODES[mode];
    $("admin").hidden = now.mode === "remote" || !now.local;
    health = now.health; links();
    $("now").dataset.kind = now.task_kind;
    const blind = now.health.some((h) => h.name === "공구 작업" && !h.ok);       // 못 받는 것과 쉬는 것은 다르다
    const task = now.task || (blind ? "공구 작업 상태를 받지 못해 알 수 없어요" : "하는 일이 없어요");
    if ($("task").textContent !== task) $("task").textContent = task;
    show(now.camera); mark(now.seen, now.mode === "fake");
    rack(now.shelf);
    const log = $("log"), low = log.scrollHeight - log.scrollTop - log.clientHeight < 40;       // 위를 읽는 중이면 그대로 둔다
    const fresh = [...now.turns, ...now.events].sort((a, b) => a.id - b.id);
    for (const item of fresh) add(item);
    if (fresh.length && low) log.scrollTop = log.scrollHeight;
  },
  voice(now) {
    hear(now); push(now, mode);
    const [title, hint] = ear_text(now), ok = now.mic && !now.muted;
    mic = { name: "마이크", ok, why: title, note: hint || title };
    links();
  },
  closed() {
    $("now").dataset.kind = ""; $("task").textContent = "서버와 끊겨 알 수 없어요";
    $("log").replaceChildren();             // 다시 이으면 서버가 처음부터 보낸다
  },
  done(data) { if (data.of === "stop") notice("멈춤을 보냈습니다."); },
});

const write = (text) => send({ type: "write", text });
$("write").onsubmit = (event) => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (text && write(text)) $("text").value = "";
};
for (const button of document.querySelectorAll("[data-say]")) button.onclick = () => write(button.dataset.say);
$("stop").onpointerdown = () => send({ type: "stop" });
$("stop").onclick = (event) => { if (event.detail === 0) send({ type: "stop" }); };      // 키보드로 누를 때
