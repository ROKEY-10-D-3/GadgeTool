import { $, camera, connect, ear_text, notice } from "./common.js";
import { overlay } from "./seen.js";
import { three } from "./view.js";

const MODES = { fake: "연습용", virtual: "가상 로봇", real: "실제 로봇" };
const ROBOT_MODES = { 0: "수동", 1: "자동", 2: "측정" };
const LINE = ["X", "Y", "Z", "X축 회전", "Y축 회전", "Z축 회전"];
let setup;
let now = {};
let kind = localStorage.getItem("kind") || "joint";
let step = null;
let held = null;                 // 누르고 있는 버튼
let beating;
let drawn = "";

const show = camera($("image"), $("empty"));
const mark = overlay($("image"));
three();
const send = connect("/ws/admin", {
  state(data) { now = data; draw(); mark(now.seen, now.mode === "fake"); },
  voice(data) {
    $("ear").textContent = ear_text(data).join(" ");
    $("level").style.width = `${Math.min(100, data.level * 60)}%`;
    $("score").textContent = data.score === null ? "" : `시동어 점수: 최근 3초 최고 ${data.score.toFixed(2)}, 기준 ${data.need.toFixed(2)}`;
  },
  done(data) { if (data.of === "save") $("name").value = ""; if (data.of === "stop") notice("로봇에 정지를 보냈습니다."); },
  refused(data) { if (data.of === "move") let_go(false); },
  closed() { let_go(false); },
});

// 누르는 동안 움직이기. 손을 떼거나 창이 가려지면 멈춘다.
function press(button, order) {
  if (held) return;
  held = button;
  button.classList.add("held");
  if (!send({ type: "move", speed: Number($("speed").value), ...order })) return let_go(false);
  beating = setInterval(() => send({ type: "beat" }), 100);
}
function let_go(tell = true) {
  if (!held) return;
  held.classList.remove("held");
  held = null;
  clearInterval(beating);
  if (tell) send({ type: "release" });
}
function holdable(button, order) {
  button.onpointerdown = (event) => {
    if (event.button !== 0) return;
    button.setPointerCapture(event.pointerId);
    press(button, order());
  };
  button.onpointerup = button.onpointercancel = button.onlostpointercapture = () => { if (held === button) let_go(); };
  button.onkeydown = (event) => { if ([" ", "Enter"].includes(event.key)) { event.preventDefault(); if (!event.repeat) press(button, order()); } };
  button.onkeyup = button.onblur = () => { if (held === button) let_go(); };
  button.oncontextmenu = (event) => event.preventDefault();       // 길게 누르면 뜨는 메뉴 막기
}
window.addEventListener("blur", () => let_go());
document.addEventListener("visibilitychange", () => { if (document.hidden) let_go(); });

function choose(box, test) { for (const b of box.children) b.setAttribute("aria-pressed", test(b)); }

function pick_kind(value) {
  let_go();
  kind = value;
  localStorage.setItem("kind", kind);
  choose($("frames"), (b) => b.dataset.kind === kind);
  $("axes").replaceChildren(...LINE.map((name, axis) => {
    const row = document.createElement("div");
    const label = kind === "joint" ? `J${axis + 1}` : name;
    row.className = "axis";
    row.innerHTML = `<button aria-label="${label} 줄이기">−</button><p><b>${label}</b><span></span></p><button aria-label="${label} 늘리기">+</button>`;
    const [minus, plus] = row.querySelectorAll("button");
    holdable(minus, () => ({ kind, axis, way: -1, step }));
    holdable(plus, () => ({ kind, axis, way: 1, step }));
    return row;
  }));
  draw();
}

function pick_step(value) {
  step = value;
  choose($("steps"), (b) => b.dataset.step === String(value));
  $("limit").textContent = value === null
    ? `누르는 동안 움직이고 떼면 멈춥니다. 한 번에 최대 ${setup.far}mm, ${setup.turn}도까지 갑니다.`
    : `누를 때마다 ${value}mm 또는 ${value}도씩 움직입니다.`;
}

function draw() {
  if (!now.mode) return;
  $("mode").textContent = MODES[now.mode];
  $("mode").classList.toggle("real", now.mode === "real");
  $("state").textContent = now.state_name;
  $("state").classList.toggle("bad", !now.connected || ![1, 2].includes(now.state));
  $("recover").hidden = !now.recover;
  $("recover").textContent = now.recover;
  $("moving").textContent = now.moving;
  const values = kind === "joint" ? now.posj : now.posx;
  [...$("axes").querySelectorAll("span")].forEach((cell, i) => {
    if (kind === "joint") cell.textContent = values ? `${values[i].toFixed(1)}°` : "-";
    else cell.textContent = i > 2 ? "" : values ? values[i].toFixed(1) : "-";      // 두산의 A, B, C는 X, Y, Z축 회전량이 아니라서 따로 보여 준다
  });
  $("turns").textContent = now.posx ? now.posx.slice(3).map((v) => `${v.toFixed(1)}°`).join(", ") : "-";
  $("tcp").textContent = now.connected ? now.tcp || "설정 안 됨" : "-";
  $("robot-mode").textContent = now.connected ? ROBOT_MODES[now.mode_code] ?? "-" : "-";
  $("force").textContent = now.connected && now.force != null ? `${now.force.toFixed(1)} N` : "-";
  $("width").textContent = now.width == null ? "-" : `${now.width.toFixed(1)} mm`;
  for (const id of ["open", "close", "set"]) $(id).disabled = now.gripping;
  show(now.camera);
  $("nodes").replaceChildren(...now.nodes.map((node) => {
    const item = document.createElement("li");
    item.textContent = node.ok ? node.name : `${node.name} 꺼짐`;
    item.classList.toggle("off", !node.ok);
    return item;
  }));
  if (!now.nodes.length) $("nodes").textContent = "연습용이라 연결할 노드가 없습니다.";
  for (const event of now.events) {
    const item = document.createElement("li");
    const time = document.createElement("time");
    item.className = event.level;
    time.textContent = event.time;
    item.append(time, event.text);
    $("events").prepend(item);
    while ($("events").children.length > 200) $("events").lastChild.remove();
  }
  now.events = [];
  const list = JSON.stringify(now.points);
  if (list !== drawn && !held) { drawn = list; draw_points(); }       // 누르는 중에 버튼을 새로 만들면 손을 뗀 것을 놓친다
}

function draw_points() {
  $("points").replaceChildren(...now.points.map((point) => {
    const item = document.createElement("li");
    const text = document.createElement("div");
    const name = document.createElement("b");
    const note = document.createElement("small");
    const go = document.createElement("button");
    name.textContent = point.name;
    note.textContent = point.saved ? `${point.saved} 저장` : "관절 0, 0, 90, 0, 90, 0";
    text.append(name, note);
    go.className = "plain";
    go.textContent = "누르면 이동";
    holdable(go, () => ({ kind: "point", name: point.name, step: null }));
    item.append(text, go);
    if (!point.fixed) {
      const remove = document.createElement("button");
      remove.className = "plain del";
      remove.textContent = "지우기";
      remove.onclick = async () => { if (await ask(`'${point.name}' 위치를 지울까요?`, "지우기")) send({ type: "delete", name: point.name }); };
      item.append(remove);
    }
    return item;
  }));
}

function ask(question, yes) {
  $("question").textContent = question;
  $("yes").textContent = yes;
  $("ask").showModal();
  return new Promise((resolve) => {
    $("yes").onclick = () => { $("ask").close("yes"); };
    $("no").onclick = () => { $("ask").close("no"); };
    $("ask").onclose = () => { resolve($("ask").returnValue === "yes"); $("ask").returnValue = ""; };
  });
}

const grip = (width) => send({ type: "grip", width, force: Number($("newton").value) });
$("open").onclick = () => grip(setup.width);
$("close").onclick = () => grip(0);
$("set").onclick = () => grip(Number($("to").value));
$("speed").oninput = () => { $("percent").textContent = `${$("speed").value}%`; };
$("stop").onpointerdown = () => { let_go(false); send({ type: "stop" }); };
$("stop").onclick = (event) => { if (event.detail === 0) send({ type: "stop" }); };      // 키보드로 누를 때
$("recover").onclick = async () => {
  if (await ask("로봇이 멈춘 원인을 치웠나요? 풀면 다시 움직일 수 있습니다.", now.recover)) send({ type: "recover" });
};
$("save").onsubmit = async (event) => {
  event.preventDefault();
  const name = $("name").value.trim();
  if (!name) return notice("위치 이름을 쓰세요.", true);
  const replace = now.points.some((point) => point.name === name && !point.fixed);
  if (!replace || await ask(`'${name}' 위치가 이미 있습니다. 지금 위치로 바꿀까요?`, "바꾸기")) send({ type: "save", name, replace });
};
$("test").onsubmit = (event) => {
  event.preventDefault();
  const [action, tool = ""] = $("tool").value.split(":");
  send({ type: "command", action, tool });
};

setup = await (await fetch("/setup")).json();
$("steps").replaceChildren(...[null, ...setup.steps].map((value) => {
  const button = document.createElement("button");
  button.dataset.step = String(value);
  button.textContent = value === null ? "누르는 동안" : String(value);
  button.onclick = () => pick_step(value);
  return button;
}));
for (const button of $("frames").children) button.onclick = () => pick_kind(button.dataset.kind);
$("newton").value = setup.force[2];
$("tool").replaceChildren(
  ...Object.entries(setup.tools).map(([name, label]) => new Option(`${label} 가져다줘`, `deliver:${name}`)),
  new Option("자 잡아줘", "hold"), new Option("놓아줘", "release"), new Option("취소", "cancel"));
pick_step(null);
pick_kind(["joint", "base", "tool"].includes(kind) ? kind : "joint");
