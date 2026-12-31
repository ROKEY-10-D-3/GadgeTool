import { $, camera, connect, ear_text, notice } from "./common.js";
import "./examples.js";
import { board } from "./board.js";
import { overlay } from "./seen.js";
import { three } from "./view.js";
import { drawing } from "./tools.js";

const MODES = { fake: "연습용이라 로봇은 움직이지 않아요", virtual: "가상 로봇", remote: "", real: "" };
const HOLES = 24;
const MARK = 14;                  // 이 구멍부터 말소리로 듣는다
const holes = Array.from({ length: HOLES }, (_, i) => {
  const hole = document.createElement("i");
  if (i === MARK) hole.className = "mark";
  return hole;
});
$("meter").append(...holes);

let voice = {};
let seen = 0;
let loaded = false;
let ready = false;                  // 아래의 공구 단추까지 만든 뒤
let taskKind = "";
const show = camera($("image"), $("empty"));
const mark = overlay($("image"));
three();
const send = connect("/ws/user", {
  state(now) {
    $("mode").textContent = MODES[now.mode];
    $("state").textContent = now.state_name;
    $("state").classList.toggle("bad", !now.connected || (now.state !== null && ![1, 2].includes(now.state)));
    taskKind = now.task_kind;
    $("task").dataset.kind = taskKind;
    if ($("task").textContent !== now.task) {
      $("task").textContent = now.task;
      $("task").scrollTop = 0;
    }
    show(now.camera);
    mark(now.seen, now.mode === "fake");
    if (ready) names(now.tools, now.able);
    rack.show(now.shelf, now.local, now.mode);
    if (!loaded && now.turns.length) $("turns").replaceChildren();
    for (const turn of now.turns) if (turn.id > seen) {
      seen = turn.id; add(turn);
      if (turn.action === "look" && loaded) { $("see-board").click(); rack.point(turn.hooks); }     // 새로 연 화면에서 옛 대화를 따라가지 않는다
    }
    loaded = true;
  },
  closed() {
    rack.closed();
    seen = 0; loaded = false;               // 서버를 다시 켜면 번호가 처음부터 시작한다
    const task = $("task");
    const locked = taskKind === "잠김";
    task.dataset.kind = locked ? "잠김" : "";
    if (!taskKind) { task.textContent = ""; return; }

    task.textContent = (locked ? "마지막 상태는 잠김이에요. " : "") + "공구 작업 상태를 받을 수 없어요";
  },
  voice(now) {
    voice = now;
    const [title, hint] = ear_text(now);
    if ($("title").textContent !== title) $("title").textContent = title;
    if ($("hint").textContent !== hint) $("hint").textContent = hint;
    const quiet = !now.mic || now.muted;
    $("ear").className = `ear ${quiet ? "quiet" : now.state}`;
    $("speak").disabled = quiet || now.state !== "waiting";
    $("mute").hidden = !now.mic;
    $("speak").hidden = !now.mic;
    $("mute").textContent = now.muted ? "마이크 켜기" : "마이크 끄기";
    const full = Math.min(HOLES, Math.round(now.level * MARK));
    holes.forEach((hole, i) => hole.classList.toggle("on", i < full));
  },
  done(data) {
    if (data.of === "stop") notice("멈춤을 보냈습니다.");
    else rack.result(data);
  },
  refused(data) { rack.result(data); },
});

function add(turn) {
  $("first")?.remove();
  const item = document.createElement("li");
  item.className = turn.kind;
  if (turn.heard) {
    const said = document.createElement("div");
    const words = document.createElement("q");
    const note = document.createElement("small");
    said.className = "said";
    words.textContent = turn.heard;
    note.textContent = `${turn.how === "말" ? "들은 말" : "쓴 글"}, ${turn.time}`;
    said.append(words, note);
    item.append(said);
  }
  const reply = document.createElement("div");
  reply.className = "reply";
  if (turn.tool) reply.innerHTML = drawing(turn.tool);
  const answer = document.createElement("span");
  answer.textContent = turn.heard || turn.kind === "miss" ? turn.answer : `${turn.how}: ${turn.answer}`;
  reply.append(answer);
  item.append(reply);
  $("turns").append(item);
  while ($("turns").children.length > 60) $("turns").firstChild.remove();
  $("turns").scrollTop = $("turns").scrollHeight;
  for (const button of $("tools").children) button.classList.toggle("on", button.dataset.name === turn.tool);
}

const rack = board(send, (text) => write(text));
const write = (text) => send({ type: "write", text });
$("write").onsubmit = (event) => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (text && write(text)) $("text").value = "";
  $("write").classList.remove("ready");
};
for (const button of document.querySelectorAll("[data-say]")) button.onclick = () => write(button.dataset.say);
for (const button of document.querySelectorAll("[data-fill]")) button.onclick = () => {      // 로봇이 움직이는 말은 보내기를 눌러야 나간다
  $("text").value = button.dataset.fill; $("write").classList.add("ready"); $("text").focus();
};
$("speak").onclick = () => send({ type: "talk" });
$("mute").onclick = () => send({ type: "mute", on: !voice.muted });
$("stop").onpointerdown = () => send({ type: "stop" });
$("stop").onclick = (event) => { if (event.detail === 0) send({ type: "stop" }); };      // 키보드로 누를 때

let tools = {}, able = [];
function names(all, can) {                       // 새로 등록하거나 지운 공구가 다시 열지 않아도 보이게 한다
  if (JSON.stringify([all, can]) === JSON.stringify([tools, able])) return;
  tools = all; able = can;
  rack.names(tools);
  // 로봇이 못 가져오는 공구는 걸이판의 목록에서만 보인다
  $("tools").replaceChildren(...Object.entries(tools).filter(([name]) => able.includes(name)).map(([name, label]) => {
    const button = document.createElement("button"), word = document.createElement("span");
    button.dataset.name = name;
    button.innerHTML = drawing(name);
    word.textContent = label;               // 등록하며 사람이 쓴 이름이다
    button.append(word);
    button.onclick = () => {
      if ($("view").classList.contains("racked")) return rack.pick(name);
      $("text").value = `${label} 가져다줘`; $("write").classList.add("ready");
    };
    return button;
  }));
}
const setup = await (await fetch("/setup")).json();
names(setup.tools, setup.able);
ready = true;
const [place, wanted] = location.hash.split("=");
const first = { "#board": "see-board", "#space": "see-space" }[place];      // 개발 화면에서 바로 열 때
if (first) $(first).click();
if (place === "#board" && Object.hasOwn(tools, wanted)) rack.pick(wanted);      // 공구 위치 화면에서 고칠 공구를 골라 왔을 때
