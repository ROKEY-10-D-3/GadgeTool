// 개발 화면. 로봇이 무엇을 하는지, 카메라와 3D에 무엇이 보이는지, 공구 기록이 바뀌었는지, 무엇이 꺼져 있는지 보여 준다.
import "./examples.js";
import { $, camera, connect, ear_text, notice } from "./common.js";
import { force, microphone } from "./graph.js";
import { records } from "./records.js";
import { overlay } from "./seen.js";
import { three } from "./view.js";

const MODES = { fake: "연습용 · 로봇 연결 안 함", virtual: "가상 로봇", remote: "유선으로 로봇 PC를 보는 모드", real: "로봇 PC에서 실행" };
const show = camera($("image"), $("empty")), mark = overlay($("image"));
three(true);
let webcam = { ok: false, note: "" };
const solid = () => $("view").classList.contains("solid");      // 큰 칸에 3D를 보는 중. 이때 웹캠은 열지 않는다
const watch = camera($("webcam"), $("webcam-empty"), "/webcam", () => !solid());
const write_records = records($("records"), $("read-at"));
const { code } = await (await fetch("/setup")).json();
$("code").textContent = code;
const hear = microphone($("mic"), $("mic-note")), push = force($("push"), $("push-now"), $("push-note"));
let mode = "";
let rows = "", mic = null, health = [], heard = {}, kind = "";
const said = new Set();                      // 대화로 이미 보인 말

const make = (tag, text = "", look = "") => Object.assign(document.createElement(tag), { textContent: text, className: look });
const ago = (s) => s < 60 ? `${Math.floor(s)}초` : s < 3600 ? `${Math.floor(s / 60)}분` : s < 86400 ? `${Math.floor(s / 3600)}시간` : `${Math.floor(s / 86400)}일`;

function film() {
  $("big-name").textContent = solid() ? "작업장 3D" : "웹캠";
  watch(webcam.ok && !solid());
  const text = webcam.note || "웹캠 화면을 기다리고 있어요";
  if ($("webcam-empty").textContent !== text) $("webcam-empty").textContent = text;
}

function links() {
  const all = mic ? [...health, mic] : health, key = JSON.stringify(all);
  if (key === rows) return;                 // 바뀌지 않았으면 그대로 둬야 명령을 골라 복사할 수 있다
  rows = key;
  const off = all.filter((h) => !h.ok).map((h) => h.name);
  $("count").textContent = off.length ? `꺼짐: ${off.join(", ")}` : "연결 모두 켜짐";
  $("count").className = off.length ? "off" : "";
  $("health").replaceChildren(...all.map((h) => {
    const row = make("li", "", h.ok ? "" : "off"), name = make("b", h.name);
    name.append(make("span", h.ok ? "켜짐" : "꺼짐"));
    row.append(name, make("p", h.ok ? h.why : h.note || h.why));
    if (!h.ok && h.fix) row.append(make("code", h.fix));
    return row;
  }));
}

// 맨 아랫줄. 그래프를 접어 둬도 외력과 마이크가 살아 있는지 보인다
function short(now) {
  $("push-short").textContent = now.push ? `외력 ${Math.hypot(...now.push).toFixed(1)}N` : "외력 안 옴";
  const on = now.mic && !now.muted && now.loud != null;
  $("loud").firstElementChild.style.width = on ? `${Math.min(100, now.loud / now.threshold * 100)}%` : 0;
  $("mic-short").lastElementChild.textContent = !now.mic || now.muted ? "꺼짐" : on && now.loud > now.threshold ? "말소리" : now.state === "listening" ? "듣는 중" : "";
}

function add(item) {
  if (item.heard) said.add(item.heard);
  const sent = item.level === "info" && /^[^:]+: (.*) -> [a-z_]+( [a-z_]+)?$/.exec(item.text);
  if (sent && said.has(sent[1])) return;     // 바로 위 대화에 있는 말을 명령 이름으로 되풀이한 줄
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
    document.body.classList.remove("cut");
    $("now").dataset.kind = kind = now.task_kind;
    $("step").textContent = now.task && now.task_for != null && kind !== "대기" ? `이 단계 ${ago(now.task_for)}째` : "";
    const fail = now.failed && kind !== "잠김" ? `마지막 실패 ${now.failed.time} · ${now.failed.kind}: ${now.failed.text}` : "";
    $("failed").hidden = !fail;
    if ($("failed").textContent !== fail) $("failed").textContent = fail;
    const blind = now.health.some((h) => h.name === "공구 작업" && !h.ok);       // 못 받는 것과 쉬는 것은 다르다
    const task = now.task || (blind ? "공구 작업 상태를 받지 못해 알 수 없어요" : "하는 일이 없어요");
    if ($("task").textContent !== task) $("task").textContent = task;
    show(now.camera); mark(now.seen, now.mode === "fake");
    webcam = now.webcam; film();
    write_records(now.shelf, now.shelf_for, now.tools, now.able);
    const log = $("log"), low = log.scrollHeight - log.scrollTop - log.clientHeight < 40;       // 위를 읽는 중이면 그대로 둔다
    const fresh = [...now.turns, ...now.events].sort((a, b) => a.id - b.id);
    for (const item of fresh) add(item);
    if (fresh.length && low) log.scrollTop = log.scrollHeight;
  },
  voice(now) {
    heard = now;
    hear(now); push(now, mode); short(now);
    const quiet = !now.mic || now.state === "loading";
    $("speak").disabled = quiet || now.muted || now.state !== "waiting";
    $("wake").disabled = quiet || now.muted || !now.phrase && now.wake; $("mute").disabled = quiet;
    $("wake").textContent = now.wake ? "시동어 끄기" : "시동어 켜기";
    $("mute").textContent = now.muted ? "마이크 켜기" : "마이크 끄기";
    const [title, hint] = ear_text(now), ok = now.mic && !now.muted;
    mic = { name: "마이크", ok, why: title, note: hint || title };
    links();
  },
  closed() {
    document.body.classList.add("cut");
    const locked = kind === "잠김";         // 끊겼다고 풀린 것은 아니다
    $("now").dataset.kind = locked ? kind : ""; $("step").textContent = "";
    $("task").textContent = (locked ? "마지막 상태는 잠김이에요. " : "") + "서버와 끊겨 알 수 없어요";
    $("count").textContent = "서버와 끊김"; $("count").className = "off"; rows = ""; said.clear();
    hear({ cut: true }); push({ push: null }, "cut"); short({});
    for (const id of ["speak", "wake", "mute"]) $(id).disabled = true;
    $("log").replaceChildren();             // 다시 이으면 서버가 처음부터 보낸다
  },
  done(data) { if (data.of === "stop") notice("멈춤을 보냈습니다."); },
});

const write = (text) => send({ type: "write", text });
$("write").onsubmit = (event) => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (text && write(text)) $("text").value = "";
  $("write").classList.remove("ready");
};
for (const button of document.querySelectorAll("[data-say]")) button.onclick = () => write(button.dataset.say);
$("more").onclick = () => {
  const open = $("details").hidden;
  $("details").hidden = !open;
  $("more").setAttribute("aria-expanded", open);
  $("more-word").textContent = open ? "접기" : "자세히 보기";
};
$("speak").onclick = () => send({ type: "talk" });
$("wake").onclick = () => send({ type: "wake", on: !heard.wake });
$("mute").onclick = () => send({ type: "mute", on: !heard.muted });
$("stop").onpointerdown = () => send({ type: "stop" });
$("stop").onclick = (event) => { if (event.detail === 0) send({ type: "stop" }); };      // 키보드로 누를 때
