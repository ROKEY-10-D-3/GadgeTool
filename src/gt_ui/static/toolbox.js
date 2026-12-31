// 공구 값을 보고, 등록하고, 고친다. 검사는 서버가 하고, 여기서는 묻고 보여 주기만 한다.
import { drawing } from "./tools.js";

const $ = (id) => document.getElementById(id);
const PAINT = { red: "#d0342c", orange: "#ef7d1a", yellow: "#f2c230", green: "#2f9e50", blue: "#2467c9", purple: "#7a4cc2", black: "#222", silver: "#b9c0c4" };
const DONE = { undo: "되돌렸어요.", verify: "실기로 확인했다고 적었어요.", remove: "지웠어요." };
const ITEM = { length_mm: "전체 길이 (mm)", weight_g: "무게 (g)" };
let all, picked = "", busy = false;

// 사람이 쓴 이름이 섞이므로 글자는 늘 글자로만 넣는다
function make(tag, props = {}, ...inside) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node[key] = value;
    else if (key === "color") { if (PAINT[value]) node.style.setProperty("--dot", PAINT[value]); }
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...inside.filter((one) => one != null && one !== false));
  return node;
}

async function ask(path, body) {
  const reply = await fetch("/tools/" + path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(typeof data.detail === "string" ? data.detail : "값을 확인해 주세요.");
  return data;
}

let hiding;
function tell(text, bad = false) {
  $("notice").textContent = text; $("notice").classList.toggle("bad", bad); $("notice").hidden = false;
  clearTimeout(hiding); hiding = setTimeout(() => { $("notice").hidden = true; }, bad ? 9000 : 4000);
}

// 두 번 눌러도 한 번만 한다
async function once(work) {
  if (busy) return;
  busy = true;
  try { await work(); } catch (why) { tell(why.message, true); } finally { busy = false; }
}

function sure(title, inside, yes, danger = false) {
  return new Promise((done) => {
    const box = $("sure");
    box.onclose = () => done(box.returnValue === "yes");
    box.returnValue = "";
    box.replaceChildren(make("h2", {}, title), ...inside, make("div", { class: "row" },
      make("button", { class: danger ? "danger" : "main", onclick: () => box.close("yes") }, yes),
      make("button", { onclick: () => box.close("") , autofocus: true }, "그만두기")));
    box.showModal();
  });
}

// 적던 것이 있으면 버려도 되는지 묻는다
const leave = async () => !$("card").querySelector(".changed") || sure("적던 것을 버릴까요?", [make("p", {}, "아직 저장하지 않았어요.")], "버리기", true);

// 목록 ------------------------------------------------------------------
async function load() {
  all = await ask("list");
  $("where").textContent = all.live ? `모두가 함께 쓰는 DB · ${all.address}` : "DB에 닿지 않아 마지막으로 읽은 값이에요. 지금은 고칠 수 없어요.";
  $("where").classList.toggle("bad", !all.live);
  $("add").disabled = !all.local || !all.live;
  $("add").title = all.local ? "" : "서버를 켠 노트북에서만 돼요";
  draw();
}

function draw() {
  const want = $("find").value.replace(/\s/g, "");
  $("list").replaceChildren(...all.tools.filter((t) => (t.ko + t.id).replace(/\s/g, "").includes(want)).map((t) => {
    const shape = make("span");
    shape.innerHTML = drawing(t.id).includes("path") ? drawing(t.id) : drawing(t.kind);         // 새 공구는 분류의 그림을 쓴다
    return make("li", {}, make("button", { "aria-current": String(t.id === picked), class: t.removed ? "gone" : null, color: t.color, onclick: () => once(async () => { if (await leave()) await open(t.id); }) },
      shape, make("span", {}, t.ko, make("small", {}, t.removed ? "지운 공구" : all.stores[t.store] || "")), t.note ? make("span", { class: "mark" }, t.note) : null));
  }));
}

// 입력 칸 ----------------------------------------------------------------
function field(name, title, value, options, lent) {
  const input = options ? make("select", { name }, ...Object.entries(options).map(([key, text]) => make("option", { value: key }, text)))
    : make("input", { name, ...(typeof value === "number" || value === null ? { type: "number", step: "any", inputmode: "decimal" } : { autocomplete: "off" }) });
  input.value = value ?? "";
  input.dataset.was = input.value;
  const label = make("label", {}, make("span", {}, title, lent ? make("small", { class: "lent" }, ` · ${lent}에서 빌린 값`) : null), input);
  input.addEventListener("input", () => label.classList.toggle("changed", input.value !== input.dataset.was));
  return label;
}

function colors(now, change) {
  const box = make("div", { class: "colors", role: "group", "aria-label": "색" });
  const show = (color) => box.replaceChildren(...[["", "없음"], ...Object.entries(all.colors)].map(([key, text]) =>
    make("button", { type: "button", "aria-pressed": String(key === color), color: key, title: key && !all.seen.includes(key) ? "말로만 구별해요. 카메라는 못 가려요" : null,
      onclick: () => { show(key); change(key); } }, key ? make("i") : null, text + (key && !all.seen.includes(key) ? " (말로만)" : ""))));
  show(now);
  return box;
}

const read = (input) => input.type === "number" ? (input.value === "" ? null : Number(input.value)) : input.value.trim();
const words = (text) => text.split(",").map((w) => w.trim()).filter(Boolean);

// 고른 공구 ----------------------------------------------------------------
async function open(id) {
  const got = await ask("one/" + encodeURIComponent(id)), { doc } = got;
  picked = id; draw();
  const can = all.local && all.live;
  const undo = got.last && can ? make("button", { onclick: () => once(() => act(id, "undo", "되돌릴까요?", `${new Date(got.last.at * 1000).toLocaleString("ko-KR")}의 '${got.last.action}'을 되돌려요.`, "되돌리기")) }, "마지막 변경 되돌리기") : null;
  if (doc.removed) return $("card").replaceChildren(make("h2", {}, id, make("small", {}, "지운 공구")), make("p", { class: "hint" }, "되돌리면 값과 정한 자리가 돌아와요."), make("div", { class: "row" }, undo));
  let color = doc.look?.color || "";
  const lent = (key) => { const from = doc.borrowed?.[key]; return from && (all.tools.find((t) => t.id === from)?.ko || from); };
  const size = (key, group) => Object.entries(group).filter(([k, v]) => typeof v === "number").map(([k, v]) => field(`${key}.${k}`, `${all.words[k] || k} (${k})`, v, null, key === "hang" && lent(k)));
  const form = make("form", { onsubmit: (event) => { event.preventDefault(); once(() => save(id, doc, form, got.aliases, color)); } },
    make("h3", {}, "기본"),
    make("div", { class: "fields" }, field("ko", "한국어 이름", doc.ko), field("aliases", "부르는 말 (쉼표로 나눔)", got.aliases.join(", ")),
      field("store", "정리 방식", doc.store, all.stores), doc.store === "hook" ? field("give", "걸었을 때 후크에 걸리는 쪽", doc.give || "head", all.gives) : null,
      ...Object.entries(ITEM).map(([key, title]) => field(key, title, doc[key] ?? null))),
    make("h3", {}, "알아보는 색"), colors(color, (to) => { color = to; }),
    doc.store === "hook" ? make("h3", {}, "걸기 치수 ", make("small", {}, doc.hang ? `mm · ${all.ways[doc.hang.way]}` : "아직 안 쟀어요. 재려면 거는 방식과 치수를 넣으세요")) : null,
    doc.store === "hook" ? sizes(doc, size) : null,
    doc.hang_small ? make("h3", {}, "작은 것 걸기 치수 ", make("small", {}, "mm")) : null,
    doc.hang_small ? make("div", { class: "fields" }, ...size("hang_small", doc.hang_small)) : null,
    can ? make("div", { class: "row" }, make("button", { class: "main" }, "바꾼 것 저장"), undo,
      doc.verified === false ? make("button", { type: "button", onclick: () => once(() => act(id, "verify", "실기로 확인했나요?", "실제 로봇으로 걸고 건네 본 공구에만 적어요. docs/field_test.md에도 결과를 남겨 주세요.", "확인했어요")) }, "실기 확인함") : null,
      make("button", { type: "button", class: "danger push", onclick: () => once(() => act(id, "remove", `${doc.ko}, 지울까요?`, "걸이판에 걸려 있으면 사람이 먼저 빼 주세요. 지운 뒤에도 되돌릴 수 있어요.", "지우기", true)) }, "지우기")) : null);
  if (!can) for (const one of form.querySelectorAll("input, select, button")) one.disabled = true;       // 다른 노트북이나 DB가 끊겼을 때는 보기만
  const hooks = got.hooks && make("p", { class: got.hooks.length ? "box" : "box warn" }, got.hooks.length ? `걸 수 있는 후크: ${got.hooks.map((h) => h.nos.join("+") + "번").join(", ")}` : "걸 수 있는 후크가 없어요. 치수를 확인하세요.");
  $("card").replaceChildren(make("h2", {}, doc.ko, make("small", {}, `${id} · ${all.kinds[doc.kind] || doc.kind}`)), hooks || "", got.robot ? make("p", { class: "box warn" }, got.robot) : "", form);
  $("card").scrollTop = 0;
}

function sizes(doc, size) {
  if (doc.hang) return make("div", { class: "fields" }, ...size("hang", doc.hang));
  const box = make("div", { class: "fields" });
  const show = (way) => box.replaceChildren(way0(way, show), ...(all.need[way] || []).map((k) => field(`hang.${k}`, `${all.words[k] || k} (${k})`, null)));
  show("");
  return box;
}

function way0(way, show) {
  const label = field("hang.way", "거는 방식", way, { "": "고르세요", ...all.ways });
  label.querySelector("select").dataset.was = "";
  label.querySelector("select").onchange = (event) => show(event.target.value);
  return label;
}

async function save(id, doc, form, aliases, color) {
  const changes = {}, rows = [];
  let names = null;
  for (const input of form.querySelectorAll("input, select")) {
    if (input.value === input.dataset.was) continue;
    const title = input.closest("label").querySelector("span").firstChild.textContent;
    if (input.name === "aliases") names = words(input.value); else changes[input.name] = read(input);
    rows.push(make("dt", {}, title), make("dd", {}, `${input.dataset.was || "없음"} → ${input.value || "없음"}`));
  }
  if (color !== (doc.look?.color || "")) {
    changes.look = color ? { color } : {};
    rows.push(make("dt", {}, "알아보는 색"), make("dd", {}, `${all.colors[doc.look?.color] || "없음"} → ${all.colors[color] || "없음"}`));
  }
  if (!rows.length) return tell("바꾼 값이 없어요.");
  if (!await sure("이렇게 바꿀까요?", [make("dl", {}, ...rows), make("p", { class: "hint" }, "모두가 함께 쓰는 값이라 다른 노트북에서도 바뀌어요.")], "저장")) return;
  done(await ask(`one/${encodeURIComponent(id)}/edit`, { changes, aliases: names }), "저장했어요.");
  await load(); await open(id);
}

async function act(id, what, title, text, yes, danger) {
  if (!await sure(title, [make("p", {}, text)], yes, danger)) return;
  done(await ask(`one/${encodeURIComponent(id)}/${what}`, {}), DONE[what]);
  await load();
  if (all.tools.some((t) => t.id === id)) await open(id);
  else { picked = ""; draw(); $("card").replaceChildren(make("p", { class: "hint" }, "왼쪽에서 공구를 고르세요.")); }
}

const done = ({ notes }, text) => notes.length ? tell(notes.join(" "), true) : tell(text);

// 등록 -------------------------------------------------------------------
async function register() {
  picked = ""; draw();
  let got = {}, color = "", way = "hole";
  const base = make("div", { class: "fields" }), hang = make("div", { class: "fields" }), more = make("div");
  const value = (name) => form.querySelector(`[name="${name}"]`);
  const drawHang = () => {
    const hook = value("store").value === "hook";
    more.hidden = !hook;
    if (!hook) return hang.replaceChildren();
    const old = Object.fromEntries([...hang.querySelectorAll("input")].map((i) => [i.name, read(i)]));
    const pick = field("hang.way", "거는 방식", way, all.ways);
    pick.querySelector("select").onchange = (event) => { way = event.target.value; drawHang(); };
    hang.replaceChildren(pick, ...all.need[way].map((k) => field(`hang.${k}`, `${all.words[k] || k} (mm)`, old[`hang.${k}`] ?? got[`hang.${k}`] ?? null)),
      field("give", "걸었을 때 후크에 걸리는 쪽", "head", all.gives));
  };
  const records = { "": all.records.length ? "기록 없이 직접 넣기" : "잰 기록이 없어요", ...Object.fromEntries(all.records.map((r) => [r.id, `${r.time.slice(5, 16)} ${r.tool} ${r.weight_g ?? "?"}g`])) };
  const record = field("record", "tool_grab으로 잰 기록", "", records);
  record.querySelector("select").onchange = (event) => once(async () => {
    got = event.target.value ? await ask("record/" + encodeURIComponent(event.target.value)) : {};
    if (got["hang.way"]) way = got["hang.way"];
    hang.replaceChildren(); drawHang();
    value("weight_g").value = got.weight_g ?? "";
  });
  const form = make("form", { onsubmit: (event) => { event.preventDefault(); once(send); } }, make("h3", {}, "잰 기록"), make("div", { class: "fields" }, record),
    make("h3", {}, "기본"), base, make("h3", {}, "알아보는 색 ", make("small", {}, "같은 종류가 이미 있으면 꼭 고르세요. 카메라는 색으로만 둘을 가려요")), colors("", (to) => { color = to; }),
    make("h3", {}, "걸기 치수"), hang, more, make("div", { class: "row" }, make("button", { class: "main" }, "다음: 확인하기")));
  const kind = field("kind", "종류", "", { "": "고르세요", ...all.kinds });
  kind.querySelector("select").onchange = (event) => once(async () => { if (event.target.value) value("id").value = (await ask("free/" + encodeURIComponent(event.target.value))).id; });
  const how = field("store", "정리 방식", "hook", all.stores);
  how.querySelector("select").onchange = drawHang;
  base.append(kind, field("ko", "한국어 이름 (예: 빨간 몽키)", ""), field("id", "영어 이름 (소문자와 _)", ""), how, field("aliases", "따로 부르는 말 (쉼표로 나눔)", ""),
    ...Object.entries(ITEM).map(([key, title]) => field(key, title, null)));
  $("card").replaceChildren(make("h2", {}, "새 공구 등록"), form);
  drawHang();

  async function send() {
    const { "hang.way": _, ...rest } = got;
    const item = Object.fromEntries(Object.entries(rest).filter(([key]) => !key.startsWith("hang.")));
    for (const key of Object.keys(ITEM)) { const v = read(value(key)); if (v == null) delete item[key]; else item[key] = v; }
    const size = { way };
    for (const input of hang.querySelectorAll("input")) if (read(input) != null) size[input.name.slice(5)] = read(input);
    const hook = value("store").value === "hook";
    const body = { id: value("id").value.trim(), kind: value("kind").value, ko: value("ko").value.trim(), store: value("store").value, hang: hook ? size : {}, item,
      aliases: words(value("aliases").value), look: color ? { color } : {}, give: hook ? value("give").value : "" };
    const seen = await ask("preview", body), rows = [];
    for (const [key, v] of Object.entries(seen.doc.hang || {})) if (key !== "way") rows.push(make("dt", {}, all.words[key] || key, seen.doc.borrowed[key] ? make("small", { class: "lent" }, ` · ${seen.doc.borrowed[key]}에서 빌린 값`) : null), make("dd", {}, String(v)));
    const ok = await sure(`${seen.doc.ko} (${seen.doc.id}), 등록할까요?`, [make("p", {}, `부르는 말: ${seen.aliases.join(", ")}`), rows.length ? make("dl", {}, ...rows) : null,
      seen.warnings.length ? make("div", { class: "box warn" }, "주의", make("ul", {}, ...seen.warnings.map((w) => make("li", {}, w)))) : null].filter(Boolean), "등록");
    if (!ok) return;
    done(await ask("add", body), "등록했어요. 실제로 걸어 본 뒤 '실기 확인함'을 눌러 주세요.");
    await load(); await open(seen.doc.id);
  }
}

$("add").onclick = () => once(async () => { if (await leave()) await register(); });
$("find").oninput = draw;
load().catch((why) => { $("error").textContent = why.message || "공구를 읽지 못했어요."; $("error").hidden = false; });
