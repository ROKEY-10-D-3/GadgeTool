"use strict";

const $ = selector => document.querySelector(selector);

const names = {
  Tool: "공구", Place: "장소", Hook: "후크", Rack: "걸이판", Hole: "구멍", Snapshot: "저장한 상태",
  Alias: "별명", Job: "작업", Material: "소재", Action: "동작",
  HANGS_ON: "걸려 있음", HOME: "정한 자리", BLOCKS: "가림", LIES_ON: "놓여 있음",
  ON: "달려 있음", OF: "소속", PLUGGED_IN: "꽂혀 있음", CAN_HANG_ON: "걸 수 있음", SAW: "확인함",
  REFERS_TO: "가리킴", NEEDS: "필요한 공구", ACTION: "할 동작", MATERIAL: "쓸 소재",
};
const fields = {
  text: "별명", present: "있을 때", absent: "없을 때",
  name: "이름", id: "식별자", no: "번호", state: "상태", kind: "모양", row: "행", cols: "열",
  xyz: "좌표", rod: "굵기", reach: "길이", rise: "끝 높이", by: "확인한 사람·장치",
  seen_at: "확인 시각", checked_at: "확인 시각", set_at: "정한 시각", depth: "겹친 순서", how: "가리는 방법",
};
const values = {kind: {bent: "휜 후크", straight: "곧은 후크"}, depth: ["안쪽 또는 단독", "바깥쪽"],
                how: {hook: "같은 후크", front: "꺼내는 길", table: "책상 위"}};
const colors = {
  Tool: "#6bbaff", Hook: "#ffaf68", Place: "#57d3b1", Rack: "#bca2fc", Hole: "#a4c3cc",
  Snapshot: "#ef9dc3", Alias: "#c4d19b", Job: "#c39bff", Material: "#5bd6cc", Action: "#ff9491",
};

// 새 원만 움직인다. 가까운 원은 밀고 이어진 원은 서로 당긴다.
function layout(nodes, edges) {
  const fresh = nodes.filter(n => n.x == null);
  if (!fresh.length) return;
  fresh.forEach((n, i) => {
    const near = edges.find(e => e.a === n || e.b === n);
    const base = near?.a === n ? near.b : near?.a;
    const radius = base?.x == null ? 90 * Math.sqrt(i + 1) : 190;
    n.x = (base?.x ?? 0) + radius * Math.cos(i * 2.4);
    n.y = (base?.y ?? 0) + radius * Math.sin(i * 2.4);
  });
  function push(a, b, length, strength) {
    const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
    const f = (length - d) * strength / d;
    a.dx -= dx * f;
    a.dy -= dy * f;
    b.dx += dx * f;
    b.dy += dy * f;
  }
  for (let step = 0; step < 140; step++) {
    for (const n of nodes) {
      n.dx = -n.x * .014;
      n.dy = -n.y * .018;
    }
    for (const {a, b} of edges) {
      push(a, b, a.r + b.r + 124, .14);
      // 선 가운데의 글자 자리도 비운다.
      const mid = {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, dx: 0, dy: 0};
      for (const n of nodes) {
        if (n !== a && n !== b && Math.hypot(mid.x - n.x, mid.y - n.y) < n.r + 62)
          push(mid, n, n.r + 62, .21);
      }
      a.dx += mid.dx / 2;
      b.dx += mid.dx / 2;
      a.dy += mid.dy / 2;
      b.dy += mid.dy / 2;
    }
    nodes.forEach((a, i) => {
      for (let j = 0; j < i; j++) {
        const b = nodes[j], gap = a.r + b.r + 88;
        if (Math.hypot(a.x - b.x, a.y - b.y) < gap) push(a, b, gap, .32);
      }
    });
    for (const n of fresh) {
      n.x += n.dx;
      n.y += n.dy;
    }
  }
  const placed = nodes.filter(n => !fresh.includes(n));
  for (const n of fresh) {
    const {x, y} = n;
    for (let i = 1; overlaps(n, placed); i++) {
      n.x = x + 20 * Math.sqrt(i) * Math.cos(i * 2.4);
      n.y = y + 20 * Math.sqrt(i) * Math.sin(i * 2.4);
    }
    placed.push(n);
  }
}

function overlaps(n, nodes) {
  return nodes.some(p => p !== n && Math.hypot(n.x - p.x, n.y - p.y) < n.r + p.r + 28);
}

// 양 끝을 원 둘레에서 자르고, 이름 자리가 비는 쪽으로 선을 휜다.
function route({a, b, bend, width}, boxes) {
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
  function rim(n, x, y) {
    const k = (n.r + 3) / Math.hypot(x - n.x, y - n.y);
    return [n.x + (x - n.x) * k, n.y + (y - n.y) * k];
  }
  function free(x, y) {
    const box = {x, y, w: width / 2 + 6, h: 14};
    if (boxes.some(p => {
      const dx = Math.abs(x - p.x) - box.w, dy = Math.abs(y - p.y) - box.h;
      return p.r ? Math.hypot(Math.max(0, dx), Math.max(0, dy)) < p.r : dx < p.w && dy < p.h;
    })) return false;
    boxes.push(box);
    return true;
  }
  for (let i = 0; ; i++) {
    const offset = bend + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 68;
    const cx = (a.x + b.x) / 2 - dy / d * offset, cy = (a.y + b.y) / 2 + dx / d * offset;

    if (a === b) {
      const h = a.r + 76 + i * 38, w = a.r + 44;
      const [sx, sy] = rim(a, a.x - w, a.y - h);
      const path = `M${sx} ${sy} C${a.x-w} ${a.y-h} ${a.x+w} ${a.y-h} ${2*a.x-sx} ${sy}`;
      const y = (sy + 3 * (a.y - h)) / 4;
      if (free(a.x, y)) return {path, x: a.x, y};
    } else {
      const [sx, sy] = rim(a, cx, cy), [tx, ty] = rim(b, cx, cy);
      const path = `M${sx} ${sy} Q${cx} ${cy} ${tx} ${ty}`;
      for (const t of [.5, .4, .6, .32, .68]) {
        const k = 1 - t;
        const x = k*k*sx + 2*k*t*cx + t*t*tx, y = k*k*sy + 2*k*t*cy + t*t*ty;
        if (free(x, y)) return {path, x, y};
      }
    }
  }
}

let data, mode = "now", view, graph, world, detail, nodes, edges, boxes;
const views = {};

function add(parent, tag, text, style) {
  const el = parent instanceof SVGElement ? document.createElementNS(parent.namespaceURI, tag) : document.createElement(tag);
  if (text != null) el.textContent = text;
  if (style) el.setAttribute("class", style);
  parent.append(el);
  return el;
}

function properties(item) {
  if (item.keys) {
    add(detail, "p", "속성 · " + (item.keys.join(", ") || "없음"));
    return;
  }
  const list = add(detail, "dl");
  for (const [key, raw] of Object.entries(item.props)) {
    const label = add(list, "dt", fields[key] ?? key);
    if (fields[key]) add(label, "small", key);
    let value = values[key]?.[raw] ?? raw;
    if (key.endsWith("_at")) value = new Date(raw * 1000).toLocaleString("ko-KR");
    if (key === "present" || key === "absent") value = data.knowledge.nodes["Tool/" + raw]?.title ?? raw;
    add(list, "dd", value);
  }
}

function title(n) {
  return n.title ?? names[n.kind] ?? n.kind;
}

function inspect() {
  const {chosen} = view, all = data[mode], n = all.nodes[chosen];
  detail.replaceChildren();
  for (const p of nodes) p.el.setAttribute("aria-pressed", p.id === chosen);
  if (n) {
    const head = add(detail, "h2", title(n));
    head.style.setProperty("--color", colors[n.kind]);
    add(detail, "small", n.kind + (n.count == null ? "" : " · " + n.count + "개"));
    properties(n);
    const related = all.links.filter(e => e.src === chosen || e.dst === chosen);
    add(detail, "h3", "이어진 관계 " + related.length + (mode === "structure" ? "종" : "개"));
    for (const e of related) {
      const other = e.src === chosen ? e.dst : e.src;
      const row = add(detail, "button", null, "row");
      add(row, "span", (e.src === chosen ? "→ " : "← ") + (names[e.rel] ?? e.rel));
      add(row, "b", title(all.nodes[other]));
      add(row, "small", e.rel + (e.count == null ? "" : " · " + e.count + "개"));
      row.onclick = () => {
        const hidden = view.off.delete(all.nodes[other].kind);
        view.chosen = other;
        if (hidden) draw(true);
        else inspect();
        detail.scrollTop = 0;
      };
      properties(e);
    }
  } else add(detail, "p", "항목을 누르면 속성과 관계를 볼 수 있어요.");
  if (mode === "now") add(detail, "small", "인출할 때 계산하는 가림은 빼고 DB에 기록된 가림만 보여 줍니다.");
  if (all.rules?.length) {
    add(detail, "h3", "소재별 공구 선택");
    for (const [action, material, tool, present, absent] of all.rules) {
      const conditions = [];
      if (present) conditions.push(present + " 있음");
      if (absent) conditions.push(absent + " 없음");
      add(detail, "p", material + " " + action + " → " + tool + " · " + (conditions.join(", ") || "조건 없음"));
    }
  }
}

function highlight(n) {
  const near = new Set([n]);
  for (const {a, b, line, label} of edges) {
    const dim = !!n && a !== n && b !== n;
    line.classList.toggle("dim", dim);
    label.classList.toggle("dim", dim);
    if (!dim) near.add(a).add(b);
  }
  for (const p of nodes) p.el.classList.toggle("dim", !!n && !near.has(p));
}

function circle(n) {
  const el = n.el = add(world, "g", null, "node");
  el.setAttribute("role", "button");
  el.setAttribute("tabindex", "0");
  el.style.setProperty("--color", colors[n.kind]);
  add(el, "title", title(n) + " · " + (names[n.kind] ?? n.kind));
  add(el, "circle").setAttribute("r", n.r);
  const lines = n.count != null ? [title(n), n.count + "개"] :
    title(n).length > 4 ? title(n).match(/.{1,4}(?: |$)|.{1,4}/gu) : [title(n)];
  const size = Math.min(17, n.r * 1.42 / Math.max(lines.length * 1.2, ...lines.map(s => s.trim().length)));
  lines.forEach((s, i) => {
    const t = add(el, "text", s.trim());
    t.setAttribute("y", (i - (lines.length - 1) / 2) * size * 1.2);
    t.style.fontSize = size + "px";
  });
  el.onpointerenter = () => highlight(n);
  el.onpointerleave = () => highlight();
  el.onfocus = () => highlight(n);
  el.onblur = () => highlight();
  el.onkeydown = event => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      select(n);
    }
  };
}

function select(n) {
  view.chosen = n.id;
  inspect();
  detail.scrollTop = 0;
}

function paint() {
  boxes = nodes.map(n => ({x: n.x, y: n.y, r: n.r + 6, w: n.r + 6, h: n.r + 6}));
  for (const n of nodes) n.el.setAttribute("transform", `translate(${n.x} ${n.y})`);
  for (const edge of edges) {
    const {path, x, y} = route(edge, boxes);
    edge.line.setAttribute("d", path);
    edge.label.setAttribute("transform", `translate(${x} ${y})`);
  }
  for (const n of nodes) view.positions.set(n.id, {x: n.x, y: n.y});
}

function transform() {
  world.setAttribute("transform", `translate(${view.x} ${view.y}) scale(${view.zoom})`);
}

function fit() {
  if (!boxes?.length || !graph.clientWidth) return;
  const left = Math.min(...boxes.map(p => p.x - p.w)), top = Math.min(...boxes.map(p => p.y - p.h));
  const w = Math.max(...boxes.map(p => p.x + p.w)) - left, h = Math.max(...boxes.map(p => p.y + p.h)) - top;
  view.zoom = Math.max(.05, Math.min(1.45, (graph.clientWidth - 36) / w, (graph.clientHeight - 72) / h));
  view.x = (graph.clientWidth - w * view.zoom) / 2 - left * view.zoom;
  view.y = (graph.clientHeight - h * view.zoom) / 2 - top * view.zoom - 16;
  transform();
}

function draw(refit = false) {
  const focused = nodes?.find(n => n.el === document.activeElement)?.id;
  const all = data[mode] ?? {nodes: {}, links: []};
  $("#empty").textContent = data[mode] ? "보이는 항목이 없습니다." : "화면 서버에서 아직 지식 자료를 보내지 않습니다.";
  view = views[mode] ??= {off: new Set(mode === "knowledge" ? ["Alias"] : []), positions: new Map()};
  const filters = $("#filters"), counts = new Map(), linked = new Set(all.links.flatMap(e => [e.src, e.dst]));
  filters.replaceChildren();
  world.replaceChildren();
  for (const tab of $("nav").children) tab.setAttribute("aria-pressed", tab.id === mode);
  for (const n of Object.values(all.nodes)) counts.set(n.kind, (counts.get(n.kind) ?? 0) + (n.count ?? 1));
  function toggle(kind, label) {
    const button = add(filters, "button", label);
    if (kind !== "loose") button.style.setProperty("--color", colors[kind]);
    button.setAttribute("aria-pressed", !view.off.has(kind));
    button.onclick = () => {
      if (!view.off.delete(kind)) view.off.add(kind);
      draw(true);
    };
  }
  for (const [kind, count] of counts) toggle(kind, (names[kind] ?? kind) + " " + count);
  const loose = id => mode === "now" && all.nodes[id].kind === "Tool" && !linked.has(id);
  const ids = Object.keys(all.nodes), alone = ids.filter(loose).length;
  if (alone) toggle("loose", "연결 없는 공구 " + alone);
  nodes = [];
  for (const id of ids) {
    const n = all.nodes[id];
    if (view.off.has(n.kind) || (loose(id) && view.off.has("loose"))) continue;
    const r = n.count == null ? 43 : 43 + Math.min(32, 4 * Math.log2(n.count));
    const p = {id, ...n, r, ...view.positions.get(id)};
    if (overlaps(p, nodes)) p.x = null;
    nodes.push(p);
  }
  const byId = new Map(nodes.map(n => [n.id, n]));
  edges = all.links.filter(e => byId.has(e.src) && byId.has(e.dst)).map(e => ({
    a: byId.get(e.src), b: byId.get(e.dst), rel: e.rel, line: add(world, "path", null, "edge"),
  }));
  for (const e of edges) {
    const pair = edges.filter(p => p.a === e.a && p.b === e.b || p.a === e.b && p.b === e.a);
    e.bend = (pair.indexOf(e) - (pair.length - 1) / 2) * (e.a.id < e.b.id ? 108 : -108);
    e.label = add(world, "text", names[e.rel] ?? e.rel, "label");
    e.width = e.label.getComputedTextLength();
  }
  const fresh = nodes.filter(n => n.x == null);
  layout(nodes, edges);
  for (const n of nodes) circle(n);
  paint();
  $("#empty").hidden = !!nodes.length;
  if (!view.zoom || refit) fit();
  else transform();
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    for (const n of fresh) {
      n.el.animate([{transform: `translate(${n.x * .91}px, ${n.y * .91}px) scale(.65)`, opacity: 0},
                    {transform: `translate(${n.x}px, ${n.y}px) scale(1)`, opacity: 1}],
                   {duration: 460, easing: "ease-out"});
    }
  }
  if (!byId.has(view.chosen)) view.chosen = edges[0]?.a.id ?? nodes[0]?.id;
  if (focused) byId.get(focused)?.el.focus({preventScroll: true});
  if (data[mode]) inspect();
  else detail.replaceChildren();
}

function gestures() {
  const pointers = new Map();
  let target, moved, start, origin;
  function point(e) {
    const rect = graph.getBoundingClientRect();
    return {x: e.clientX - rect.left, y: e.clientY - rect.top};
  }
  function center() {
    const [a, b = a] = pointers.values();
    return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) || 1};
  }
  function zoom(from, to, factor) {
    const scale = Math.max(.05, Math.min(6, view.zoom * factor));
    view.x = to.x - (from.x - view.x) * scale / view.zoom;
    view.y = to.y - (from.y - view.y) * scale / view.zoom;
    view.zoom = scale;
    transform();
  }
  graph.onwheel = e => {
    if (!nodes?.length) return;
    e.preventDefault();
    zoom(point(e), point(e), Math.exp(-e.deltaY * (e.deltaMode ? .04 : .0015)));
  };
  graph.onpointerdown = e => {
    if (e.button !== 0 || !nodes?.length) return;
    graph.setPointerCapture(e.pointerId);
    start = point(e);
    pointers.set(e.pointerId, start);
    moved = pointers.size > 1;
    target = moved ? null : nodes.find(n => n.el.contains(e.target));
    if (target) origin = {x: target.x, y: target.y};
  };
  graph.onpointermove = e => {
    if (!pointers.has(e.pointerId)) return;
    const from = center(), at = point(e);
    if (!moved && Math.hypot(at.x - start.x, at.y - start.y) < 4) return;
    moved = true;
    pointers.set(e.pointerId, at);
    const to = center();
    if (!target) return zoom(from, to, to.d / from.d);
    const {x, y} = target;
    target.x = origin.x + (at.x - start.x) / view.zoom;
    target.y = origin.y + (at.y - start.y) / view.zoom;
    if (overlaps(target, nodes)) Object.assign(target, {x, y});
    paint();
  };
  graph.onpointerup = graph.onlostpointercapture = graph.onpointercancel = e => {
    if (!pointers.delete(e.pointerId)) return;
    if (e.type === "pointerup" && !moved && target) select(target);
    target = null;
  };
  return pointers;
}

let active;
async function refresh() {
  try {
    const res = await fetch("/db/data", {cache: "no-store"});
    if (!res.ok) throw new Error();
    const next = await res.json();
    $("#error").hidden = !next.error;
    $("main").hidden = !!next.error;
    if (next.error) {
      $("#error").textContent = next.error;
      $("#stamp").textContent = "조회 실패";
      return;
    }
    if (!active.size) {
      const changed = JSON.stringify(data?.[mode]) !== JSON.stringify(next[mode]);
      data = next;
      if (changed) {
        const scroll = detail.scrollTop;
        draw();
        detail.scrollTop = scroll;
      }
    }
    $("#stamp").textContent = "조회 " + new Date().toLocaleTimeString("ko-KR");
  } catch {
    $("#error").hidden = false;
    $("#error").textContent = "화면 서버에서 자료를 받지 못했습니다.";
    $("main").hidden = true;
    $("#stamp").textContent = "조회 실패";
  } finally {
    setTimeout(refresh, 5000);
  }
}

if (typeof document === "undefined") module.exports = {layout, overlaps, route};
else {
  graph = $("#graph");
  world = $("#world");
  detail = $("aside");
  active = gestures();
  $("#fit").onclick = fit;
  window.addEventListener("resize", fit);
  for (const tab of $("nav").children) tab.onclick = () => {
    if (!data) return;
    mode = tab.id;
    draw();
    detail.scrollTop = 0;
  };
  refresh();
}
