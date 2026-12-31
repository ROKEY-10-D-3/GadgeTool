"use strict";

const $ = selector => document.querySelector(selector);

const names = {
  Tool: "공구", Place: "장소", Hook: "후크", Rack: "걸이판", Hole: "구멍", Snapshot: "저장한 상태",
  Alias: "별명", Job: "작업", Material: "소재", Action: "동작", Group: "공구 분류",
  HANGS_ON: "걸려 있음", HOME: "정한 자리", BLOCKS: "가림", LIES_ON: "놓여 있음",
  ON: "달려 있음", OF: "소속", PLUGGED_IN: "꽂혀 있음", CAN_HANG_ON: "걸 수 있음", SAW: "확인함",
  REFERS_TO: "가리킴", NEEDS: "필요한 공구", ACTION: "할 동작", MATERIAL: "쓸 소재", IS_A: "속한 분류",
};
const fields = {
  pair: "함께 쓰는 자리", margin: "여유(mm)", text: "별명", present: "있을 때", absent: "없을 때",
  name: "이름", id: "식별자", no: "번호", state: "상태", kind: "모양", row: "행", cols: "열",
  xyz: "좌표", rod: "굵기", reach: "길이", rise: "끝 높이", by: "확인한 사람·장치",
  seen_at: "확인 시각", checked_at: "확인 시각", set_at: "정한 시각", depth: "겹친 순서", how: "가리는 방법",
};
const values = {kind: {bent: "휜 후크", straight: "곧은 후크"}, depth: ["안쪽 또는 단독", "바깥쪽"],
                how: {hook: "같은 후크", front: "꺼내는 길", table: "책상 위"}};
const colors = {
  Tool: "#6bbaff", Hook: "#ffaf68", Place: "#57d3b1", Rack: "#bca2fc", Hole: "#a4c3cc",
  Snapshot: "#ef9dc3", Alias: "#c4d19b", Job: "#f2d35c", Material: "#c9a78c", Action: "#ff9491",
  Group: "#8fd1ff",
};

const people = {tool_task: "로봇 작업", give_task: "로봇 작업"};
const TECH = ["name", "id", "xyz", "rod", "reach", "rise", "pair", "margin"];      // 원본 보기에서만 보인다

// 공구와 후크를 표의 줄로 바꾼다. 관계 이름을 몰라도 읽을 수 있게 한다.
function rows({nodes, links}, stand = []) {
  const of = (id, rel, end = "src") => links.filter(e => e[end] === id && e.rel === rel && nodes[e.src] && nodes[e.dst]);
  const nos = list => [...new Set(list.map(e => nodes[e.dst].props.no))].sort((a, b) => a - b);
  const told = list => list.length ? list.join(", ") + "번 후크" : "";
  const word = id => nodes[id].title ?? nodes[id].props.name ?? id;
  const times = list => list.map(e => e.props.seen_at).filter(Boolean);
  const tools = [], hooks = [], checks = [];
  for (const [id, n] of Object.entries(nodes)) {
    if (n.kind === "Tool") {
      const hung = of(id, "HANGS_ON"), lies = of(id, "LIES_ON"), here = [...hung, ...lies], home = nos(of(id, "HOME"));
      const cell = stand.find(c => `Tool/${c.tool}` === id), front = of(id, "BLOCKS", "dst").map(e => word(e.src)), at = Math.min(...times(here));
      const right = hung.length && home.length && nos(hung).join() === home.join();
      const state = !here.length ? ["모름", "위치 모름"] : cell ? (lies.some(e => e.dst === "Place/꽂이") ? ["좋음", "제자리"] : ["다름", "꽂이에 없음"]) : !home.length ? ["없음", "자리 안 정함"] :
        right ? ["좋음", "제자리"] : hung.length ? ["다름", "다른 자리"] : ["다름", "자리에 없음"];
      checks.push(...times(here));
      tools.push({key: id.slice(id.indexOf("/") + 1), name: word(id), where: told(nos(hung)) || lies.map(e => word(e.dst)).join(", ") || "모름",
        home: cell ? `꽂이 ${cell.no}번 칸` : told(home) || "없음", look: state[0], state: state[1], front: [...new Set(front)],
        at: Number.isFinite(at) ? at : null, by: here.map(e => e.props.by).find(Boolean) ?? null});
    } else if (n.kind === "Hook") {
      const on = of(id, "HANGS_ON", "dst").sort((a, b) => (a.props.depth ?? 0) - (b.props.depth ?? 0));
      if (n.props.checked_at) checks.push(n.props.checked_at);
      hooks.push({no: n.props.no, on: on.map(e => word(e.src)).join(" → ") || (n.props.state === "확인 못 함" ? "확인 못 함" : n.props.state === "있음" ? "무언가 있음" : "비어 있음"),
        full: on.length > 0, unknown: !on.length && n.props.state !== "비어 있음",
        owner: of(id, "HOME", "dst").map(e => word(e.src)).join(", "), kind: values.kind[n.props.kind] ?? "", at: n.props.checked_at ?? null});
    }
  }
  tools.sort((a, b) => a.name.localeCompare(b.name, "ko"));
  hooks.sort((a, b) => a.no - b.no);
  return {tools, hooks, oldest: checks.length ? Math.min(...checks) : null};
}

const mean = xs => xs.reduce((sum, x) => sum + x, 0) / xs.length;
const overlaps = (n, nodes) => nodes.some(p => p !== n && Math.hypot(n.x - p.x, n.y - p.y) < n.r + p.r + 16);

function current(items, links, zones, narrow) {
  const hooks = items.filter(n => n.kind === "Hook").sort((a, b) => a.props.no - b.props.no);
  const places = items.filter(n => n.kind === "Place");
  const x = narrow ? [52, 188, 324] : [100, 378, 656];
  const step = narrow ? 108 : 100;
  const rack = items.find(n => n.kind === "Rack") ?? {id: "Rack/view", kind: "Rack", r: 40, hooks: hooks.length};
  if (!items.includes(rack)) items.push(rack);
  for (const [i, text] of ["공구", "후크·책상", "걸이판"].entries()) zones.push({text, x: x[i], y: 14});
  for (const h of hooks) {
    h.title = h.props.no + "번 후크";
    const hung = links.filter(e => e.b === h && e.rel === "HANGS_ON");
    h.empty = !hung.length && h.props.state !== "있음";
    h.unchecked = !hung.length && h.props.state === "확인 못 함";
    if (hung.length > 1) for (const e of hung) {
      const front = e.props.depth ?? Number(links.some(l => l.rel === "BLOCKS" && l.a === e.a &&
        hung.some(other => other.a === l.b)));
      e.a.order = front ? "앞쪽" : "안쪽";
    }
    if (!links.some(e => e.a === h && e.rel === "ON"))
      links.push({a: h, b: rack, src: h.id, dst: rack.id, rel: "ON", props: {}});
  }

  const column = [], unknown = [];
  for (const t of items.filter(n => n.kind === "Tool")) {
    const here = links.filter(e => e.a === t && ["HANGS_ON", "LIES_ON"].includes(e.rel));
    const home = links.filter(e => e.a === t && e.rel === "HOME");
    const near = here.length ? here : home;
    t.location = near.map(e => e.rel + e.dst + ":" + (e.props.depth ?? 0)).sort().join();
    if (!near.length && !links.some(e => e.rel === "BLOCKS" && (e.a === t || e.b === t))) {
      unknown.push(t);
      continue;
    }
    for (const e of here) e.home = home.some(l => l.b === e.b);
    t.home = here.length > 0 && here.every(e => e.home) && here.length === home.length;
    t.missing = !here.length;
    t.x = x[0];
    t.targets = near.map(e => e.b);
    column.push(t);
  }
  // 한 자리에 공구가 여러 개면 그만큼 줄을 늘린다.
  const pairs = column.filter(t => t.targets.length > 1);
  let next = 96, previous, occupied = false;
  for (const n of [...hooks, ...places]) {
    const group = column.filter(t => t.targets.length === 1 && t.targets[0] === n);
    // 두 후크 사이에 공구 한 칸을 남긴다.
    if (pairs.some(t => t.targets.includes(previous) && t.targets.includes(n)) &&
        (group.length || occupied)) next += step;
    occupied = group.length > 0;
    previous = n;
    n.x = x[1];
    n.y = next + Math.max(0, group.length - 1)*step/2;
    group.forEach((t, i) => { t.y = next + i*step; });
    next += Math.max(1, group.length)*step;
  }
  rack.x = x[2];
  rack.y = hooks.length ? mean(hooks.map(h => h.y)) : 96;
  for (const t of pairs) t.y = mean(t.targets.map(n => n.y));
  // 가림만 있으면 상대 공구 곁에 둔다.
  for (const t of column) if (t.y == null) {
    const other = links.find(e => e.rel === "BLOCKS" && (e.a === t || e.b === t));
    t.y = (other.a === t ? other.b : other.a).y ?? next;
    while (overlaps(t, column)) t.y += step;
  }
  let last = 96 - step;
  for (const t of column.sort((a, b) => a.y - b.y || Number(a.missing) - Number(b.missing))) {
    last = t.y = Math.max(t.y, last + step);
  }
  if (!unknown.length) return;
  // 넓은 화면에서는 오른쪽에 두어 처음부터 모두 보이게 한다.
  const left = narrow ? 0 : x[2] + 100, y = narrow ? Math.max(last, rack.y, next - step) + 68 : 46;
  const w = narrow ? x[2] + x[0] : 246, columns = Math.floor(w/82);
  unknown.forEach((n, i) => {
    n.r = 32;
    n.x = left + (i % columns + .5)*w/columns;
    n.y = y + 80 + Math.floor(i/columns)*82;
  });
  zones.push({text: "위치 모름", x: left, y, w, h: 48 + 82*Math.ceil(unknown.length/columns)});
}

function knowledge(items, links, zones, off, narrow) {
  const jobs = items.filter(n => n.kind === "Job");
  const group = j => links.find(e => e.a === j && e.rel === "ACTION")?.b;
  const tools = j => links.filter(e => e.a === j && e.rel === "NEEDS").map(e => e.b.id).sort().join();
  jobs.sort((a, b) => (group(b)?.id ?? "").localeCompare(group(a)?.id ?? "", "ko") ||
    tools(a).localeCompare(tools(b)));
  const x = narrow ? [50, 174, 356, 470] : [100, 378, 760, 1000];
  const aliases = !off.has("Alias") && items.some(n => n.kind === "Alias");
  const step = aliases ? 144 : 102;
  const unused = [];
  let y = 44;
  for (const [i, text] of ["소재", "작업", "공구", "공구 분류"].entries()) zones.push({text, x: x[i], y: 12});
  for (const action of new Set(jobs.map(group))) {
    const members = jobs.filter(j => group(j) === action);
    const h = members.length*step + 40;
    zones.push({text: action ? title(action) : "기타", id: action?.id, x: x[1] - 60, y, w: 120, h, kind: "Job"});
    members.forEach((n, i) => { n.x = x[1]; n.y = y + 80 + i*step; });
    y += h + 14;
  }
  for (const kind of ["Material", "Tool"]) {
    const column = [];
    for (const n of items.filter(n => n.kind === kind)) {
      const near = links.filter(e => e.b === n && e.a.kind === "Job").map(e => e.a.y);
      if (!near.length) {
        n.r = 32;
        unused.push(n);
        continue;
      }
      n.x = x[kind === "Tool" ? 2 : 0];
      n.y = mean(near);
      column.push(n);
    }
    let last = 22;
    for (const n of column.sort((a, b) => a.y - b.y)) {
      last = n.y = Math.max(n.y, last + step);
      y = Math.max(y, last + 64);
    }
  }
  // 공구 분류는 그 안의 공구들 오른쪽 가운데에 둔다. 같은 분류의 공구는 같은 일을 한다
  let lastGroup = 22;
  const groups = items.filter(n => n.kind === "Group").map(n => {
    const near = links.filter(e => e.rel === "IS_A" && e.b === n && e.a.x != null).map(e => e.a.y);
    if (!near.length) { n.r = 32; unused.push(n); return null; }
    n.x = x[3];
    n.y = mean(near);
    return n;
  }).filter(Boolean);
  for (const n of groups.sort((a, b) => a.y - b.y)) lastGroup = n.y = Math.max(n.y, lastGroup + step);
  const w = x[3] + x[0], columns = Math.floor(w/(aliases ? 252 : 82)) || 1;
  if (unused.length) {
    const gap = aliases ? 144 : 82;
    unused.forEach((n, i) => {
      n.x = (i % columns+.5)*w/columns + (aliases ? -65 : 0);
      n.y = y + gap/2 + 36 + Math.floor(i/columns)*gap;
    });
    zones.push({text: "아직 쓰는 작업 없음", x: 0, y, w, h: 48 + gap*Math.ceil(unused.length/columns)});
  }
  if (!aliases) return;
  const placed = items.filter(n => n.x != null);
  for (const n of [...placed]) {
    const list = links.filter(e => e.rel === "REFERS_TO" && e.b === n && e.a.x == null).map(e => e.a);
    const dir = n.kind === "Material" && n.r > 32 ? -1 : 1;
    list.forEach((a, i) => {
      a.r = 24;
      a.x = n.x + dir*(92 + 68*Math.floor(i/2));
      a.y = n.y + (i % 2 ? 34 : -34);
      while (overlaps(a, placed)) a.x += dir*68;
      placed.push(a);
    });
  }
}

function structure(items) {
  const rows = [["Alias", "Material", "Job", "Action"], ["Snapshot", "Tool", "Group"], ["Place", "Hook", "Hole", "Rack"]];
  for (const n of items) {
    if (!rows.some(row => row.includes(n.kind))) rows[1].push(n.kind);
    n.r = 43 + Math.min(30, 4*Math.log2(n.count || 1));
  }
  rows.forEach((row, i) => {
    row.forEach((kind, j) => {
      const n = items.find(p => p.kind === kind);
      if (n) { n.x = (j - (i ? 1 : 1.5))*284; n.y = i*286; }
    });
  });
}

function overview({now, knowledge}) {
  const nodes = {...knowledge.nodes, ...now.nodes};
  const rack = Object.keys(nodes).find(id => nodes[id].kind === "Rack") ?? "Rack/view";
  nodes[rack] ??= {kind: "Rack", props: {}};
  const links = [...now.links, ...knowledge.links];
  for (const [id, n] of Object.entries(nodes)) {
    if (n.kind === "Hole") delete nodes[id];
    if (n.kind === "Hook") links.push({src: id, rel: "ON", dst: rack, props: {}});
  }
  const unique = new Map();
  for (const e of links) if (nodes[e.src] && nodes[e.dst])
    unique.set(JSON.stringify([e.src, e.rel, e.dst, e.props]), e);
  return {nodes, links: [...unique.values()]};
}

function initialOff(mode) {
  return new Set(mode === "overview" ? ["Alias", "CAN_HANG_ON"] : mode === "knowledge" ? ["Alias"] : []);
}

// 이어진 원은 당기고 가까운 원은 민다. 마지막에는 겹침만 푼다.
function relax(group, pairs, w, h) {
  for (let step = 0; step < 220; step++) {
    const k = Math.min(1, (190-step)/60);
    for (const n of group) {
      n.dx = -.008*n.x + .32*(Math.min(w, Math.max(-w, n.x)) - n.x);
      n.dy = -.016*n.y + .32*(Math.min(h, Math.max(-h, n.y)) - n.y);
    }
    for (const {a, b, spring} of pairs) {
      const x = a.x-b.x, y = a.y-b.y, d = Math.sqrt(x*x+y*y);
      const gap = a.r+b.r+42;
      if (k <= 0) {
        if (d < gap) {
          const f = (gap-d)/d/2;
          a.x += x*f; a.y += y*f;
          b.x -= x*f; b.y -= y*f;
        }
        continue;
      }
      const f = (Math.max(0, gap-d)*.43 + 180000/(d*d+1200) - spring*(d-gap))/d;
      a.dx += x*f; a.dy += y*f;
      b.dx -= x*f; b.dy -= y*f;
    }
    if (k > 0) for (const n of group) {
      const f = k*Math.min(.55, 44/Math.hypot(n.dx,n.dy));
      n.x += n.dx*f; n.y += n.dy*f;
    }
  }
}

function spread(items, edges, narrow) {
  const near = new Map(items.map(n => [n, new Set()]));
  for (const {a, b} of edges) {
    near.get(a).add(b);
    near.get(b).add(a);
  }
  const group = items.filter(n => near.get(n).size);
  const alone = items.filter(n => !near.get(n).size);
  const ratio = narrow ? .65 : 2.15;
  const w = 58*Math.sqrt(group.length*ratio), h = w/ratio;
  const pairs = [];
  const points = group.map(n => ({x: 0, y: 0, dx: 0, dy: 0, r: n.r}));
  group.forEach((a, i) => {
    for (let j = 0; j < i; j++) {
      const b = group[j];
      const shared = [...near.get(a)].some(p => near.get(b).has(p));
      pairs.push({a: points[i], b: points[j], spring: near.get(a).has(b) ? .23 : shared ? .025 : 0});
    }
  });

  // 시작 각도를 바꿔 보고, 원을 가로지르거나 서로 엇갈리는 선이 적은 쪽을 쓴다.
  let best = Infinity, positions;
  const side = (a,b,p) => (b.x-a.x)*(p.y-a.y) - (b.y-a.y)*(p.x-a.x);
  for (let seed = 1; seed <= 5; seed++) {
    points.forEach((n, i) => {
      n.x = w*Math.cos(i*seed*2.4);
      n.y = h*Math.sin(i*seed*2.4);
    });
    relax(points, pairs, w, h);
    group.forEach((n, i) => { n.x = points[i].x; n.y = points[i].y; });
    let score = 0;
    for (const {a, b} of edges) {
      score += ((a.x-b.x)**2 + (a.y-b.y)**2)/40000;
      for (const n of group) if (n !== a && n !== b && !clearOf(n,a,b)) score += 6;
      for (const {a:c,b:d} of edges)
        if (side(a,b,c)*side(a,b,d)<0 && side(c,d,a)*side(c,d,b)<0) score++;
    }
    if (score < best) {
      best = score;
      positions = group.map(({x, y}) => ({x, y}));
    }
  }
  group.forEach((n, i) => Object.assign(n, positions[i]));
  const bottom = Math.max(0, ...group.map(n => n.y)) + 120;
  const right = Math.max(0, ...group.map(n => n.x)) + 120;
  const rows = Math.max(1, Math.ceil(Math.sqrt(group.length)/1.5));
  const cols = Math.min(alone.length, Math.ceil(Math.sqrt(items.length*ratio)));
  alone.forEach((n, i) => {
    if (!narrow && alone.length <= rows) {
      n.x = right;
      n.y = (i - (alone.length-1)/2)*110;
      return;
    }
    n.x = (i%cols - (cols-1)/2)*110;
    n.y = bottom + Math.floor(i/cols)*110;
  });
}

function layout(mode, all, off = initialOff(mode),
                pins = new Map(), narrow = false) {
  const items = Object.entries(all.nodes).map(([id, n]) => ({id, ...n, r: 40}));
  const visible = mode === "overview" ? items.filter(n => !off.has(n.kind)) : items;
  if (mode === "overview") visible.sort((a, b) => a.id < b.id ? -1 : 1);
  const byId = new Map(visible.map(n => [n.id, n]));
  const links = all.links.map(e => ({...e, a: byId.get(e.src), b: byId.get(e.dst)}))
    .filter(e => e.a && e.b && !off.has(e.rel));
  const zones = [];
  if (mode === "overview") {
    for (const n of visible) {
      if (n.kind === "Alias") n.r = 31;
      Object.assign(n, pins.get(n.id));
    }
    if (visible.some(n => n.x == null || overlaps(n, visible))) spread(visible, links, narrow);
  }
  if (mode === "now") current(items, links, zones, narrow);
  if (mode === "knowledge") knowledge(items, links, zones, off, narrow);
  if (mode === "structure") structure(items);
  const nodes = items.filter(n => n.x != null && !off.has(n.kind));
  for (const n of nodes) {
    const pin = pins.get(n.id);
    if (pin && pin.location === n.location && !overlaps({...n, ...pin}, nodes.filter(p => p !== n)))
      Object.assign(n, pin);
  }
  const edges = [];
  for (const e of links) {
    if (!nodes.includes(e.a) || !nodes.includes(e.b)) continue;
    e.text = "";
    if (mode === "now") {
      if (e.rel === "CAN_HANG_ON") continue;
      if (e.home && !e.a.home) e.text = "✓";
      if (e.rel === "HOME" && links.some(l => l.home && l.a === e.a && l.b === e.b)) continue;
    } else if (mode === "knowledge") {
      if (e.rel === "MATERIAL") [e.a, e.b] = [e.b, e.a];
      for (const k of ["present", "absent"]) {
        const tool = e.props?.[k];
        if (tool) e.text += (byId.get("Tool/"+tool)?.title ?? (tool === "ruler" ? "쇠자" : tool)) +
          (k === "present" ? " 있음" : " 없음");
      }
    } else e.text = names[e.rel] ?? e.rel;
    edges.push(e);
  }
  for (const e of edges) {
    const pair = edges.filter(p => p.a === e.a && p.b === e.b || p.a === e.b && p.b === e.a);
    if (mode === "knowledge" && e.text) {
      const group = edges.filter(p => p.a === e.a && p.text).sort((p, q) => p.b.y - q.b.y);
      e.offset = (group.indexOf(e) - (group.length - 1)/2)*42;
    }
    e.bend = (pair.indexOf(e) - (pair.length - 1)/2)*(e.a.id < e.b.id ? 74 : -74);
    if (mode === "overview") e.bend *= .55;
  }
  return {nodes, edges, zones: zones.filter(z => !off.has(byId.get(z.id)?.kind))};
}

function clearOf(p, a, b) {
  const r = p.r + 4;
  if (p.x + r < Math.min(a.x, b.x) || p.x - r > Math.max(a.x, b.x) ||
      p.y + r < Math.min(a.y, b.y) || p.y - r > Math.max(a.y, b.y)) return true;
  const x = b.x - a.x, y = b.y - a.y;
  const t = Math.max(0, Math.min(1, ((p.x - a.x)*x + (p.y - a.y)*y)/(x*x + y*y || 1)));
  return (p.x - a.x - t*x)**2 + (p.y - a.y - t*y)**2 >= r*r;
}

// 직선이 막히면 원 둘레의 점 중 서로 보이는 점을 거쳐 최단 경로를 찾는다.
function detour(a, b, obstacles) {
  const clear = (u, v) => obstacles.every(p => clearOf(p, u, v));
  if (clear(a, b)) return [a, b];
  const points = [b];
  for (const p of obstacles) for (let i = 0; i < 12; i++) {
    const angle = Math.PI*i/6, r = p.r + 8;
    points.push({x: p.x + r*Math.cos(angle), y: p.y + r*Math.sin(angle)});
  }
  const costs = new Map([[a, 0]]), prev = new Map();
  let u = a;
  while (u !== b) {
    let next, best = Infinity;
    for (const v of points) {
      const cost = costs.get(u) + Math.hypot(u.x - v.x, u.y - v.y);
      if (cost < (costs.get(v) ?? Infinity) && clear(u, v)) {
        costs.set(v, cost);
        prev.set(v, u);
      }
      const score = costs.get(v) + Math.hypot(v.x - b.x, v.y - b.y);
      if (score < best) { best = score; next = v; }
    }
    if (!next) return [];
    points.splice(points.indexOf(next), 1);
    u = next;
  }
  const path = [b];
  while (path[0] !== a) path.unshift(prev.get(path[0]));
  return path;
}

function route({a, b, bend = 0, offset}, nodes, mode) {
  const others = nodes.filter(n => n !== a && n !== b);
  // 두 줄 사이가 비어 있으면 그 안에서만 휜다.
  const start = a.x + a.r + 3, end = b.x - b.r - 3;
  if (mode === "now" && start < end && others.every(n =>
      n.x + n.r + 3 <= start || n.x - n.r - 3 >= end ||
      n.y + n.r + 3 < Math.min(a.y, b.y) || n.y - n.r - 3 > Math.max(a.y, b.y)))
    return [{x: start, y: a.y, curve: true}, {x: end, y: b.y}];
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
  let points;
  if (a === b) {
    for (let i = 0; i < 16; i++) {
      const angle = i*Math.PI/8, r = a.r + 78;
      const loop = [a, ...[-.52, 0, .52].map(t => ({
        x: a.x + r*Math.cos(angle + t), y: a.y + r*Math.sin(angle + t)
      })), a];
      if (loop.slice(1).every((p, j) => others.every(n => clearOf(n, loop[j], p)))) {
        points = loop;
        break;
      }
    }
  } else if (offset != null && dx >= 210) {
    const start = {x: a.x + 52, y: a.y + offset}, end = {x: a.x + 138, y: start.y};
    const line = [a, start, end, b];
    if (line.slice(1).every((p, i) => others.every(n => clearOf(n, line[i], p)))) points = line;
  } else if (bend) {
    const mid = {x: (a.x + b.x)/2 - dy/d*bend, y: (a.y + b.y)/2 + dx/d*bend};
    if (nodes.every(n => Math.hypot(mid.x - n.x, mid.y - n.y) >= n.r + 6)) {
      const first = detour(a, mid, others), last = detour(mid, b, others);
      if (first.length && last.length) points = first.concat(last.slice(1));
    }
  }
  if (!points && mode === "overview" && a !== b) {
    // 먼저 직선에 걸리는 원만 돌아 본다.
    const path = detour(a, b, others.filter(n => !clearOf(n, a, b)));
    if (path.length && path.slice(1).every((p,i) => others.every(n => clearOf(n, path[i], p)))) points = path;
  }
  if (!points) points = a === b ? [] : detour(a, b, others);
  function rim(n, p) {
    const k = (n.r + 3)/Math.hypot(p.x - n.x, p.y - n.y);
    return {x: n.x + (p.x - n.x)*k, y: n.y + (p.y - n.y)*k};
  }
  if (points.length) {
    points[0] = rim(a, points[1]);
    points[points.length - 1] = rim(b, points.at(-2));
  }
  return points;
}

function pathData(e, nodes, mode) {
  const {points} = e;
  if (!points.length) return "";
  const xy = p => p.x + " " + p.y;
  if (mode === "knowledge") return "M" + points.map(xy).join(" L");
  if (points[0].curve) {
    const [p, q] = points, mid = (p.x + q.x)/2;
    return `M${xy(p)} C${mid} ${p.y} ${mid} ${q.y} ${xy(q)}`;
  }

  // 우회하는 선은 모서리를 깎아도 다른 원에 닿지 않는 만큼만 둥글린다.
  let d = "M" + xy(points[0]);
  for (let i = 1; i < points.length - 1; i++) {
    const p = points[i];
    function toward(q, length) {
      const k = Math.min(.5, length / Math.hypot(q.x - p.x, q.y - p.y));
      return {x: p.x + (q.x - p.x)*k, y: p.y + (q.y - p.y)*k};
    }
    let length = 60, u, v;
    do {
      u = toward(points[i-1], length);
      v = toward(points[i+1], length);
      length /= 2;
    } while (length > 1 && nodes.some(n => !clearOf(n, u, v)));
    d += " L" + xy(u) + " Q" + xy(p) + " " + xy(v);
  }
  return d + " L" + xy(points.at(-1));
}

function labelPosition(points, width, boxes) {
  const segments = points.slice(1).map((p, i) => ({p, q: points[i], length: Math.hypot(p.x - points[i].x, p.y - points[i].y)}));
  segments.sort((a, b) => b.length - a.length);
  const w = width/2 + 7, h = 14;
  for (let i = 0; ; i++) {
    const offset = (i % 2 ? 1 : -1)*Math.ceil(i/2)*16;
    for (const {p, q} of segments) for (const t of [.5, .32, .68, .2, .8]) {
      const x = p.x + (q.x - p.x)*t, y = p.y + (q.y - p.y)*t + offset;
      if (boxes.every(b => Math.abs(x - b.x) >= w + b.w || Math.abs(y - b.y) >= h + b.h)) {
        boxes.push({x, y, w, h});
        return {x, y};
      }
    }
  }
}

let data, mode = "tools", view, graph, world, detail, nodes, edges, boxes, zones;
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
    if (!fields[key] || TECH.includes(key) || key === "text") continue;
    add(list, "dt", fields[key]);
    let value = values[key]?.[raw] ?? raw;
    if (key === "cols" && Array.isArray(raw)) value = raw.join("-");
    if (key === "by") value = people[raw] ?? raw;
    if (key.endsWith("_at")) value = new Date(raw * 1000).toLocaleString("ko-KR");
    if (key === "present" || key === "absent") value = data.knowledge.nodes["Tool/" + raw]?.title ?? raw;
    add(list, "dd", value);
  }
  if (!list.children.length) list.remove();
}

function original(value) {
  const box = add(detail, "details");
  add(box, "summary", "DB 원본 보기");
  add(box, "pre", JSON.stringify(value, null, 1));
}

function table() {
  const {tools, hooks, oldest} = data.tools, now = Date.now() / 1000;
  const old = oldest !== null && now - oldest >= 600;
  const when = t => t ? new Date(t * 1000).toLocaleString("ko", {month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit"}) + ` (${ago(now - t)} 전)` : "기록 없음";
  $("#old").hidden = !old && oldest !== null;
  $("#old").textContent = oldest === null ? "아직 확인한 기록이 없어요. 시작 전에 실물과 비교하세요." : old ? `가장 오래된 확인이 ${ago(now - oldest)} 전이에요. 시작 전에 실물과 비교하세요.` : "";
  const fill = (body, list, cells, none) => {
    body.replaceChildren();
    for (const item of list) {
      const row = add(body, "tr");
      for (const [name, text, look] of cells(item)) add(row, name === "" && look !== "fix" ? "th" : "td", text, look).dataset.name = name;
    }
    if (!list.length) add(add(body, "tr"), "td", none).colSpan = 6;
  };
  const focused = document.activeElement?.dataset?.tool;
  const known = tools.filter(t => t.where !== "모름" || t.home !== "없음"), rest = tools.filter(t => !known.includes(t));
  const fix = (parent, t, text) => {
    const link = add(parent, "a", text);
    link.href = "/talk#board=" + encodeURIComponent(t.key);
    link.dataset.tool = t.key;
    link.setAttribute("aria-label", t.name + " 위치 고치기");
    if (focused === t.key) link.focus({preventScroll: true});
  };
  fill($("#tool-rows"), known, t => [["", t.name], ["지금 위치", t.where, "main"], ["정한 자리", t.home],
    ["상태", t.state + (t.front.length ? ` · ${t.front.join(", ")} 뒤에 있음` : ""), "state " + t.look],
    ["마지막 확인", when(t.at) + (t.by ? ` · ${people[t.by] ?? t.by}` : ""), t.at && now - t.at < 600 ? "" : "late"], ["", "", "fix"]], tools.length ? "위치를 기록한 공구가 없어요." : "DB에 공구가 없어요.");
  known.forEach((t, i) => fix($("#tool-rows").children[i].lastChild, t, "고치기"));
  const more = $("#unplaced");
  more.hidden = !rest.length;
  more.textContent = `위치도 자리도 기록하지 않은 공구 ${rest.length}개 (누르면 고쳐요): `;
  rest.forEach((t, i) => { if (i) more.append(", "); fix(more, t, t.name); });
  fill($("#hook-rows"), hooks, h => [["", h.no + "번"], ["걸린 공구", h.on, h.full ? "main" : h.unknown ? "late" : ""], ["자리 주인", h.owner || "없음"], ["모양", h.kind],
    ["마지막 확인", when(h.at), h.at && now - h.at < 600 ? "" : "late"]], "DB에 후크가 없어요.");
}

const ago = s => s < 60 ? "1분 안" : s < 3600 ? `${Math.floor(s / 60)}분` : s < 86400 ? `${Math.floor(s / 3600)}시간` : `${Math.floor(s / 86400)}일`;

function title(n) {
  return n.title ?? names[n.kind] ?? n.kind;
}

function inspect() {
  const {chosen} = view, all = data[mode], n = all.nodes[chosen];
  const collapsed = mode === "overview" && !n;
  if (detail.hidden !== collapsed) {
    detail.hidden = collapsed;
    if (mode === "overview" && view.zoom && !view.manual) fit();
  }
  detail.replaceChildren();
  for (const p of nodes) p.el.setAttribute("aria-pressed", p.id === chosen);
  const rack = nodes.find(p => p.id === chosen && p.hooks != null);
  if (rack) {
    add(detail, "p", "후크 " + rack.hooks + "개");
    highlight();
    return;
  }
  if (n) {
    const head = add(detail, "h2", title(n));
    head.style.setProperty("--color", colors[n.kind] ?? "#b4cabd");
    add(detail, "small", (names[n.kind] ?? n.kind) + (n.count == null ? "" : ` (${n.kind}) · ${n.count}개`));
    const aliases = mode !== "knowledge" ? [] : all.links.filter(e => e.rel === "REFERS_TO" && e.dst === chosen);
    if (aliases.length) add(detail, "p", "이렇게 불러도 됩니다: " +
      aliases.map(e => title(all.nodes[e.src])).join(", "));
    properties(n);
    const related = all.links.filter(e => (e.src === chosen || e.dst === chosen) && all.nodes[e.src] && all.nodes[e.dst]);
    if (mode === "now" && n.kind === "Tool") {
      const pairs = new Map();
      for (const e of related.filter(e => e.rel === "CAN_HANG_ON")) {
        const key = e.props.pair ?? e.dst;
        if (!pairs.has(key)) pairs.set(key, []);
        pairs.get(key).push(all.nodes[e.dst].props.no);
      }
      if (pairs.size) add(detail, "p", "걸 수 있는 후크 · " +
        [...pairs.values()].map(group => group.join(" + ")+"번").join(", "));
    }
    const shown = mode === "now" && n.kind === "Tool" ? related.filter(e => e.rel !== "CAN_HANG_ON") : related;      // 걸 수 있는 후크는 위에 모아 적었다
    add(detail, "h3", "이어진 관계 " + shown.length + (mode === "structure" ? "종" : "개"));
    for (const e of shown) {
      const other = e.src === chosen ? e.dst : e.src;
      const row = add(detail, "button", null, "row");
      add(row, "span", (e.src === chosen ? "→ " : "← ") + (names[e.rel] ?? e.rel));
      add(row, "b", title(all.nodes[other]));
      if (e.count != null) add(row, "small", `${e.rel} · ${e.count}개`);
      row.onclick = () => {
        const hidden = (mode === "overview" || all.nodes[other].kind !== "Alias") && view.off.delete(all.nodes[other].kind);
        view.chosen = other;
        if (hidden) draw(true);
        else inspect();
        detail.scrollTop = 0;
      };
      properties(e);
    }
    original({id: chosen, ...n, relations: related});
  } else add(detail, "p", "항목을 누르면 속성과 관계를 볼 수 있어요.");
  highlight();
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
  const id = n?.id ?? view.chosen;
  const near = new Set([id]), jobs = new Set();
  const links = data[mode].links;
  if (mode === "knowledge") {
    for (const e of links)
      if (e.dst === id && data.knowledge.nodes[e.src]?.kind === "Job") jobs.add(e.src);
  }
  for (const e of edges) {
    const lit = e.a.id === id || e.b.id === id || jobs.has(e.src);
    if (lit) near.add(e.a.id).add(e.b.id);
    if (mode === "overview") {
      e.line.classList.toggle("lit", lit);
      e.label.classList.toggle("lit", lit);
    }
    e.line.classList.toggle("dim", !!id && !lit && mode !== "now");
    e.label?.classList.toggle("dim", !!id && !lit && mode !== "now");
  }
  const choices = mode !== "now" ? [] : links.filter(e => e.rel === "CAN_HANG_ON" && e.src === view.chosen);
  for (const p of nodes) {
    p.el.classList.toggle("dim", !!id && !near.has(p.id) && mode !== "now");
    if (!p.badge) continue;
    const options = choices.filter(e => e.dst === p.id);
    p.el.classList.toggle("possible", !!options.length);
    const partners = choices.filter(e => e.dst !== p.id && e.props.pair &&
      options.some(o => o.props.pair === e.props.pair));
    p.badge.textContent = partners.map(e => "+" + data.now.nodes[e.dst].props.no).join(" ");
  }
}

function circle(n) {
  const el = n.el = add(world, "g", null, "node");
  el.setAttribute("role", "button");
  el.setAttribute("tabindex", "0");
  el.style.setProperty("--color", colors[n.kind] ?? "#b4cabd");
  add(el, "title", title(n) + " · " + (names[n.kind] ?? n.kind));
  add(el, "circle").setAttribute("r", n.r);
  if (mode === "now" && n.kind === "Hook") {
    el.classList.toggle("empty", n.empty);
    el.classList.toggle("unchecked", n.unchecked);
    n.badge = add(el, "text", "", "badge");
    n.badge.setAttribute("y", -43);
  }
  const lines = mode === "overview" && n.kind === "Job" ? title(n).replace(" ", "\n").split("\n") :
    n.badge ? [n.props.no + "번", "후크"] : n.count != null ? [title(n), n.count + "개"] :
    title(n).match(/.{1,4}(?: |$)|.{1,4}/gu) ?? [""];
  if (n.order) lines.push(n.order);
  if (n.missing) add(el, "text", "위치 모름", "missing").setAttribute("y", 50);
  if (n.home) {
    const mark = add(el, "text", "✓", "badge");
    mark.setAttribute("x", 28);
    mark.setAttribute("y", -28);
  }
  const wide = mode === "overview" || mode === "now" && lines.length === 1;
  const width = Math.max(lines.length * 1.2, ...lines.map(s => s.trim().length));
  const size = Math.min(mode === "overview" ? 21 : 18, n.r * (wide ? 1.65 : 1.42) / width);
  lines.forEach((s, i) => {
    const t = add(el, "text", s.trim());
    t.setAttribute("y", (i - (lines.length - 1) / 2) * size * 1.2);
    t.style.fontSize = size + "px";
  });
  el.onpointerenter = () => { if (!view.chosen) highlight(n); };
  el.onpointerleave = () => highlight();
  el.onfocus = () => highlight(n);
  const mine = view;
  el.onblur = () => { if (view === mine) highlight(); };      // 다른 탭을 그리며 지울 때도 불린다
  el.onkeydown = event => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      select(n);
    }
  };
}

function select(n) {
  view.chosen = n?.id;
  inspect();
  detail.scrollTop = 0;
}

// 선을 따라 이름을 놓고, 다른 이름이나 원에 닿으면 조금 비켜 쓴다.
function along(points, text, occupied) {
  const a = points[0], b = points.at(-1);
  const d = Math.hypot(b.x-a.x, b.y-a.y) || 1;
  const u = (b.x-a.x)/d, v = (b.y-a.y)/d;
  const angle = (Math.atan2(v,u)*180/Math.PI+450)%180-90;
  const size = Math.max(10, Math.min(14, (d-10)/text.length));
  const half = size*text.length/2;
  const w = Math.abs(u)*half + Math.abs(v)*9, h = Math.abs(v)*half + Math.abs(u)*9;
  const mid = {x:(a.x+b.x)/2, y:(a.y+b.y)/2};
  if (points.length > 2) {
    const bend = points[Math.floor(points.length/2)];
    mid.x += (bend.x-mid.x)*.8;
    mid.y += (bend.y-mid.y)*.8;
  }
  for (const offset of [0, -12, 12]) {
    const delta = Math.min(d*.18, Math.max(0, d/2-half-6));
    for (const shift of [0, -delta, delta]) {
      const x = mid.x + u*shift - v*offset, y = mid.y + v*shift + u*offset;
      if (occupied.every(p => Math.abs(p.x-x) >= p.w+w || Math.abs(p.y-y) >= p.h+h)) {
        occupied.push({x, y, w, h});
        return {x, y, angle, size};
      }
    }
  }
  occupied.push({...mid, w, h});
  return {...mid, angle, size};
}

function paint(moved) {
  boxes = nodes.map(n => ({x: n.x, y: n.y, w: n.r + 6, h: n.r + 6}));
  for (const n of nodes) n.el.setAttribute("transform", `translate(${n.x} ${n.y})`);
  for (const z of zones) boxes.push({x: z.x + (z.w||0)/2, y: z.y + (z.h||0)/2, w: z.w/2||32, h: z.h/2||16});
  const occupied = mode === "overview" ? [] : boxes.slice(0, nodes.length);
  for (const z of zones) occupied.push({x: z.w ? z.x + z.w/2 : z.x, y: z.y + (z.w ? 22 : 0), w: 54, h: 16});
  for (const e of edges) {
    // 지금 상태는 두 줄 사이의 곡선도 다시 확인한다.
    if (!moved || mode === "now" || e.a === moved || e.b === moved ||
        e.points.some((p, i) => i && !clearOf(moved, e.points[i - 1], p))) {
      e.points = route(e, nodes, mode);
      e.line.setAttribute("d", pathData(e, nodes, mode));
    }
    const points = e.points;
    for (const {x, y} of points) boxes.push({x, y, w: 4, h: 4});
    if (e.label && points.length) {
      const line = e.offset != null && points.length === 4 ? points.slice(1, 3) : points;
      if (mode === "overview") {
        const {x, y, angle, size} = along(line, e.text, occupied);
        e.label.style.fontSize = size+"px";
        e.label.setAttribute("transform", `translate(${x} ${y}) rotate(${angle})`);
        continue;
      }
      const {x, y} = labelPosition(line, e.width, occupied);
      boxes.push(occupied.at(-1));
      e.label.setAttribute("transform", `translate(${x} ${y})`);
    }
  }
}

function transform() {
  world.setAttribute("transform", `translate(${view.x} ${view.y}) scale(${view.zoom})`);
}

function fit(whole = false) {
  if (!boxes?.length || !graph.clientWidth) return;
  view.manual = false;
  const left = Math.min(...boxes.map(p => p.x - p.w)), top = Math.min(...boxes.map(p => p.y - p.h));
  const w = Math.max(...boxes.map(p => p.x + p.w)) - left, h = Math.max(...boxes.map(p => p.y + p.h)) - top;
  view.zoom = Math.max(.05, Math.min(1.45, (graph.clientWidth - 36) / w, (graph.clientHeight - 72) / h));
  view.x = (graph.clientWidth - w * view.zoom) / 2 - left * view.zoom;
  view.y = (graph.clientHeight - h * view.zoom) / 2 - top * view.zoom - 16;
  const mobile = matchMedia("(max-width: 760px)").matches;
  const least = mode === "overview" ? 0 : mode === "knowledge" ? .85 : .55;       // 이보다 작으면 글자를 읽기 어렵다
  if (!whole && (mobile || view.zoom < least)) {
    view.zoom = Math.max(view.zoom, mobile ? (mode === "now" ? 1 : .92) : least);
    const tool = mode === "structure" && nodes.find(n => n.kind === "Tool");
    view.x = graph.clientWidth/2 - (tool ? tool.x : left + w/2)*view.zoom;
    view.y = 12 - top*view.zoom;
  }
  transform();
}

function zone(z) {
  const el = add(world, "g", null, "zone");
  if (z.w) {
    const rect = add(el, "rect");
    for (const [key, val] of Object.entries({x: z.x, y: z.y, width: z.w, height: z.h, rx: 24}))
      rect.setAttribute(key, val);
    if (z.kind) rect.style.fill = "#f3edff";
  }
  const text = add(el, "text", z.text);
  text.setAttribute("transform",`translate(${z.x+(z.w||0)/2} ${z.y+(z.w ? 22 : 0)})`);
  if (z.id) {
    text.setAttribute("role", "button");
    text.setAttribute("tabindex", "0");
    text.onclick = () => select(z);
    text.onkeydown = e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(z); }
    };
  }
}

function draw(refit = false) {
  if (frame) { cancelAnimationFrame(frame); frame = null; }
  const focused = nodes?.find(n => n.el === document.activeElement)?.id;
  $("#table").hidden = mode !== "tools";
  $("main").hidden = mode === "tools";
  for (const tab of $("nav").children) tab.setAttribute("aria-pressed", tab.id === mode);
  if (mode === "tools") return table();
  const all = data[mode];
  view = views[mode] ??= {off: initialOff(mode), pins: new Map()};
  graph.classList.toggle("overview", mode === "overview");
  detail.hidden = mode === "overview" && !view.chosen;
  const filters = $("#filters"), counts = new Map();
  filters.replaceChildren();
  world.replaceChildren();
  $("#legend").hidden = mode !== "now";
  for (const n of Object.values(all.nodes)) counts.set(n.kind, (counts.get(n.kind) ?? 0) + (n.count ?? 1));
  if (mode === "now" && !counts.has("Rack")) counts.set("Rack", 1);
  if (mode === "overview") counts.set("CAN_HANG_ON", all.links.filter(e => e.rel === "CAN_HANG_ON").length);
  for (const [kind, count] of counts) {
    const button = add(filters, "button", (names[kind] ?? kind) + " " + count);
    button.style.setProperty("--color", colors[kind] ?? "#b4cabd");
    button.setAttribute("aria-pressed", !view.off.has(kind));
    button.onclick = () => {
      if (!view.off.delete(kind)) view.off.add(kind);
      if (view.off.has(all.nodes[view.chosen]?.kind)) view.chosen = null;
      draw(true);
      [...filters.children][[...counts.keys()].indexOf(kind)].focus();
    };
  }
  const narrow = matchMedia("(max-width: 760px)").matches;
  const pins = mode === "overview" && !refit && view.last ?
    new Map([...view.last].map(([id,{x,y}]) => [id,{x,y}])) : view.pins;
  ({nodes, edges, zones} = layout(mode, all, view.off, pins, narrow));
  for (const z of zones) zone(z);
  for (const e of edges) e.line = add(world, "path", null, "edge" + (mode === "now" ? " " + e.rel : ""));
  for (const e of edges) if (e.text) {
    e.label = add(world, "text", e.text, "label");
    if (mode !== "overview") e.width = e.label.getComputedTextLength();
  }
  if (!all.nodes[view.chosen] && !nodes.some(n => n.id === view.chosen)) view.chosen = null;
  for (const n of nodes) circle(n);
  paint();
  $("#empty").hidden = !!nodes.length;
  if (!view.zoom || refit) fit();
  else transform();
  for (const n of nodes) {
    const old = view.last?.get(n.id);
    if (old && old.location !== n.location) {
      view.pins.delete(n.id);
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
        n.el.animate([old, n].map(p => ({transform:`translate(${p.x}px, ${p.y}px)`})),
                     {duration: 460, easing: "ease-out"});
    }
  }
  view.last = new Map(nodes.map(n => [n.id, n]));
  nodes.find(n => n.id === focused)?.el.focus({preventScroll: true});
  inspect();
}

// 끈 거리의 일부만 이웃에 전하고, 남은 거리가 작아지면 다음 프레임을 잡지 않는다.
let frame;
function follow(target) {
  let dx = 0, dy = 0;
  const neighbors = new Set();
  for (const {a, b} of edges) {
    if (a === target) neighbors.add(b);
    if (b === target) neighbors.add(a);
  }
  function step() {
    const x = dx*.28, y = dy*.28;
    for (const n of neighbors) {
      n.x += x; n.y += y;
      if (overlaps(n, nodes)) { n.x -= x; n.y -= y; }
      view.pins.set(n.id, {x: n.x, y: n.y});
    }
    dx -= x; dy -= y;
    paint();
    if (Math.hypot(dx, dy) > .5) frame = requestAnimationFrame(step);
    else frame = null;
  }
  return (x, y) => {
    dx += x*.35; dy += y*.35;
    if (!frame) frame = requestAnimationFrame(step);
  };
}

function gestures() {
  const pointers = new Map();
  let target, moved, start, origin, pull;
  function point(e) {
    const rect = graph.getBoundingClientRect();
    return {x: e.clientX - rect.left, y: e.clientY - rect.top};
  }
  function center() {
    const [a, b = a] = pointers.values();
    return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) || 1};
  }
  function zoom(from, to, factor) {
    view.manual = true;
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
    if (e.button !== 0 || !nodes?.length || e.target.closest(".zone text[role]")) return;
    if (frame) { cancelAnimationFrame(frame); frame = null; paint(); }
    graph.setPointerCapture(e.pointerId);
    start = point(e);
    pointers.set(e.pointerId, start);
    moved = pointers.size > 1;
    target = moved ? null : nodes.find(n => n.el.contains(e.target));
    pull = target && mode === "overview" && !matchMedia("(prefers-reduced-motion: reduce)").matches ?
      follow(target) : null;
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
    view.pins.set(target.id, {x: target.x, y: target.y, location: target.location});
    if (pull) pull(target.x-x, target.y-y);
    else paint(target);
  };
  graph.onpointerup = graph.onlostpointercapture = graph.onpointercancel = e => {
    if (!pointers.delete(e.pointerId)) return;
    if (moved && target && !frame) paint();
    if (e.type === "pointerup" && !moved) select(target);
    target = null;
  };
  return pointers;
}

let active;
let timer, asking = false, read = null;
const clock = t => t.toLocaleTimeString("ko-KR");

// 읽지 못하면 마지막으로 읽은 내용을 흐리게 남긴다. 옛 내용을 지금 것처럼 보이지 않게 한다.
function failed(why) {
  document.body.classList.toggle("stale", !!data);
  $("#error").hidden = false;
  const text = data ? `${why} 아래는 ${clock(read)}에 읽은 내용이에요. 5초마다 다시 시도해요.` : `${why} 5초마다 다시 시도해요.`;
  if ($("#error").textContent !== text) $("#error").textContent = text;
  $("#stamp").textContent = data ? `DB 읽음 ${clock(read)}` : "DB를 읽지 못함";
}

async function refresh() {
  clearTimeout(timer);
  if (asking) return;                      // 앞선 요청이 끝나야 다음을 보낸다. 늦은 답이 새 내용을 덮지 않는다
  if (document.hidden) return;             // 다시 보이면 visibilitychange가 부른다
  asking = true;
  try {
    let next;
    try {
      const res = await fetch("/db/data", {cache: "no-store", signal: AbortSignal.timeout(12000)});
      if (!res.ok) throw new Error(res.status);
      next = await res.json();
    } catch (error) {
      return failed(error.name === "TimeoutError" ? "DB 응답이 12초 동안 없어요." : "화면 서버와 연결되지 않아요.");
    }
    if (next.error) return failed(next.error);
    if (active.size || frame) return;      // 그림을 끄는 동안은 화면도 읽은 시각도 그대로 둔다
    next.overview = overview(next);
    next.tools = rows(next.now, next.stand);
    const changed = JSON.stringify(data?.[mode]) !== JSON.stringify(next[mode]);
    data = next;
    read = new Date();
    if (changed || mode === "tools") {     // 표는 몇 분 전인지도 다시 적는다
      const scroll = detail.scrollTop;
      draw();
      detail.scrollTop = scroll;
    }
    document.body.classList.remove("stale");
    $("#error").hidden = true;
    $("#stamp").textContent = `DB 읽음 ${clock(read)}`;
  } catch (error) {
    console.error(error);
    failed("자료를 화면에 그리지 못했어요. 새로 고침해 보세요.");
  } finally {
    asking = false;
    timer = setTimeout(refresh, 5000);
  }
}

if (typeof document === "undefined") module.exports = {rows, overview, layout, route, pathData, labelPosition, along};
else {
  graph = $("#graph");
  world = $("#world");
  detail = $("aside");
  active = gestures();
  $("#fit").onclick = () => { view.pins.clear(); view.last = undefined; draw(); fit(true); };
  matchMedia("(max-width: 760px)").onchange = () => { if (data) draw(true); };
  window.addEventListener("resize", () => { if (mode !== "tools") fit(); });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  if (location.hash === "#dev") for (const tab of $("nav").children) tab.hidden = false;      // 개발할 때만 보는 그림
  for (const tab of $("nav").children) tab.onclick = () => {
    if (!data || mode === tab.id) return;
    if (active.size) return;               // 그림을 끄는 중에는 바꾸지 않는다
    mode = tab.id;
    draw();
    detail.scrollTop = 0;
  };
  refresh();
}
