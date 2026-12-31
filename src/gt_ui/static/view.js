// 카메라와 3D를 바꿔 보는 화면. 3D는 볼 때만 서버에서 받는다. beside면 로봇 카메라를 그대로 두고 3D를 처음부터 연다(개발 화면).
import { $ } from "./common.js";

const POINT = `#version 300 es
in vec3 p; in vec4 c; uniform mat4 m; uniform float s; uniform bool only; out vec3 v;
void main() { gl_Position = only && c.a > 0. ? vec4(2., 2., 2., 1.) : m * vec4(p, 1.);   // 빈칸에 표시가 있으면 물건이 아닌 점
  gl_PointSize = clamp(s / gl_Position.w, 1., 9.); v = c.bgr; }`;
const PLAIN = `#version 300 es
precision mediump float; in vec3 v; out vec4 o; uniform bool dots;
void main() { if (dots && distance(gl_PointCoord, vec2(.5)) > .5) discard; o = vec4(v, 1.); }`;
// 로봇을 감싸는 공. 네모 점을 둥글게 깎고 깊이도 공처럼 넣는다.
const BALL = `#version 300 es
in vec3 p; in vec2 k; uniform mat4 m; uniform float s; out float r; out float w; flat out float kind;
void main() { gl_Position = m * vec4(p, 1.); w = gl_Position.w; r = k.x; kind = k.y; gl_PointSize = max(s * k.x / w, k.y > 1.5 ? 4. : 1.); }`;
const ROUND = `#version 300 es
precision highp float; in float r; in float w; flat in float kind; out vec4 o; uniform vec2 z; uniform float a;
void main() {
  vec2 d = gl_PointCoord * 2. - 1.; float q = dot(d, d); if (q > 1.) discard;
  float h = sqrt(1. - q), e = w - r * h;
  gl_FragDepth = clamp((z.x + z.y / e) * .5 + .5, 0., 1.);
  float light = .45 + .55 * max(0., dot(vec3(d.x, -d.y, h), normalize(vec3(-.4, .7, .6))));
  o = vec4((kind > 3.5 ? vec3(.98, .93, .82) : kind > 2.5 ? vec3(.45, .85, .4) : kind > 1.5 ? vec3(1., .45, .2) : kind > .5 ? vec3(.96, .74, .12) : vec3(.93, .95, .94)) * light, a);
}`;
// 로봇의 실제 겉모양. 부분마다 자리(u)를 곱한다.
const SHELL = `#version 300 es
in vec3 p; in vec3 c; in float part; in vec3 n; uniform mat4 m; uniform mat4 u[13]; out vec3 at; out vec3 side; flat out vec3 v;
void main() { mat4 t = u[int(part + .5)]; vec4 q = t * vec4(p, 1.); at = q.xyz; side = mat3(t) * n; v = c; gl_Position = m * q; }`;
const FACE = `#version 300 es
precision highp float; in vec3 at; in vec3 side; flat in vec3 v; out vec4 o; uniform vec3 eye;
void main() {
  vec3 n = normalize(side), e = normalize(eye - at); if (dot(n, e) < 0.) n = -n;
  float light = .38 + .5 * max(0., dot(n, normalize(vec3(-.3, .5, .8)))) + .2 * max(0., dot(n, e));
  o = vec4(v * light, 1.);
}`;
const NEAR = 0.02, FAR = 20, FOCUS = 1.6;
const START = { yaw: 0.95, pitch: 0.62, far: 1.3, at: [0.38, -0.1, 0.2] };
const VIEWS = { home: {}, top: { yaw: -Math.PI, pitch: 1.55 }, side: { yaw: Math.PI / 2, pitch: 0.12 },
  rack: { yaw: 1.15, pitch: 0.3, far: 0.32, at: [0.48, -0.43, 0.45] },
  cup: { yaw: 1.9, pitch: 0.7, far: 0.45 } };           // 보는 곳은 서버가 준 꽂이 자리

const sub = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const n = Math.hypot(...a); return a.map((x) => x / n); };

export function visible(groups) {
  return Object.values(groups).filter((group) => !group.off).flatMap((group) => group.parts);
}

// 그릴 때와 같은 지름으로 겹치는 점을 찾는다. 빈 곳을 누르면 가까운 점까지 허용한다.
const diameter = (w, h) => Math.min(w, h) * FOCUS * 0.0023;
export function pick(parts, data, m, width, height, x, y, scale = 1) {
  const size = diameter(width, height) * scale;
  let best = 10, depth = FAR, found;
  for (const part of parts) {
    for (let i = part.start * 4; i < (part.start + part.count) * 4; i += 4) {
      const a = data[i], b = data[i + 1], c = data[i + 2];
      const w = m[3]*a + m[7]*b + m[11]*c + m[15];
      if (w < NEAR || w > FAR) continue;
      const dx = (1 + (m[0]*a + m[4]*b + m[8]*c + m[12]) / w) * width / 2 - x;
      const dy = (1 - (m[1]*a + m[5]*b + m[9]*c + m[13]) / w) * height / 2 - y;
      const squared = dx*dx + dy*dy;
      if (squared > 225) continue;
      const radius = Math.min(9, Math.max(1, size / w)) / (2 * scale);
      const d = Math.max(0, Math.sqrt(squared) - radius);
      if (d < best || (d === best && w < depth)) { best = d; depth = w; found = part; }
    }
  }
  return found;
}

function scene(canvas) {
  const g = canvas.getContext("webgl2", { antialias: true });
  if (!g) return null;
  const program = (a, b) => {
    const made = g.createProgram();
    for (const [type, text] of [[g.VERTEX_SHADER, a], [g.FRAGMENT_SHADER, b]]) {
      const shader = g.createShader(type);
      g.shaderSource(shader, text); g.compileShader(shader); g.attachShader(made, shader);
    }
    g.linkProgram(made);
    if (!g.getProgramParameter(made, g.LINK_STATUS)) throw new Error(g.getProgramInfoLog(made));
    return made;
  };
  const points = program(POINT, PLAIN), round = program(BALL, ROUND), face = program(SHELL, FACE);
  // 물체 하나: 버퍼와 값의 배치. fields = [이름, 개수, 형, 시작 위치]
  const thing = (prog, stride, fields) => {
    const array = g.createVertexArray(), buffer = g.createBuffer();
    g.bindVertexArray(array); g.bindBuffer(g.ARRAY_BUFFER, buffer);
    for (const [name, size, type, offset] of fields) {
      const place = g.getAttribLocation(prog, name);
      if (place < 0) continue;
      g.enableVertexAttribArray(place);
      g.vertexAttribPointer(place, size, type === "part" ? g.UNSIGNED_BYTE : type, type === g.UNSIGNED_BYTE, stride, offset);
    }
    const self = { count: 0, array, fill(data) {
      g.bindBuffer(g.ARRAY_BUFFER, buffer); g.bufferData(g.ARRAY_BUFFER, data, g.DYNAMIC_DRAW);
      self.count = data.byteLength / stride; ask();
    } };
    return self;
  };
  const cloud = [["p", 3, g.FLOAT, 0], ["c", 4, g.UNSIGNED_BYTE, 12]];
  let waiting = false;
  const look = structuredClone(START);
  let X = [1, 0, 0], Y = [0, 1, 0];
  const map = thing(points, 16, cloud), live = thing(points, 16, cloud), grid = thing(points, 16, cloud);
  const split = thing(points, 16, cloud);
  let shown = [], data, matrix;
  const ball = [["p", 3, g.FLOAT, 0], ["k", 2, g.FLOAT, 12]];
  const robot = thing(round, 20, ball), growing = thing(points, 16, cloud);
  const mesh = () => thing(face, 20, [["p", 3, g.FLOAT, 0], ["c", 3, g.UNSIGNED_BYTE, 12], ["part", 1, "part", 15], ["n", 3, g.BYTE, 16]]);
  const shell = mesh(), hooks = mesh(), clean = mesh();
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  let mode = "clean";
  let bones = null, bubbles = false;
  let tags = [], cup = null;

  function ask() { if (!waiting) { waiting = true; requestAnimationFrame(draw); } }
  function draw() {
    waiting = false;
    const scale = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(canvas.clientWidth * scale), h = Math.round(canvas.clientHeight * scale);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    g.viewport(0, 0, w, h); g.enable(g.DEPTH_TEST);
    g.clearColor(0.09, 0.2, 0.173, 1); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
    const { yaw, pitch, far, at } = look;
    const eye = [at[0] + far * Math.cos(pitch) * Math.cos(yaw), at[1] + far * Math.cos(pitch) * Math.sin(yaw), at[2] + far * Math.sin(pitch)];
    const Z = unit(sub(eye, at)); X = unit(cross([0, 0, 1], Z)); Y = cross(Z, X);
    const f = w < h ? FOCUS * w / h : FOCUS;
    const k = (FAR + NEAR) / (NEAR - FAR), q = 2 * FAR * NEAR / (NEAR - FAR), t = [-dot(X, eye), -dot(Y, eye), -dot(Z, eye)], m = [];
    for (let i = 0; i < 3; i++) m.push(f * h / w * X[i], f * Y[i], k * Z[i], -Z[i]);
    m.push(f * h / w * t[0], f * t[1], k * t[2] + q, -t[2]);
    const use = (prog, size) => {
      g.useProgram(prog);
      g.uniformMatrix4fv(g.getUniformLocation(prog, "m"), false, m);
      g.uniform1f(g.getUniformLocation(prog, "s"), size);
    };
    const put = (what, kind, less = 0) => { if (what.count > less) { g.bindVertexArray(what.array); g.drawArrays(kind, 0, what.count - less); } };
    use(points, diameter(w, h));
    const dots = g.getUniformLocation(points, "dots");
    g.uniform1i(dots, 0);
    if (mode === "scan") put(grid, g.LINES);
    g.uniform1i(dots, 1);
    if (mode === "scan") put(map, g.POINTS);
    if (mode === "parts" && split.count) {
      matrix = m;
      g.bindVertexArray(split.array);
      for (const part of shown) g.drawArrays(g.POINTS, part.start, part.count);
    }
    const overlay = mode === "live" && (live.count || growing.count);
    if (overlay || mode === "things") {
      const only = g.getUniformLocation(points, "only");
      g.uniform1i(only, mode === "things");
      put(live, g.POINTS); put(growing, g.POINTS);
      g.uniform1i(only, 0);
    }
    use(face, 0);
    g.uniform3fv(g.getUniformLocation(face, "eye"), eye);
    g.uniformMatrix4fv(g.getUniformLocation(face, "u"), false, identity);
    if (overlay) {                                  // 면 뒤에 찍힌 점도 비쳐 보인다
      g.enable(g.BLEND); g.blendColor(0, 0, 0, .55); g.blendFunc(g.CONSTANT_ALPHA, g.ONE_MINUS_CONSTANT_ALPHA);
    }
    if (mode !== "scan" && mode !== "parts") put(clean, g.TRIANGLES);
    g.disable(g.BLEND);
    // 꽂이 상자는 후크 뒤에 붙어 온다. 스캔에 진짜 꽂이가 찍혀 있으면 상자가 가리지 않게 뺀다
    if (mode !== "parts") put(hooks, g.TRIANGLES, mode === "scan" && cup?.seen ? cup.corners : 0);
    use(round, h * f);
    g.uniform2f(g.getUniformLocation(round, "z"), -k, q);
    const real = bones && shell.count;
    g.uniform1f(g.getUniformLocation(round, "a"), 1);
    if (!real) put(robot, g.POINTS);                  // 겉모양을 모르면 공이라도 보여 준다
    if (real) {
      use(face, 0);
      g.uniformMatrix4fv(g.getUniformLocation(face, "u"), false, bones);
      put(shell, g.TRIANGLES);
      if (bubbles) {                                  // 로봇이 비쳐 보이게. 공끼리는 앞의 것만 그린다
        use(round, h * f);
        g.uniform1f(g.getUniformLocation(round, "a"), 0.38);
        g.colorMask(false, false, false, false); put(robot, g.POINTS); g.colorMask(true, true, true, true);
        g.enable(g.BLEND); g.blendFunc(g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA); g.depthFunc(g.LEQUAL);
        put(robot, g.POINTS);
        g.disable(g.BLEND); g.depthFunc(g.LESS);
      }
    }
    const placed = [], width = canvas.clientWidth, height = canvas.clientHeight;
    for (const [tag, p] of tags) {
      const [x, y, , e] = [0, 1, 2, 3].map((i) => m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i]);
      tag.hidden = mode === "parts" || e < NEAR || Math.abs(x) > e || Math.abs(y) > e;
      if (tag.hidden) continue;
      const w = tag.offsetWidth, h = tag.offsetHeight, at = (1 - y / e) * height / 2;
      const cx = (x / e + 1) * width / 2;
      let best, distance = Infinity;
      // 바로 위와 아래부터 살피고, 자리가 없으면 옆줄도 쓴다.
      for (const shift of [0, -1, 1]) {
        const left = Math.max(0, Math.min(width - w, cx - w / 2 + shift * (w + 3)));
        const near = placed.filter((r) => left < r.right + 3 && left + w + 3 > r.left);
        for (const top of [at - h - 5, at + 5, ...near.flatMap((r) => [r.top - h - 3, r.bottom + 3])]) {
          if (top < 0 || top + h > height || near.some((r) => top + h + 2 > r.top && top < r.bottom + 2)) continue;
          const d = Math.hypot(left + w / 2 - cx, top + h / 2 - at);
          if (d < distance) { best = { left, top, right: left + w, bottom: top + h }; distance = d; }
        }
      }
      if (!best) { tag.hidden = true; continue; }
      placed.push(best);
      const { left, top } = best, dx = cx - left - w / 2, dy = at - top - h / 2;
      tag.style.transform = `translate(${left}px, ${top}px)`;
      tag.style.setProperty("--angle", `${Math.atan2(-dx, dy)}rad`);
      tag.style.setProperty("--length", `${distance}px`);
      const edge = Math.min(w / (2 * Math.abs(dx)), h / (2 * Math.abs(dy)), 1);
      tag.style.setProperty("--edge", `${distance * edge}px`);
    }
  }

  function label(list) {
    for (const [tag] of tags.splice(list.length)) tag.remove();
    list.forEach(({ text, at, kind = "" }, i) => {    // 공구가 움직일 때마다 오므로 있는 이름표를 고쳐 쓴다
      if (!tags[i]) { tags[i] = [document.createElement("span"), at]; canvas.after(tags[i][0]); }
      const [tag] = tags[i], name = `tag ${kind}`.trim();
      if (tag.textContent !== text) tag.textContent = text;
      if (tag.className !== name) tag.className = name;
      tags[i][1] = at;
    });
    ask();
  }

  function floor(z) {                                 // 책상 면의 10cm 격자
    const lines = [];
    for (let i = -2; i <= 9; i++) lines.push([i / 10, -0.6, z], [i / 10, 0.5, z]);
    for (let i = -6; i <= 5; i++) lines.push([-0.2, i / 10, z], [0.9, i / 10, z]);
    const data = new DataView(new ArrayBuffer(lines.length * 16));
    lines.forEach((p, n) => { p.forEach((x, i) => data.setFloat32(n * 16 + i * 4, x, true)); data.setUint32(n * 16 + 12, 0x4d6b61, true); });
    grid.fill(data.buffer);
  }

  const fingers = new Map();
  const spread = () => { const [a, b] = [...fingers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
  const zoom = (by) => { look.far = Math.max(0.2, Math.min(6, look.far * by)); ask(); };
  const slide = (x, y) => { for (let i = 0; i < 3; i++) look.at[i] += (-X[i] * x + Y[i] * y) * look.far * 1.25 / canvas.clientHeight; };
  let tap;
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    tap = fingers.size === 1 && e.button === 0 ? e : null;
  };
  canvas.onpointercancel = (e) => { fingers.delete(e.pointerId); tap = null; };
  canvas.onpointerup = (e) => {
    fingers.delete(e.pointerId);
    if (!tap || mode !== "parts" || !split.count || !matrix) return;
    const rect = canvas.getBoundingClientRect();
    const part = pick(shown, data, matrix, rect.width, rect.height, e.clientX - rect.left, e.clientY - rect.top, canvas.width / rect.width);
    $("detail").textContent = part ? [part.name || part.title, part.size.join(" × ") + " mm", part.why,
      part.sure ? "" : "확실하지 않음"].filter(Boolean).join(" · ") : HINT;
  };
  canvas.onpointermove = (e) => {
    const old = fingers.get(e.pointerId);
    if (!old) return;
    if (tap && Math.hypot(e.clientX - tap.clientX, e.clientY - tap.clientY) > 5) tap = null;
    const x = e.clientX - old[0], y = e.clientY - old[1], before = fingers.size === 2 ? spread() : 0;
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
    if (fingers.size === 2) { slide(x / 2, y / 2); zoom(before / Math.max(spread(), 1)); }
    else if (e.buttons & 1) { look.yaw -= x * 0.006; look.pitch = Math.max(-0.2, Math.min(1.55, look.pitch + y * 0.006)); }
    else slide(x, y);
    ask();
  };
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.001)); }, { passive: false });
  canvas.onkeydown = (e) => {
    const turn = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
    if (turn) { look.yaw += turn[0]; look.pitch = Math.max(-0.2, Math.min(1.55, look.pitch + turn[1])); }
    else if (e.key === "+" || e.key === "=") zoom(0.85); else if (e.key === "-") zoom(1.18); else return;
    e.preventDefault(); ask();
  };
  new ResizeObserver(ask).observe(canvas);
  const pose = { fill(data) { bones = data.byteLength === 13 * 64 ? new Float32Array(data.slice().buffer) : null; ask(); } };
  return {
    parts: [map, live, robot, hooks, pose, clean, growing, {
      fill(bytes) { data = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4); split.fill(bytes); },
    }], shell, floor, label,
    filter(groups) { shown = visible(groups); $("detail").textContent = HINT; ask(); },
    show(name) { mode = name; ask(); },
    balls(want) { bubbles = want; ask(); },
    cup(found) { cup = found; },
    turn(name) { Object.assign(look, structuredClone({ ...START, ...VIEWS[name], ...(name === "cup" && cup?.at ? { at: cup.at } : {}) })); ask(); },
  };
}

const KEPT = "gt-balls", HINT = "점을 누르면 이름과 크기, 구분한 까닭이 나옵니다";
export function three(beside = false) {
  const box = $("view");
  let on = false, made, socket, level, now, timer;
  const maps = [...box.querySelectorAll("[data-map]")];
  const button = maps.find((b) => b.dataset.map === "parts"), kinds = $("kinds");
  let split, requested = false;
  function list(groups) {
    kinds.replaceChildren();
    for (const group of Object.values(groups)) {
      const b = document.createElement("button");
      for (const part of group.parts) part.title = group.title;
      b.textContent = group.title + " " + group.parts.length;
      b.style.setProperty("--dot", group.color);
      const missing = group.parts.filter((p) => !p.count).length;
      if (missing) b.textContent += ` (점 없음 ${missing})`;
      b.disabled = missing === group.parts.length;
      b.setAttribute("aria-pressed", !b.disabled);
      b.onclick = () => {
        group.off = !group.off;
        b.setAttribute("aria-pressed", !group.off);
        made.filter(groups);
      };
      kinds.append(b);
    }
    made.filter(groups);
  }
  let mode = "clean";
  try {
    const saved = localStorage.getItem("gt-map");
    if (maps.some((b) => b.dataset.map === saved)) mode = saved;
  } catch { /* 이번만 */ }
  function show() {
    button.hidden = button.disabled = !now?.classified;
    if (now && mode === "parts" && (button.disabled || split?.error)) mode = "clean";
    const divided = mode === "parts";
    if (divided && now && !split && !requested) { socket.send("parts"); requested = true; }
    kinds.hidden = $("detail").hidden = !divided || !split?.groups;
    for (const b of maps) b.setAttribute("aria-pressed", b.dataset.map === mode);
    made?.show(mode);
    if (!now) return;
    const source = split?.at ? `스캔 ${split.at} · 작업장 밖 점은 뺐습니다 · 지금 모습과 다를 수 있습니다` : "구분한 점을 읽는 중";
    const help = split?.error ? split.error +
      ` · python3 -m gt_control.rack.scene_parts "${now.folder}/scene_날짜_시각"` : "";
    $("source").textContent = [divided ? source : now.map[mode], now.robot ? "" : "로봇 자세를 모름",
      divided ? "" : now.hooks, divided ? "" : now.practice, help].filter(Boolean).join(", ");
  }
  for (const b of maps) b.onclick = () => {
    mode = b.dataset.map;
    if (mode === "parts") {
      split = null;
      made?.parts[7].fill(new Uint8Array());
    }
    try { localStorage.setItem("gt-map", mode); } catch { /* 이번만 */ }
    show();
  };
  const bubbles = $("see-balls");
  let round = false;
  if (bubbles) try { round = localStorage.getItem(KEPT) === "1"; } catch { /* 저장을 막은 브라우저 */ }
  const swell = () => { bubbles?.setAttribute("aria-pressed", round); made?.balls(round); };
  if (bubbles) bubbles.onclick = () => { round = !round; try { localStorage.setItem(KEPT, round ? "1" : "0"); } catch { /* 이번만 */ } swell(); };
  async function dress() {                            // 못 받으면 공으로 그린다
    try { const got = await fetch("/robot"); if (got.ok) made.shell.fill(new Uint8Array(await got.arrayBuffer())); } catch { /* 공 */ }
  }
  function open() {
    if (!on || document.hidden || socket) return;
    const mine = socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/space`);
    $("source").textContent = "3D 연결 중";
    mine.binaryType = "arraybuffer";
    mine.onclose = () => {
      if (socket !== mine) return;
      close();
      $("source").textContent = "3D 연결이 끊겨 다시 잇는 중";
      setTimeout(open, 1000);
    };
    mine.onmessage = ({ data }) => {
      if (socket !== mine) return;
      if (typeof data === "string") {
        const message = JSON.parse(data);
        if (message.split) {
          requested = false;
          split = message.split;
          if (split.groups) list(split.groups);
          show();
          return;
        }
        now = message;
        clearTimeout(timer);
        if (now.live) timer = setTimeout(mine.onclose, 4000);
        if (now.floor !== level) { level = now.floor; made.floor(level); }
        made.cup(now.cup);
        for (const b of document.querySelectorAll("[data-look=cup]")) b.hidden = !now.cup?.at;
        made.label(now.labels);
        show();
      } else made.parts[new DataView(data).getUint32(0, true)].fill(new Uint8Array(data, 4));
    };
  }
  function close() {
    clearTimeout(timer);
    const old = socket; socket = null; old?.close();
    now = null;
    split = null; requested = false; button.disabled = true;
    kinds.hidden = $("detail").hidden = true;
    kinds.replaceChildren();
    made?.label([]);
    for (const part of made?.parts || []) part.fill(new Uint8Array());
  }
  function choose(want, board = false) {
    if (want && !made) {
      made = scene($("space"));
      if (made) { show(); swell(); dress(); } else $("source").textContent = "이 브라우저는 3D를 그리지 못합니다";
    }
    on = want && !!made;
    box.classList.toggle(beside ? "solid" : "three", want);
    box.classList.toggle("racked", board);
    $("see-camera").setAttribute("aria-pressed", !want && !board);
    $("see-board")?.setAttribute("aria-pressed", board);
    $("see-space").setAttribute("aria-pressed", want);
    if (on) open(); else close();
  }
  $("see-camera").onclick = () => choose(false);
  $("see-space").onclick = () => choose(true);
  if ($("see-board")) $("see-board").onclick = () => choose(false, true);      // 관리자 화면에는 없다
  for (const button of document.querySelectorAll("[data-look]")) button.onclick = () => made?.turn(button.dataset.look);
  document.addEventListener("visibilitychange", () => (document.hidden ? close() : open()));
  if (beside) choose(true);
}
