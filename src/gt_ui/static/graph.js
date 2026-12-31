// 흐르는 그래프. 최근 몇 초의 값을 그리고, 값이 없던 때는 선을 끊는다. 마우스를 올리면 그때의 값을 보여 준다.
const nice = (v) => { const p = 10 ** Math.floor(Math.log10(v)); return [1, 2, 5, 10].find((m) => m * p >= v) * p; };

// lines: [{name, color, dash}], least: 작은 떨림이 커 보이지 않게 지키는 세로 범위, both: 0 아래도 그릴지
export function graph(box, { lines, least, both = false, digits = 1, seconds = 30 }) {
  const canvas = document.createElement("canvas"), tip = document.createElement("p"), pen = canvas.getContext("2d");
  const data = [];
  let mouse = null, last = 0;
  tip.className = "tip"; tip.hidden = true;
  box.classList.add("graph"); box.append(canvas, tip);

  function draw() {
    const w = box.clientWidth, h = box.clientHeight, scale = devicePixelRatio || 1, now = performance.now();
    if (!w || !h || document.hidden) return;
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) { canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale); }
    pen.setTransform(scale, 0, 0, scale, 0, 0);
    pen.clearRect(0, 0, w, h);
    const left = 40, right = w - 6, top = 8, bottom = h - 20;
    const most = Math.max(least, ...data.flatMap((d) => d.values.map((v) => Math.abs(v ?? 0))));
    const high = most > least ? nice(most) : least, low = both ? -high : 0;
    const x = (t) => right - (now - t) / 1000 / seconds * (right - left), y = (v) => bottom - (v - low) / (high - low) * (bottom - top);
    pen.font = "12px sans-serif"; pen.fillStyle = "#4d6b61"; pen.lineWidth = 1;
    pen.textAlign = "right"; pen.textBaseline = "middle";
    for (const v of both ? [-high, 0, high] : [0, high / 2, high]) {
      pen.strokeStyle = v === 0 ? "#93ae9f" : "#e3eae6";
      pen.beginPath(); pen.moveTo(left, y(v)); pen.lineTo(right, y(v)); pen.stroke();
      pen.fillText(String(Number(v.toFixed(2))), left - 6, y(v));
    }
    pen.textBaseline = "alphabetic"; pen.fillText("지금", right, h - 4);
    pen.textAlign = "left"; pen.fillText(`${seconds}초 전`, left, h - 4);
    pen.save(); pen.beginPath(); pen.rect(left, 0, right - left, h); pen.clip();
    pen.lineJoin = "round";
    lines.forEach((line, i) => {
      pen.strokeStyle = line.color; pen.lineWidth = line.dash ? 1.5 : 2; pen.setLineDash(line.dash ? [5, 4] : []);
      pen.beginPath();
      let before = null;
      for (const d of data) {
        const v = d.values[i];
        if (v == null) { before = null; continue; }
        if (before && d.t - before < 1500) pen.lineTo(x(d.t), y(v)); else pen.moveTo(x(d.t), y(v));
        before = d.t;
      }
      pen.stroke();
    });
    pen.setLineDash([]);
    const at = mouse !== null && data.length ? data.reduce((a, b) => Math.abs(x(b.t) - mouse) < Math.abs(x(a.t) - mouse) ? b : a) : null;
    tip.hidden = !at || Math.abs(x(at.t) - mouse) > 20;
    if (!tip.hidden) {
      pen.strokeStyle = "#17332c"; pen.lineWidth = 1;
      pen.beginPath(); pen.moveTo(x(at.t), top); pen.lineTo(x(at.t), bottom); pen.stroke();
      tip.textContent = `${((now - at.t) / 1000).toFixed(1)}초 전  ` + lines.map((l, i) => `${l.name} ${at.values[i] == null ? "-" : at.values[i].toFixed(digits)}`).join("  ");
      tip.style.left = `${Math.max(0, Math.min(w - tip.offsetWidth, x(at.t) + 8))}px`;
    }
    pen.restore();
  }
  box.onpointermove = (event) => { mouse = event.clientX - box.getBoundingClientRect().left; draw(); };
  box.onpointerleave = () => { mouse = null; draw(); };
  new ResizeObserver(draw).observe(box);
  setInterval(() => { if (performance.now() - last > 300) draw(); }, 300);       // 값이 끊겨도 시간은 흐른다

  return {
    add(values) {
      last = performance.now();
      data.push({ t: last, values });
      while (data.length && last - data[0].t > (seconds + 1) * 1000) data.shift();
      draw();
    },
    // 최근 몇 초에 받은 값
    recent(i, span = seconds) { const from = performance.now() - span * 1000; return data.filter((d) => d.t >= from && d.values[i] != null).map((d) => d.values[i]); },
  };
}

// 마이크 그래프. 소리가 점선을 넘으면 말소리로 듣는다. 점선은 주변 소음에 맞춰 오르내린다.
export function microphone(box, note) {
  const chart = graph(box, { least: 200, digits: 0, lines: [{ name: "소리", color: "#257de0" }, { name: "말소리 기준", color: "#17332c", dash: true }] });
  return (now) => {
    const on = now.mic && !now.muted && now.loud != null;
    chart.add(on ? [now.loud, now.threshold] : [null, null]);
    note.textContent = on ? `지금 ${now.loud.toFixed(0)} · 기준 ${now.threshold.toFixed(0)}` : now.cut ? "서버와 끊김" : now.muted ? "꺼 둠" : now.state === "transcribing" ? "말을 글로 옮기는 동안 쉬는 중" : now.state === "loading" ? "준비 중" : "소리 없음";
    if (on && now.score != null) note.textContent += ` · 시동어 ${now.score.toFixed(2)}/${now.need.toFixed(2)}`;
  };
}

// 외력 그래프. 흔들림은 최근 10초 표준편차가 가장 큰 축의 값이라, 가만히 있을 때 보면 노이즈 크기다.
const AXES = [{ name: "X", color: "#257de0" }, { name: "Y", color: "#f47230" }, { name: "Z", color: "#00b894" }];
export function force(box, legend, note) {
  const chart = graph(box, { lines: AXES, least: 10, both: true });
  let last = null, seen = 0;
  legend.replaceChildren(...AXES.map(({ name, color }) => {
    const item = document.createElement("li");
    item.style.setProperty("--dot", color);
    item.append(name, document.createElement("b"));
    return item;
  }));
  const spread = (list) => { const m = list.reduce((a, b) => a + b, 0) / list.length; return Math.sqrt(list.reduce((a, b) => a + (b - m) ** 2, 0) / list.length); };
  return ({ push, push_no }, mode) => {
    if (push && push_no === last) return;                // 화면은 더 자주 받으므로 새 값만 그린다
    if (!push && performance.now() - seen < 300) return;
    last = push_no; seen = performance.now();
    chart.add(push || [null, null, null]);
    [...legend.querySelectorAll("b")].forEach((cell, i) => { cell.textContent = push ? push[i].toFixed(1) : "-"; });
    if (!push) { note.textContent = mode === "cut" ? "서버와 끊김" : mode === "remote" ? "안 옴 · 로봇 PC의 드라이버와 lan_bridge를 확인하세요" : "로봇에서 받지 못함"; return; }
    const past = AXES.map((_, i) => chart.recent(i, 10)), sizes = past[0].map((_, k) => Math.hypot(...past.map((p) => p[k])));
    note.textContent = `${mode === "fake" ? "가짜 · " : ""}크기 ${Math.hypot(...push).toFixed(1)} · 최대 ${Math.max(...sizes).toFixed(1)} · 흔들림 ±${Math.max(...past.map(spread)).toFixed(2)}`;
  };
}
