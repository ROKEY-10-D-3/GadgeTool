// 공구 기록 칸. DB에서 다시 읽은 자리를 앞의 것과 견줘, 바뀐 공구를 맨 위에 올리고 잠깐 노랗게 한다.
const NEW = 8, KEEP = 300;                  // 노랗게 두는 시간, 바뀐 것을 적어 두는 시간(초)
const make = (tag, text = "", look = "") => Object.assign(document.createElement(tag), { textContent: text, className: look });

// {공구: 있는 곳}. 기록이 없는 공구는 빠진다
export function spots(shelf) {
  const hooks = {}, out = {};
  for (const h of shelf.hooks || []) for (const { tool } of h.tools) (hooks[tool] ||= []).push(h.no);
  for (const { tool, place } of shelf.lying || []) out[tool] = place;
  for (const [tool, nos] of Object.entries(hooks)) out[tool] = `${nos.sort((a, b) => a - b).join("·")}번 후크`;
  return out;
}

export function changes(old, now) {
  return [...new Set([...Object.keys(old), ...Object.keys(now)])].filter((t) => old[t] !== now[t]);
}

const ago = (s) => s < 10 ? "방금" : s < 60 ? `${Math.floor(s)}초 전` : `${Math.floor(s / 60)}분 전`;

export function records(list, when) {
  let old = null, drawn = "";
  const moved = new Map();                  // {공구: [앞의 자리, 바뀐 시각]}
  return (shelf, age, names, able) => {
    const now = performance.now() / 1000;
    list.parentElement.classList.toggle("old", !shelf.ok || age > 12);
    when.textContent = shelf.ok ? age > 12 ? `${age}초 전에 읽은 값` : "DB에서 1초마다 확인" : "DB를 읽지 못함";
    if (shelf.ok) {
      const spot = spots(shelf);
      if (old) for (const tool of changes(old, spot)) moved.set(tool, [old[tool], now]);
      old = spot;
    }
    const tools = Object.keys(names).filter((t) => able.includes(t) || old?.[t] || moved.has(t));
    for (const [tool, [, at]] of moved) if (now - at > KEEP) moved.delete(tool);
    const time = (t) => moved.get(t)?.[1] ?? 0;
    const rows = tools.sort((a, b) => time(b) - time(a) || !old?.[a] - !old?.[b]).map((tool) => {
      const [from, at] = moved.get(tool) || [], age = now - at;
      return { name: names[tool], spot: old?.[tool] || "기록 없음", none: !old?.[tool], from: at && (from || "기록 없음"), ago: at && ago(age), fresh: at && age < NEW };
    });
    const key = JSON.stringify([shelf.ok, shelf.note, rows]);
    if (key === drawn) return;
    drawn = key;
    list.replaceChildren(...(shelf.ok ? [] : [make("p", shelf.note)]), ...(old ? rows : []).map((r) => {
      const row = make("li", "", r.fresh ? "new" : r.none ? "none" : ""), spot = make("span");
      if (r.from) spot.append(make("s", `${r.from} → `));
      spot.append(r.spot);
      row.append(make("b", r.name), spot, make("time", r.ago || ""));
      return row;
    }));
  };
}
