// 인식한 공구를 카메라 화면 위에 그린다. 화면이 실제로 놓인 자리를 재서 맞추므로 크기가 바뀌어도 어긋나지 않는다.
const FRESH = 1000, GONE = 3000, SURE = 0.5;          // gt_ui/seen.py와 같은 값
const make = (name) => document.createElementNS("http://www.w3.org/2000/svg", name);

export function overlay(image) {
  const box = document.createElement("div"), lines = make("svg"), note = document.createElement("small");
  box.className = "seen"; box.hidden = true;
  box.setAttribute("aria-hidden", "true");
  lines.setAttribute("preserveAspectRatio", "none");
  note.textContent = "연습용 인식 결과";
  box.append(lines, note);
  image.after(box);
  let tags = [], drawn = "", size = [1, 1], tools = 0, since = 0, timer;

  function draw(seen) {
    size = seen.size;
    lines.setAttribute("viewBox", `0 0 ${size[0]} ${size[1]}`);
    for (const { tag } of tags) tag.remove();
    lines.replaceChildren();
    tags = seen.tools.map(({ label, conf, box: [x0, y0, x1, y1], outline }) => {
      const corners = (outline || [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).join(" ");
      for (const kind of ["edge", "line"]) {           // 밝은 곳에서도 보이게 어두운 선을 밑에 깐다
        const shape = make("polygon");
        shape.setAttribute("points", corners);
        shape.setAttribute("class", conf < SURE ? `${kind} weak` : kind);
        lines.append(shape);
      }
      const tag = document.createElement("span");
      tag.textContent = conf < SURE ? `${label}?` : label;
      box.append(tag);
      return { tag, x: x0, y: y0 };
    });
  }

  function place() {
    if (box.hidden) return;
    const w = image.naturalWidth, h = image.naturalHeight;
    const scale = Math.min(image.clientWidth / w, image.clientHeight / h);        // object-fit: contain과 같은 계산
    const wide = w * scale, high = h * scale;
    Object.assign(box.style, { width: `${wide}px`, height: `${high}px`,
      left: `${image.offsetLeft + (image.clientWidth - wide) / 2}px`, top: `${image.offsetTop + (image.clientHeight - high) / 2}px` });
    const sizes = tags.map(({ tag }) => [tag.offsetWidth, tag.offsetHeight]);
    tags.forEach(({ tag, x, y }, i) => {               // 상자 위에 두고, 자리가 없으면 상자 안에 둔다
      const left = Math.max(0, Math.min(x / size[0] * wide, wide - sizes[i][0])), top = y / size[1] * high;
      tag.style.transform = `translate(${left}px, ${top < sizes[i][1] ? top : top - sizes[i][1]}px)`;
    });
  }

  function check() {                                   // 새 상태가 오지 않아도 오래된 것은 지운다
    clearTimeout(timer);
    const age = performance.now() - since;
    box.hidden = !tools || age >= GONE || image.hidden || !image.naturalWidth;
    box.classList.toggle("old", age >= FRESH);
    if (tools && age < GONE) timer = setTimeout(check, (age < FRESH ? FRESH : GONE) - age + 10);
    place();
  }
  new ResizeObserver(place).observe(image);

  return (seen, practice) => {
    tools = seen ? seen.tools.length : 0;
    if (seen) {
      since = performance.now() - seen.age * 1000;
      const now = JSON.stringify([seen.size, seen.tools]);
      if (now !== drawn) { drawn = now; draw(seen); }
    }
    note.hidden = !practice;
    check();
  };
}
