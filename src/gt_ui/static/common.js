// 서버와의 연결. 끊기면 스스로 다시 잇고, 끊긴 동안에는 화면에 알린다.
export const $ = (id) => document.getElementById(id);

let timer;
export function notice(text, bad = false) {
  const box = $("notice");
  box.textContent = text;
  box.className = bad ? "notice bad" : "notice";
  box.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => { box.hidden = true; }, bad ? 6000 : 2500);
}

export function connect(path, { state, voice = () => {}, done = () => {}, refused = () => {}, closed = () => {} }) {
  let socket;
  let heard = 0;
  const open = () => {
    socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`);
    const mine = socket;
    heard = Date.now();
    socket.onmessage = (event) => {
      heard = Date.now();
      $("lost").hidden = true;
      const data = JSON.parse(event.data);
      if (data.type === "state") state(data);
      else if (data.type === "voice") voice({ ...data, state: data.ear });
      else if (data.type === "done") done(data);
      else { notice(data.text, true); refused(data); }
    };
    socket.onclose = () => {
      if (mine !== socket) return;
      $("lost").hidden = false;
      closed();
      setTimeout(open, 1000);
    };
  };
  open();
  setInterval(() => {                       // 선이 빠지면 닫혔다는 알림이 늦으므로 직접 본다
    if (socket.readyState === 1 && Date.now() - heard > 3000) { $("lost").hidden = false; closed(); socket.close(); }
  }, 500);
  return (message) => {
    if (socket.readyState !== 1) {
      if (message.type !== "beat" && message.type !== "release") {
        notice(message.type === "stop" ? "연결이 끊겨 정지를 보내지 못했습니다. 비상정지 버튼을 누르세요." : "서버와 연결이 끊겨 보내지 못했습니다.", true);
      }
      return false;
    }
    socket.send(JSON.stringify(message));
    return true;
  };
}

// 카메라는 화면이 보일 때만 받는다.
export function camera(image, empty, path = "/camera", wanted = () => true) {
  let on = false;
  return (ready) => {
    const want = wanted() && !document.hidden && !["three", "racked"].some((name) => $("view").classList.contains(name));
    if (want !== on) {
      on = want;
      if (on) image.src = `${path}?${Date.now()}`; else image.removeAttribute("src");
    }
    image.hidden = !ready;
    empty.hidden = ready;
  };
}

export const quote = (text) => `\u201c${text}\u201d`;

// 마이크가 지금 무엇을 하는지: [큰 글, 설명]
export function ear_text(now) {
  if (now.state === "loading") return ["마이크를 준비하고 있어요", "잠시만 기다려 주세요."];
  if (!now.mic) return ["글로 써 주세요", now.note];
  if (now.note && now.state === "waiting" && !now.muted) return ["소리가 들어오지 않아요", now.note];
  if (now.muted) return ["마이크를 껐어요", "글로 쓰거나 마이크를 다시 켜세요."];
  if (now.state === "listening") return ["듣고 있어요", `${quote("망치 줘")}, ${quote("자 좀 잡아줘")}처럼 말하세요.`];
  if (now.state === "transcribing") return ["들은 말을 옮기고 있어요", "잠시만 기다려 주세요."];
  if (now.wake === false) return ["시동어를 꺼 뒀어요", "바로 말하기를 누른 뒤에 말하면 들어요."];
  if (now.phrase) return [`${quote(now.phrase)}${(now.phrase.charCodeAt(now.phrase.length - 1) - 0xac00) % 28 ? "이라고" : "라고"} 불러 주세요`, "삐 소리가 나면 말하세요."];
  return ["바로 말하기를 누르세요", "누른 뒤에 말하면 들어요."];
}
