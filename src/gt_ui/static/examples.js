/* 할 수 있는 말. 첫 화면(연결 상태 칸 안)과 음성·3D 화면(떠 있는 창)이 같은 목록을 쓴다. 눌러도 바로 보내지 않고 글 칸(#text)에만 쓴다. */
const box = document.createElement("div");
box.id = "examples"; box.className = "examples"; box.setAttribute("aria-label", "할 수 있는 말");
box.innerHTML = `
  <p>누르면 글 칸에 써 드려요. 보내기를 눌러야 시작해요.</p>
  <h2>로봇이 움직여요 <small>팔에서 떨어져 주세요</small></h2>
  <ul>
    <li><button data-put="망치 줘">망치 줘</button><span>걸이판에서 빼서 건네요. 당기면 놓아요</span></li>
    <li><button data-put="망치 3번에 걸어줘">망치 3번에 걸어줘</button><span>책상에서 집어 그 후크에 걸어요</span></li>
    <li><button data-put="망치 걸어줘">망치 걸어줘</button><span>정해 둔 자리에 걸어요</span></li>
    <li><button data-put="드라이버 꽂아줘">드라이버 꽂아줘</button><span>꽂이에 꽂아요. 쇠줄도 돼요</span></li>
    <li><button data-put="드라이버 줘">드라이버 줘</button><span>꽂이에서 뽑아 건네요</span></li>
    <li><button data-put="책상 정리해 줘">책상 정리해 줘</button><span>책상의 공구를 하나씩 모두 정리해요</span></li>
    <li><button data-put="걸이대 확인해 봐">걸이대 확인해 봐</button><span>걸이판을 직접 보고 와서 말해요</span></li>
    <li><button data-put="자 잡아줘">자 잡아줘</button><span>책상의 자를 눌러 고정해요. "놔줘"라고 하면 놓아요</span></li>
    <li><button data-put="들고 있는 자 잡아줘">들고 있는 자 잡아줘</button><span>허공에 든 자를 잡아요. 당기거나 "놔줘"라고 하면 놓아요</span></li>
    <li><button data-put="새 공구 등록해 줘">새 공구 등록해 줘</button><span>책상의 공구를 재고, 이름을 물어본 뒤 등록해요</span></li>
    <li><button data-put="너트에 맞춰 줘">너트에 맞춰 줘</button><span>너트 구멍 위로 가요. 조이지는 않아요</span></li>
  </ul>
  <h2>움직이지 않아요</h2>
  <ul>
    <li><button data-put="망치 어디 있어?">망치 어디 있어?</button><span>기록에서 찾아 말해요</span></li>
    <li><button data-put="걸이판에 뭐 걸려 있어?">걸이판에 뭐 걸려 있어?</button><span>기록에 있는 공구를 모두 말해요</span></li>
    <li><button data-put="망치 5, 6번에 걸려 있어">망치 5, 6번에 걸려 있어</button><span>손으로 옮긴 것을 기록해요</span></li>
    <li><button data-put="드라이버 꽂이에 있어">드라이버 꽂이에 있어</button><span>손으로 꽂은 것을 기록해요</span></li>
    <li><button data-put="앞으로 망치는 3번에 걸어">앞으로 망치는 3번에 걸어</button><span>공구의 자리를 정해요</span></li>
    <li><button data-put="이대로 저장해">이대로 저장해</button><span>지금 배치를 저장해요. 후크를 옮겼으면 걸이대 확인 뒤에 말하세요</span></li>
  </ul>
  <p>걸고 건네는 공구: 망치, 렌치, 검은 몽키, 파란 몽키<br>꽂고 건네는 공구: 드라이버, 쇠줄<br>"아니, 5번에 걸어"는 공구를 집기 전까지만 돼요.<br>비슷하게 말해도 돼요. 뜻을 풀어 먼저 물어보면 "응"이라고 답하세요.</p>`;
const opener = document.getElementById("see-examples"), health = document.getElementById("health");
if (health) {                                   // 첫 화면: 연결 상태와 자리를 바꿔 가며 보인다
  box.setAttribute("role", "group"); box.hidden = true;
  opener.before(box);
  opener.setAttribute("aria-expanded", "false");
  opener.onclick = () => {
    box.hidden = !box.hidden; health.hidden = !box.hidden;
    opener.textContent = box.hidden ? "할 수 있는 말" : "연결 상태 보기";
    opener.setAttribute("aria-expanded", String(!box.hidden));
  };
} else {
  box.setAttribute("role", "dialog"); box.popover = "auto";
  document.body.append(box);
  opener.popoverTargetElement = box;
}
for (const button of box.querySelectorAll("[data-put]")) button.onclick = () => {
  const text = document.getElementById("text");
  text.value = button.dataset.put;
  document.getElementById("write").classList.add("ready");
  if (!health) box.hidePopover();
  text.focus();
};
