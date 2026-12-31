"""명령 표에 없는 말에 대답한다: 그거 다시 줘, 다 썼어, 망치 말고 렌치, 못 하는 일, 어디까지 했어.
짐작한 것은 바로 하지 않고 "~할까요?"라고 물은 뒤 "응"을 듣는다. DB와 로봇은 쓰지 않는다."""

import re
from typing import NamedTuple

from gt_voice.command import distinct_name, with_labels
from gt_voice.tools import NAMES

_JOSA = '(?:을|를|은|는|이|가|도|좀|이제|로|으로|다시|또|거기|저기)*'
_DO = '(?:줘|줘요|주세요|줄래|줄래요|주라|놔|놔줘|둬|둬줘|요|봐)?'
_THAT = '(?:그거|그것|그공구|이거|이것|이공구|(?:아까|방금|금방|전에|좀전에)(?:그|준|쓴|쓰던|가져온|말한|본|건|걸어둔|갖다준)*(?:거|것|공구)?)'
_GIVE = '(?:(?:가져다|갖다|꺼내|건네|빼)?(?:줘|줘요|주세요|줄래|줄래요|주라)|가져와|가져와줘|갖고와|갖고와줘|필요해|필요한데|줄수있어)'
_AWAY = (f'(?:(?:치워|걸어|정리해|넣어|가져가|가져다놔|갖다놔|돌려놔|집어넣어){_DO}'
         f'|(?:제자리|원래자리|있던자리|있던데)(?:에|로|에다|에다가)?(?:좀)?(?:갖다|가져다|걸어|넣어)?{_DO}'
         '|(?:다|이제)*(?:썼어|썼다|썼어요)|(?:이제|더|더는|더이상)*(?:필요없어|안써|안쓸거야|안쓸래)(?:요)?)')
_PEN = f'(?:연필꽂이|꽂이|통)?(?:에|에다|에다가)?꽂아{_DO}'
GIVE_AGAIN = re.compile(f'(?:{_THAT})?{_JOSA}(?:다시|또|한번더|하나더|한개더|도로)+{_JOSA}(?:{_GIVE})?|{_THAT}{_JOSA}{_GIVE}')
PUT_AWAY = re.compile(f'(?:{_THAT})?{_JOSA}{_AWAY}')
PEN = re.compile(f'(?:{_THAT})?{_JOSA}{_PEN}')
AWAY_ONE = re.compile(f'{_JOSA}{_AWAY}')
PEN_ONE = re.compile(f'{_JOSA}{_PEN}')
# "걸어, 가져가"는 앞의 말에 이어질 때만 본다
_THEN = '(?:하고|고|구|놓고|두고|다음에|그다음|그리고|한다음|한다음에)*'
SWAP = re.compile(f'{_JOSA}(?:가져가|갖다놓|가져다놓|걸어놓|걸어두|걸|치우|넣|정리하|반납하){_THEN}@{_JOSA}{_GIVE}')
INSTEAD = re.compile(f'{_JOSA}(?:{_GIVE})?(?:말고|아니라|아니고|아니|대신|대신에){_JOSA}@{_JOSA}(?:{_GIVE})?')
NO_BUT = re.compile(f'(?:아니|아니다|아니야|아냐){_JOSA}@{_JOSA}(?:{_GIVE})?')
KEEP = re.compile(f'(?:{_THAT})?(?:아직|{_JOSA})*(?:치우|걸|주|가져오|가져가|갖고오|갖고가|정리하|건드리|손대|만지)지(?:마|마라|마세요|말아줘요?|말아주세요|말아|말라고|않아도돼)(?:또쓸거야|더쓸거야|쓰고있어|쓸거야)?'
                  f'|(?:아직|{_JOSA})*(?:쓰는중이야|쓰고있어|더쓸거야|또쓸거야)')
HAND = re.compile(r'(?:던져|손에|손으로|손위에|쥐여|쥐어)')
OTHER = re.compile(f'(?:아니|아냐)?(?:{_THAT}|{_JOSA})(?:말고|아니야|아닌데|아니고|아냐)?(?:다른|옆에|그옆에|옆에있는|딴)(?:거|것|공구)?(?:로)?(?:{_GIVE}|없어|있어)?|{_THAT}(?:말고|아니야|아닌데|아냐)')
NOT_ONE = re.compile(f'{_JOSA}(?:말고|아니야|아닌데|아냐)')
# 이름만 부르거나 쓰겠다고만 한 것. 잘못 들었을 수도 있어 바로 가지 않고 묻는다
NAME_ONLY = re.compile(f'{_JOSA}(?:하나|한개)?(?:쓸게|쓸거야|쓸래|쓸건데|써야돼|써야해|써야겠다|써야겠어|있어야돼|있어야해)?요?')
TILTED = re.compile('.*(?:삐뚤|비뚤|기울어|비스듬|한쪽만걸|덜걸|잘못걸|떨어질거같|떨어질것같).*')
SIZE = re.compile('(?:너무|좀|더|한치수|조금|제일)*(?:큰|작은|긴|짧은|커|작아|길어|짧아)(?:데|거|것|걸로|거로|요)?(?:없어|있어)?' + f'(?:{_GIVE})?')

# (알아듣는 말, 대답). 위에서부터 본다
ANSWERS = [
    (re.compile('(?:거기|여기)?(?:있어|있니|있나|들려|들리니|듣고있어|안녕|안녕하세요|하이|헬로|로키야?|로봇아?)요?'), '네, 말씀하세요.'),
    (re.compile('(?:정말|진짜|아주)?(?:고마워|고맙습니다|감사합니다|감사해|땡큐|수고했어|수고했다|수고|잘했어|좋았어)요?'), '네, 필요하면 또 불러 주세요.'),
    (re.compile('(?:너|넌|너는|네가|니가|여기서)?(?:뭐|뭘|무엇을|무슨일을?)(?:를)?(?:할수있어|할수있니|할줄알아|시킬수있어|해줄수있어)요?|(?:뭐라고|어떻게)(?:말|명령|시키|부탁|얘기)하?(?:해야돼|해야해|면돼|해|야돼)요?'
                 '|(?:도와줘|도움말|사용법)(?:알려줘)?|(?:너|넌|너는)?(?:이름이?뭐야|누구야|누구니)'),
     '공구를 가져다드리고, 다 쓰면 걸어 둬요. "망치 줘", "망치 걸어 줘", "망치 어디 있어?", "나사가 안 빠져"처럼 말해 주세요.'),
    (re.compile('.*(?:들고|받치고)(?:좀)?(?:있어|있을래|있어봐)(?:줘|줄래|주세요)?'), '물건을 들고 있는 일은 못 해요. 자를 눌러 고정하는 것은 "자 잡아 줘"라고 말해 주세요.'),
    (re.compile('.*(?:불|조명|빛)(?:을|좀)*(?:비춰|켜|밝혀).*|(?:여기|저기|이쪽)?(?:좀)?비춰(?:줘|줄래|주세요)?'), '불은 비추지 못해요. 공구가 필요하면 이름을 말해 주세요.'),
    (re.compile('(?:계속|이어서|마저|하던거)(?:계속)?(?:해|하자|해줘|해봐|진행해|움직여)?요?'), '멈춘 일은 이어서 하지 못해요. 할 일을 처음부터 다시 말해 주세요.'),
    (re.compile('(?:좀|더|조금|너무)*(?:빨리|빠르게|천천히|느리게|살살)(?:좀)?(?:해|해줘|가|움직여|움직여줘|가져와|와)?요?|너무(?:빨라|느려)'), '빠르기는 말로 바꾸지 못해요. 멈추려면 "멈춰"라고 말해 주세요.'),
    (re.compile('(?:홈|집|처음|원위치|제자리|처음자리)(?:으로|로|에)?(?:돌아)?(?:가|가줘|가라)'), '팔을 따로 옮기는 일은 말로 못 해요. 일을 마치면 스스로 처음 자세로 돌아가요.'),
    (re.compile('(?:오늘|이제|작업|일)*(?:끝|끝이야|퇴근하자|퇴근할게|마무리하자|마치자|그만하자|집에가자)'), '걸이판을 정리하려면 "정리해 줘"라고 말해 주세요.'),
]
STATUS = re.compile('(?:지금|너)*(?:어디까지(?:했어|됐어|왔어)|(?:뭐|뭘)(?:하는중|하고있|해|하는)(?:이야|어|거야)?|왜(?:안와|안가져와|안움직여|멈췄어|멈춰있어|이렇게오래걸려)|얼마나(?:걸려|남았어|더걸려)|언제(?:와|돼|끝나)|아직이야|아직멀었어|다됐어|다했니)요?')
ASK_NAME = '어떤 공구인지 이름을 말해 주세요.'


class Reply(NamedTuple):
    ask: str
    action: str = ''          # "응"이라고 하면 할 일
    tool: str = ''


def eul(name):
    return name + ('을' if (ord(name[-1]) - 0xAC00) % 28 else '를')


def agreed(text, action):
    """되물은 것에 그러라고 한 대답인지. "걸어 둘까요?"에 "줘"는 그러라는 말이 아니다."""
    whole = re.sub(r'[\W_]', '', text)
    more = {'deliver': '줘|주세요|가져다줘|갖다줘|가져와', 'return': '걸어|걸어줘|걸어놔|걸어주세요|치워줘'}.get(action, '')
    yes = '(?:응|네|넵|예|어|그래|그래요|맞아|맞아요|좋아|좋아요|오케이|부탁해|해줘|그렇게해줘|그렇게해)'
    return bool(re.fullmatch(f'{yes}+(?:{more})?' + (f'|{more}' if more else ''), whole))


def tools_in(text, aliases):
    """(공구 이름을 @로 바꾼 글, 말한 차례대로 공구 집합들). 띄어쓰기와 문장부호는 뺀다."""
    whole = re.sub(r'[\W_]', '', text)
    plain = {}
    for name, tools in with_labels(aliases).items() if aliases else ():
        plain.setdefault(re.sub(r'\s', '', name), set()).update(tools)
    found = []
    if not plain:
        return whole, found
    pattern = '|'.join(map(re.escape, sorted(plain, key=len, reverse=True)))
    rest = re.sub(pattern, lambda m: found.append(plain[m.group()]) or '@', whole)
    return rest, found


def recent(heard, aliases):
    """heard: 최근 순서로 쌓인 (글, 공구). 마지막으로 이야기한 공구 하나. 모르면 빈 문자열"""
    for text, tool in reversed(heard):
        if tool:
            return tool
        text = re.sub('스[톱탑]', '', text)
        rest, found = tools_in(text, aliases)
        if not found:
            continue
        if len(found) == 2 and SWAP.fullmatch(rest[1:]) or INSTEAD.fullmatch(rest[1:]):
            found = found[-1:]
        tools = set().union(*found)
        return next(iter(tools)) if len(tools) == 1 else ''
    return ''


def hear(text, aliases, last='', doing=''):
    """대답할 말이면 Reply, 아니면 None. last는 마지막으로 이야기한 공구, doing은 지금 로봇이 하는 일"""
    rest, found = tools_in(text, aliases)
    if len(rest) > 40 or not rest:
        return None
    question = bool(re.search(r'[?？]\W*$', text))

    def call(tool):
        # 공통 이름은 어느 것인지 알 수 있게, 나머지는 화면과 같은 이름으로
        return NAMES.get(tool) or distinct_name(tool, aliases)

    def give(tool, note='', again=False):
        return Reply(f'{note}{call(tool)}{" 다시" if again else ""} 드릴까요?', 'deliver', tool)

    def away(tool, note='', put='걸어 둘까요?'):
        return Reply(f'{note}{eul(call(tool))} {put}', 'return', tool)

    if not found:
        if KEEP.fullmatch(rest):
            return Reply('네, 그대로 둘게요. 로봇이 움직이는 중이면 "멈춰"라고 말해 주세요.')
        if STATUS.fullmatch(rest):
            return Reply(f'지금은 {doing}' if doing else '지금 맡은 일이 없어요. 필요한 공구를 말해 주세요.')
        for pattern, answer in ANSWERS:
            if pattern.fullmatch(rest):
                return Reply(answer)
        if OTHER.fullmatch(rest):
            return Reply(f'{call(last)} 말고 어떤 공구를 드릴까요?' if last else ASK_NAME)
        if SIZE.fullmatch(rest):
            return Reply('크기로는 고르지 못해요. ' + ASK_NAME)
        if question and not re.search('줘|줄래|줄수|필요', rest):
            return None
        if GIVE_AGAIN.fullmatch(rest):
            return give(last, again=True) if last else Reply(ASK_NAME)
        if PUT_AWAY.fullmatch(rest) or PEN.fullmatch(rest):
            return away(last, put='제자리에 둘까요?' if PEN.fullmatch(rest) else '걸어 둘까요?') if last else Reply(ASK_NAME)
        return None

    if KEEP.fullmatch(rest.replace('@', '', 1)) and len(found) == 1 and len(found[0]) > 1:
        return Reply('네, 그대로 둘게요. 로봇이 움직이는 중이면 "멈춰"라고 말해 주세요.')
    if any(len(tools) != 1 for tools in found):
        return None                                           # 몽키처럼 여럿이면 원래 하던 대로 어느 것인지 묻는다
    names = [next(iter(tools)) for tools in found]
    if len(names) == 2 and names[0] != names[1] and rest.startswith('@'):
        if SWAP.fullmatch(rest[1:]):
            return away(names[0], f'한 번에 하나씩 할게요. 걸고 나면 {eul(call(names[1]))} 달라고 말해 주세요. 먼저 ')
        if INSTEAD.fullmatch(rest[1:]):
            return give(names[1])
    if len(set(names)) != 1:
        return None
    tool, said = names[0], rest.replace('@', '', 1)
    if re.search('들고(?:좀)?있어', said):
        return Reply('물건을 들고 있는 일은 못 해요. 공구가 필요하면 "줘"라고 말해 주세요.')
    if TILTED.fullmatch(said):
        return Reply(f'{eul(call(tool))} 손으로 반듯이 걸어 주세요. 비뚤게 걸리면 빼지 못할 수 있어요.')
    if NOT_ONE.fullmatch(said):
        return Reply(f'{call(tool)} 말고 어떤 공구를 드릴까요?')
    if KEEP.fullmatch(said):
        return Reply(f'네, {eul(call(tool))} 그대로 둘게요. 로봇이 움직이는 중이면 "멈춰"라고 말해 주세요.')
    if NO_BUT.fullmatch(rest) and '줘' not in rest.split('@')[0]:
        return give(tool)
    if question and not re.search('줘|줄래|줄수|주실', said):
        return None
    if re.search('지마|지말|안줘|않', said):
        return None
    if PEN_ONE.fullmatch(said):
        return away(tool, put='제자리에 둘까요?')
    if NAME_ONLY.fullmatch(said):
        return give(tool)
    if AWAY_ONE.fullmatch(said):
        return away(tool)
    if HAND.search(said) and re.search(f'(?:{_GIVE}|올려{_DO}|쥐여{_DO})$', said):
        return Reply(f'손에는 드리지 못해요. {eul(call(tool))} 책상에 놓아 드릴까요?', 'deliver', tool)
    return None
