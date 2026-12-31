"""문장을 명령으로 바꾼다. 확실하지 않으면 추측하지 않고 되묻는다."""

import re
from typing import NamedTuple

from gt_voice.tools import NAMES, Table, registered

AGREE = {"응", "네", "넵", "예", "어", "그래", "맞아", "맞아요", "좋아", "좋아요", "오케이"}      # "등록할까요?"에 그러라는 대답
SAVE = "|응"                                                # 그렇게 대답했을 때 register에 붙이는 글. 다시 재라는 말이 아니다
SURE, SURE_WAIT = "등록할까요?", 300.0                         # 새 공구를 재고 묻는 말의 끝(gt_task의 new_tool)과 대답을 기다리는 시간(초)
NO = {"아니", "아니요", "아니야", "아뇨", "하지마", "됐어"}      # 물었을 때 싫다는 대답
ENDS = ("완료", "취소", "거절", "중단", "잠김")               # 작업이 끝났을 때의 상태

# 추천 답변과 화면에서 DB 별명을 못 읽을 때 쓸 별명
_MORE = {
    'monkey_wrench': ('몽키', '몽키렌치', '몽키스패너'),
    'monkey_wrench_blue': ('파란색 몽키', '몽키', '몽키렌치', '몽키스패너'),
}
ALIASES = Table(lambda: {tool: (NAMES[tool], *more) for tool, more in _MORE.items() if tool in NAMES})      # 지운 공구는 뺀다
# "파란 몽키스패너"를 파란 몽키와 스패너로 나눠 읽지 않게, 색과 이름을 붙인 것도 한 이름으로 본다
COLORS = {'monkey_wrench': ('검은', '검은색', '검정', '검정색', '까만'), 'monkey_wrench_blue': ('파란', '파란색', '파랑', '파랑색')}
MONKEYS = tuple(m + kind for m in ('몽키', '멍키', '몽끼') for kind in ('', '렌치', '스패너'))
DELIVER_WORDS = {
    '줘', '줘요', '주세요', '줄래', '줄래요', '주라', '달라', '가져와', '가져와줘',
    '가져다줘', '가져다주세요', '갖다줘', '갖다주세요',
    '건네줘', '건네주세요', '꺼내줘', '꺼내주세요',
}
# 사람이 로봇을 마주 보고 말하는 쪽. 이때는 "놔줘"도 달라는 말이다
SIDES = {'left': re.compile('(?:왼쪽|왼편|좌측)(?:에|으로|에다|에다가)?'), 'right': re.compile('(?:오른쪽|오른편|바른쪽|우측)(?:에|으로|에다|에다가)?')}
PUT_WORDS = {'놔', '놔줘', '놓아줘', '둬', '놓아주세요', '놔주세요'}
# 있어도 뜻이 바뀌지 않는 말
FILLER_WORDS = {
    '을', '를', '이', '가', '은', '는', '도', '좀', '하나', '나', '나한테', '내게', '저',
    '빨리', '지금', '여기', '이제',
}

# 공구 이름을 뺀 나머지 전체가 이 꼴이면 달라는 말이다. 하나라도 모르는 말이 섞이면 되묻는다
_WHERE = '(?:(?:책상|작업대)(?:위)?에|(?:내|제|나)?앞에|가운데(?:에|로)?|이리|이쪽으로|일로)'
_ASK = '(?:줘|줘요|주세요|줄래|줄래요|주라|주실래요|줄수있어|줄수있어요|줄수있나|줄수있나요|줄수있을까요?|주실수있나요|주실수있어요|주실수있을까요|주시겠어요|주이소)'
REQUEST = re.compile(
    '(?:저|그|거기|저기|걸려있는|걸린|거기있는|저기있는)?(?:을|를|이|가|은|는|도|좀|하나만|하나|한개만|한개|빨리|지금|이제|나|나한테|내게|저한테)*'
    f'(?:(?:{_WHERE})?(?:좀)?(?:가져다|갖다|갖고와|가지고와|가져와|꺼내|빼|내려|집어|주워|주워다|건네|전달해)?{_ASK}|{_WHERE}(?:좀)?(?:놔|놓아|갖다놔)(?:줘|주세요|줄래)'
    '|(?:갖고|가지고)와(?:요|라|줄래)?|부탁해요?|부탁합니다|부탁드려요|필요해요?|필요합니다)')
_POLITE = re.compile('줄래|줄수|주실|주시겠')       # 물음표가 붙어도 부탁인 말. "망치 필요해?"는 묻는 말이다

# 자 고정과 놓기. 띄어쓰기와 문장부호를 뺀 문장 전체가 맞아야 한다. "차, 짜, 좌, 쟈"는 "자"를 잘못 적은 것이다
_PLEASE = '(?:줘|조|죠|져|주세)요?'
HOLD = re.compile(
    '(?:이제)?(?:(?:이|그)?(?:쇠자|[자차짜좌쟈])|이거|그거|이것)?(?:좀|즘|를|을)*(?:꽉|꼭|잘|단단히)?(?:좀)?'
    f'(?:잡아|고정(?:좀)?해|고정시켜|눌러){_PLEASE}')
RELEASE = re.compile(f'(?:이제|그만|자)*(?:(?:놔|나(?!줘)|놓아|노아|놰){_PLEASE}|놔|놓아)')


# 자를 허공에 들고 잡아 달라는 말. 그냥 "자 잡아줘"는 책상의 자를 누르라는 말이다
CATCH = re.compile(
    f'(?:내가|제가|지금|이제)*(?:(?:허공|공중)에(?:서)?)?(?:들고있는|들고있을게|들고있을테니까?|들고있으니까?|들고있어|들게|든)(?:이)?(?:쇠?자|이거|이것|거)?(?:좀|를|을)*(?:잡아|받아){_PLEASE}'
    f'|(?:(?:허공|공중)에(?:서|있는|든)?)(?:쇠?자)(?:좀|를)*(?:잡아|받아){_PLEASE}|(?:이|내)?쇠?자(?:좀|를)*받아{_PLEASE}')
NUT = re.compile(f'(?:이제|저기|저|이)*너트(?:구멍)?(?:에|를|을|위로|위에|쪽으로|로|좀|가운데|한테)*(?:맞춰|맞추어|찾아가|정렬해|위치맞춰|가){_PLEASE}')
_REGISTER = re.compile(r'등록\s*(?:을|좀|\s)*(?:해\s*(?:줘|조|죠|져|주세|줄래|주라)?요?|하자|할게요?|부탁해?요?|시켜\s*(?:줘|주세)요?)[\s.!~]*$')
_THICK = re.compile(r'두께(?:는|가|를)?\s*(\d+(?:\.\d+)?|[일이삼사오육칠팔구]?십[일이삼사오육칠팔구]?|[일이삼사오육칠팔구])\s*(?:mm|미리(?:미터)?|밀리(?:미터)?|엠엠)?\s*(?:이?고|이야|이에요|예요|인|짜리|로|으로|야)?', re.I)
_NOT_NEW = re.compile('말고|지마|지말|않|후크|훅|걸이|자리|위치|안돼|취소')
_LEAD = re.compile(r'^(?:(?:응|네|예|그래|좋아|이대로|그대로|그럼|이제|여기|지금|이거|이것|이건|이걸|얘|이|새로운|새|공구|이름)(?:은|는|를|을|가|야|인데)?(?:[\s,.!]+|$))+')
_TAIL = re.compile(r'(?:이?라고|이에요|예요|인데|이야|(?<=[가-힣])야|으로|(?<=[가-힣])로|을|를|좀|새로|\s|[,.!~])+$')
_DIGIT = {c: i + 1 for i, c in enumerate('일이삼사오육칠팔구')}


def register(text):
    """새 공구를 등록하라는 말이면 "이름|두께mm", 아니면 None. "이거 빨간 망치야, 등록해 줘" → "빨간 망치|".
    "새 공구 등록해 줘", "다시 재서 등록해 줘"는 빈 글이다. 앞서 잰 것이 있어도 다시 재라는 뜻이다."""
    text = WAKE.sub('', text).strip()
    end = _REGISTER.search(text)
    if not end or _NOT_NEW.search(re.sub(r'\s', '', text)):
        return None
    rest, thick = text[:end.start()], ''
    again = re.search(r'새\s*공구|새로운|다시', rest)
    rest = re.sub(r'다시(?:\s*(?:재서|재고|한\s*번))?', ' ', rest)
    said = _THICK.search(rest)
    if said:
        ten, dot, one = said[1].partition('십')
        thick = str((_DIGIT.get(ten, 1) * 10 + _DIGIT.get(one, 0)) if dot else _DIGIT.get(ten, ten))
        rest = rest[:said.start()] + ' ' + rest[said.end():]
    name = _TAIL.sub('', _LEAD.sub('', rest.strip(' ,.!')))
    name = _LEAD.sub('', name + ' ').strip()
    if name and not re.fullmatch(r'[가-힣0-9][가-힣0-9 ]{0,14}', name) or not thick and '두께' in rest:
        return None
    return '' if again and not name and not thick else f'{name}|{thick}'


def answer(text):
    """"등록할까요?"에 한 대답이면 (action, tool), 다른 말이면 None"""
    whole = re.sub(r'[\W_]', '', WAKE.sub('', text))
    if re.search('[?？]', text):
        return None
    return ('register', SAVE) if whole in AGREE else ('cancel', '') if whole in NO else None


# 쓰는 법을 물은 말. 움직이지 않고 방법만 말한다. (무엇에 대한 말인지, 대답). 위에서부터 본다
HOW = re.compile('.*(?:(?:어떻게|뭐라고).*(?:하지|하나|하니|하면돼|해야돼|해야해|해야하지|해야하나|해|말해|시켜|시키지|받아|받지|써|쓰지|돼|되지)|'
                 '(?:방법|하는법|거는법|받는법|쓰는법|시키는법)(?:이|을|좀)*(?:뭐야|알려줘|말해줘|가르쳐줘|알려주세요)?)요?')
GUIDE = [
    ('등록', '잴 공구 하나만 책상 가운데에 두고 "새 공구 등록해 줘"라고 말해 주세요. 재고 나서 이름을 물어보고, "응"이라고 해야 저장해요.'),
    ('너트', '"너트에 맞춰 줘"라고 말하면 너트 구멍 위로 가요. 조이는 것은 직접 해 주세요.'),
    ('(?:들고있는|들고|든|허공의)쇠?자(?![가-힣]*리)|^쇠?자.*(?:들고|들어|허공)', '자를 책상 위에 들고 "들고 있는 자 잡아 줘"라고 말해 주세요. 당기거나 "놔줘"라고 하면 놓아요.'),
    ('^쇠?자(?:는|를|좀|도|고정|잡|누|어떻게)', '자를 책상에 대고 "자 잡아줘"라고 말하면 눌러서 고정해요. 다 그으면 "놔줘"라고 말해 주세요. 들고 있는 자는 "들고 있는 자 잡아 줘"라고 해요.'),
    ('후크.*(?:옮|바꾸|바꿨|늘|빼)|배치', '후크를 옮겼으면 "걸이대 확인해 봐"라고 하고, 본 것이 맞으면 "이대로 저장해"라고 말해 주세요.'),
    ('정리|치우|치워', '"책상 정리해 줘"라고 하면 하나씩 모두 정리해요. 공구끼리는 떼어 놓아 주세요. 하나만이면 "망치 걸어 줘"라고 해요.'),
    ('꽂', '드라이버와 쇠줄은 책상에 두고 "드라이버 꽂아 줘"라고 말해 주세요.'),
    ('걸|후크|번에', '공구를 책상에 두고 "망치 걸어 줘"라고 하면 정해 둔 자리에, "망치 3번에 걸어 줘"라고 하면 그 후크에 걸어요.'),
    ('받|건네|건넬|달라|가져|갖다|꺼내', '"망치 줘"라고 말하고 떨어져 계세요. 로봇이 멈추고 "당겨 주세요"라고 하면 공구를 잡고 당기세요. 그러면 놓아요.'),
    ('찾|어디', '"망치 어디 있어?"라고 물어보세요. 직접 보고 오게 하려면 "걸이대 확인해 봐"라고 말해 주세요.'),
    ('멈추|멈출|세우|정지|취소', '움직이는 중에는 부르지 않고 "멈춰"라고만 하면 돼요.'),
]
GUIDE = [(re.compile(about), answer) for about, answer in GUIDE]


# "액자를 걸려면 어떻게 해?"는 일에 맞는 공구를 묻는 말이다. 이런 낱말은 공구나 자리를 함께 말했을 때만 쓰는 법으로 본다
LOOSE = re.compile('^(?:꽂|걸|정리|찾|받)')
OURS = re.compile('공구|후크|걸이|꽂이|번에|책상|^정리|망치|렌치|스패너|몽키|멍키|드라이버|쇠줄|롱노즈')
HELP = re.compile('(?:너|넌|너는|네가|니가|여기서)?(?:뭐|뭘|무엇을|무슨일을?)(?:를)?(?:할수있어|할수있니|할줄알아|시킬수있어|해줄수있어)요?|(?:뭐라고|어떻게)(?:말|명령|시키|부탁|얘기)하?(?:해야돼|해야해|면돼|해|야돼)요?'
                  '|(?:무슨|어떤)(?:기능|거|것|말|일|명령)(?:이|을)?(?:할수)?(?:하면돼|있어|있니|해줄수있어|알아들어)요?|어떻게(?:써|쓰는거야|사용해)요?'
                  '|(?:도와줘|도움말|사용법|기능|명령어|할수있는(?:말|일|거))(?:을|좀)*(?:알려줘|말해줘|보여줘|뭐있어)?|(?:너|넌|너는)?(?:이름이?뭐야|누구야|누구니)')
CAN = ('공구를 건네고, 걸고, 책상을 정리해요. 자를 잡아 주고, 새 공구를 등록하고, 너트 위로 가기도 해요. "망치 줘", "책상 정리해 줘", "자 잡아줘"처럼 말해 주세요. '
       '더 궁금하면 "자는 어떻게 잡아 달라고 해?"처럼 물어보세요.')


def guide(text):
    """쓰는 법이나 할 수 있는 일을 물은 말이면 그 대답, 아니면 빈 문자열. DB 없이 답한다. 어떤 명령보다 먼저 본다"""
    whole = re.sub(r'[\W_]', '', WAKE.sub('', text))
    if HELP.fullmatch(whole):
        return CAN
    if len(whole) > 40 or not HOW.fullmatch(whole):
        return ''
    return next((answer for about, answer in GUIDE if about.search(whole) and (OURS.search(whole) or not LOOSE.match(about.pattern))), '')


def side_job(text):
    """공구를 건네고 거는 말이 아닌 것: 든 자 잡기(catch), 너트에 맞추기(nut), 새 공구 등록(register). (action, tool), 아니면 None"""
    whole = re.sub(r'[\W_]', '', WAKE.sub('', text))
    if re.search(r'[?？]\W*$', text) or guide(text):
        return None
    if CATCH.fullmatch(whole):
        return 'catch', ''
    if NUT.fullmatch(whole):
        return 'nut', ''
    new = register(text)
    return None if new is None else ('register', new)


class Result(NamedTuple):
    action: str = ''
    tool: str = ''
    ask: str = ''  # 비어 있지 않으면 명령 대신 되물을 말
    unsure: bool = False  # 자를 고정하거나 놓으라는 말일 수도 있어 더 판단해 볼 만함
    say: str = ''  # 명령과 함께 알려 줄 까닭
    again: str = ''  # 이 문장을 사람이 한 말처럼 다시 넣는다. 번호와 정리는 화면의 검사를 거쳐야 한다


def with_labels(aliases):
    """갱신 전 DB에도 있는 공구만 화면의 색 이름으로 부를 수 있게 한다."""
    tools = set().union(*aliases.values())
    labels = {names[0].replace(' ', ''): {t} for t, names in ALIASES.items() if t in tools}
    labels |= {NAMES[t].replace(' ', ''): {t} for t in PAINT if t in tools and t in NAMES}
    colored = {color + name: {t} for t, colors in COLORS.items() if t in tools for color in colors for name in MONKEYS}
    for t, color in PAINT.items():                           # 등록한 공구는 분류를 함께 부르는 말(몽키, 망치 ...) 앞에 색을 붙인다
        for name, targets in aliases.items():
            if t in targets and len(targets) > 1:
                for word in SPOKEN[color][0]:
                    colored.setdefault(word + name, set()).add(t)
    return {**labels, **colored, **aliases}


def distinct_name(tool, aliases):
    """그 공구만 가리키는 짧은 별명. 공통 이름 앞은 띄어 읽는다."""
    name = min((a for a, targets in aliases.items() if targets == {tool}), key=len, default=tool)
    for a, targets in aliases.items():
        if len(targets) > 1 and tool in targets and name.endswith(a):
            return name[:-len(a)].rstrip() + ' ' + a
    return name


def distinct_names(tools, aliases):
    return ', '.join(distinct_name(tool, aliases) for tool in sorted(tools))


# 등록한 공구의 색(look.color)을 부르는 말과, 색만 말했을 때 알아듣는 말. 공구에 흔한 색이다. 카메라가 가리는 색은 이 가운데 gt_control.common.photo_eyes.HUES뿐이다
SPOKEN = {'red': (('빨간', '빨간색', '빨강', '빨강색'), '빨간|빨강|뻘건|레드'), 'orange': (('주황', '주황색'), '주황|오렌지'),
          'yellow': (('노란', '노란색', '노랑', '노랑색'), '노란|노랑|누런|옐로'), 'green': (('초록', '초록색', '녹색'), '초록|녹색|그린'),
          'blue': (('파란', '파란색', '파랑', '파랑색'), '파란|파랑|파랭|퍼런|블루'), 'purple': (('보라', '보라색'), '보라|퍼플'),
          'black': (('검은', '검은색', '검정', '검정색', '까만'), '검은|검정|까만|까망|블랙'), 'silver': (('은색', '회색'), '은색|회색|실버')}
PAINT = Table(lambda: {t: color for t, item in registered().items() if t not in COLORS and (color := (item.get('look') or {}).get('color')) in SPOKEN})
SHADES = Table(lambda: {'monkey_wrench': re.compile(SPOKEN['black'][1]), 'monkey_wrench_blue': re.compile(SPOKEN['blue'][1]),
                        **{t: re.compile(SPOKEN[color][1]) for t, color in PAINT.items()}})
_PICK = re.compile(r'(?:색|색깔)?(?:거|것|걸|놈|몽키|멍키)?(?:로|으로|을|를|요|이요)*(?:좀)*(?:줘|줘요|주세요|줄래|가져와|가져다줘|갖다줘)?')


def by_color(text, tools):
    """"어느 것을 드릴까요?"에 "파란 거"라고 색으로만 고른 것. tools 가운데 하나로 정해지지 않으면 빈 문자열"""
    whole = re.sub(r'[\W_]', '', text)
    picked = [t for t in tools if t in SHADES and (m := SHADES[t].match(whole)) and _PICK.fullmatch(whole[m.end():])]
    return picked[0] if len(picked) == 1 else ''


def parse(text, aliases):
    """aliases는 {별명: 공구 이름 집합}. 공구 전달(deliver), 자 고정(hold), 놓기(release)를 해석한다."""
    if way := guide(text):
        return Result(ask=way)
    whole = re.sub(r'[\W_]', '', text)
    if HOLD.fullmatch(whole):
        return Result(action='hold')
    if RELEASE.fullmatch(whole):
        return Result(action='release')
    if job := side_job(text):
        return Result(*job)

    found = []

    def take(match):
        found.append(re.sub(r'\s', '', match.group()))
        return ' '

    rest = re.sub(r'[^\w\s]', ' ', text)
    if aliases:
        aliases = with_labels(aliases)
        # 긴 별명부터 찾고("커터칼" 먼저, "칼" 나중) 띄어 써도("커터 칼") 찾는다
        names = sorted(aliases, key=len, reverse=True)
        pattern = '|'.join(r'\s*'.join(map(re.escape, name)) for name in names)
        if re.search(rf'(?:왼쪽|왼편|좌측|오른쪽|오른편|바른쪽|우측)\s*(?:{pattern})', rest):      # 왼쪽에 있는 망치라는 말일 수도 있다
            return Result(ask='어느 쪽에 드릴까요? "망치 왼쪽에 줘"처럼 말해 주세요.')
        rest = re.sub(pattern, take, rest)

    # 음성 인식이 "줘"를 "조, 죠, 져, 주워"로 자주 잘못 적는다
    words = [re.sub(r'(?:[조죠져]|주워|^주어)(요?)$', r'줘\1', word) for word in rest.split()]
    sides = {side for word in words for side, name in SIDES.items() if name.fullmatch(word)}
    words = [w for w in words if not any(name.fullmatch(w) for name in SIDES.values())]
    if sides:
        words = ['줘' if w in PUT_WORDS else w for w in words]
    if sides and any(re.match('가(?:줘|주|라|$)', w) for w in words) or len(sides) == 1 and any(re.fullmatch('가운데(?:에|로)?', w) for w in words):
        return Result(ask='어느 쪽에 드릴까요? "망치 왼쪽에 줘"처럼 말해 주세요.')
    wants = any(word in DELIVER_WORDS for word in words) and not re.search(r'(?:이|가|은|는)\s*좀?\s*달라\W*$', text)      # "렌치가 달라"는 다르다는 말이다
    unknown = [w for w in words if w not in DELIVER_WORDS and w not in FILLER_WORDS or sides and w == '가']      # "왼쪽으로 가 줘"는 달라는 말이 아니다
    tools = set().union(*(aliases[name] for name in found))
    if not (wants and not unknown):
        said = ''.join(words)
        if len(found) == 1 and REQUEST.fullmatch(said) and (_POLITE.search(said) or not re.search(r'[?？]\W*$', text)):
            wants, unknown = True, [w for w in words if sides and w == '가']

    if len(tools) > 1:
        names = distinct_names(tools, aliases) if any(len(aliases[a]) > 1 for a in found) else ', '.join(dict.fromkeys(found))
        return Result(ask=f'{names} 중 어느 것을 드릴까요?')
    if not tools:
        if wants:
            return Result(ask='어떤 공구를 드릴까요?')
        return Result(ask='잘 못 알아들었어요. 다시 말해 주세요.', unsure=bool(whole))
    if not wants or unknown:
        return Result(ask=f'{found[0]}, 가져다드릴까요? "{found[0]} 줘"라고 말해 주세요.',
                      unsure=not wants and tools == {'ruler'})
    if len(sides) > 1:
        return Result(ask='왼쪽과 오른쪽 중 어디에 드릴까요?')
    return Result(action='_'.join(['deliver', *sides]), tool=tools.pop())


# 비슷하게 들린 것도 받는다. "하이" 없이 "가제툴"만 부르면 말의 맨 앞일 때만 받는다. "우리 가제툴 발표하자"에 로봇이 움직이면 안 된다
_CALLED = r"(?:[\s,.!?]|[야아](?=[\s,.!?]|$))*"              # "가제툴아, 망치". "가제툴, 아니"의 "아"는 남긴다
NAME = re.compile(r"[가까카과][제재젯잿젝][\s,.]*[툴톨틀투둘트]")
WAKE = re.compile(r"(?:(?:하이|하위|헤이|hi|hey)[\s,.!]*|^\W*(?:(?:아이|아|어|음|야|자|저기)[\s,.!]*)?)" + NAME.pattern + _CALLED
                  + r"|(?:헬로우?|헤이|hello)[\s,.!]*(?:로키|로끼|rokey)" + _CALLED, re.I)
HALT = re.compile(r"(?:(?:로봇|빨리|당장|이제|야)*(?:멈춰|멈추세요|멈춰라|정지|스톱|그만|잠깐만?)(?:줘|주세요|요|해|해요|하세요|해줘|해주세요)*)+")
CANCEL = re.compile(r"(?:작업|이제)*(?:취소|됐어)(?:요|해|할게|할게요|해줘|해주세요)*")


_NOW = '(?:로봇아?|야|아|어|빨리|당장|바로|얼른|지금|즉시|이제|일단|좀|잠깐|잠깐만|제발|그냥|비상|긴급|안돼|그만)*'
_STOP = '(?:멈춰라?|멈추라고?|멈추세요|멈추십시오|멈추시오|멈추이소|멈추소|(?:(?<=말고)|(?<=바로)|(?<!고)(?<!논))스[톱탑](?!워치|버튼|모션))'
_END = '(?:있어)?(?:봐|줘|줄래|주세요|주실래요|라|요|해|하세요|하라고)*'
STOP_IN = re.compile(_STOP)
# 문장이 멈추라는 말로 끝나면 앞에 "놓지 말고", "잡지 마"가 있어도 멈춘다
STOP_END = re.compile(f'{_STOP}{_END}$|(?:^|말고|지마|지마라|지마세요|니까|건데){_NOW}정지{_END}$|(?:일단|즉시|비상|긴급|당장|빨리)정지{_END}$')
ASKING = re.compile('어떻게|어떡|언제|뭐라고|버튼|어디')
AFTER_NOT = re.compile(f'(?:말고|지마|지마라|지마세요){_NOW}(?:{_STOP}|정지){_END}$')
STOPPED = re.compile(r'멈춰\s*있어\s*요?\s*[?？]')       # 멈춰 있는지 묻는 말
CANCEL_IN = re.compile('취소(?:해|해요|해줘|해줘요|해주세요|할게|할게요|하자)?$')
NOT_STOP = re.compile('지마|지말|지는마|지는말|멈춰도|멈춰있|멈춰서|멈춰선|멈춰버|멈춰야|멈추라(?:고|는|며)(?:했|하|한|안|말|얘기|소리|지시|시킨|시켰)|멈추라는|안해도')
# 다른 뜻으로도 쓰는 말은 문장 전체일 때만. 시동어를 부른 뒤에만 듣는다
DANGER = re.compile('(?:야|어|아|로봇)*(?:(?:안돼|기다려|기다려봐|위험해|조심해|비켜|비켜봐|스탑|정지해|손있어|손조심|손조심해|놓쳤어|떨어진다|떨어졌어|떨어지겠다|부딪히겠다|부딪힌다|부딪쳐|너무가까워|뒤로(?:좀)?가|가까이오지마|오지마|움직이지(?:마|마라|마세요|말아줘|말아주세요|말라고))(?:요|줘|봐)?)+')


HALT_ALONE = re.compile(f'(?:.{{0,12}}(?:말고|지마|지마라|지마세요))?(?:{_NOW}(?:{_STOP}|정지){_END})+')


def halts(text):
    """시동어 없이 들어도 멈출 말. 옆 사람과 하는 말에 섞이는 "잠깐, 안 돼"는 넣지 않는다."""
    whole = re.sub(r'[\W_]', '', text)
    return bool(HALT_ALONE.fullmatch(whole)) and not STOPPED.search(text)


def halts_mixed(text):
    """로봇의 대답과 겹쳐 녹음된 말에 멈추라는 문장이 섞여 있는지. 묻는 말이나 "멈추라고 한 적 없어"는 뺀다."""
    parts = [(p, re.sub(r'[\W_]', '', p)) for p in re.split(r'(?<=[.!?？])', text)]
    return any(STOP_IN.search(whole) and not (STOPPED.search(p) or ASKING.search(whole) or NOT_STOP.search(whole)) for p, whole in parts)


def stop_action(text):
    """시동어를 뺀 말이 멈춤이나 취소면 'stop', 'cancel'. 다른 말보다 먼저 본다."""
    whole = re.sub(r'[\W_]', '', WAKE.sub('', text))
    if HALT.fullmatch(whole) or DANGER.fullmatch(whole):
        return 'stop'
    if AFTER_NOT.search(whole):
        return 'stop'
    if ASKING.search(whole) or STOPPED.search(text):      # 방법이나 상태를 묻는 말
        return ''
    if STOP_END.search(whole):
        return 'stop'
    if CANCEL.fullmatch(whole):
        return 'cancel'
    if len(whole) > 30 or NOT_STOP.search(whole):
        return ''
    return 'stop' if STOP_IN.search(whole) else 'cancel' if CANCEL_IN.search(whole) else ''
