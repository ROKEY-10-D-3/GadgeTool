"""문장을 명령으로 바꾼다. 확실하지 않으면 추측하지 않고 되묻는다."""

import re
from typing import NamedTuple

from gt_voice.tools import NAMES

# 추천 답변과 화면에서 DB 별명을 못 읽을 때 쓸 별명
ALIASES = {
    'monkey_wrench': (NAMES['monkey_wrench'], '몽키', '몽키렌치', '몽키스패너'),
    'monkey_wrench_blue': (NAMES['monkey_wrench_blue'], '파란색 몽키', '몽키', '몽키렌치', '몽키스패너'),
}
DELIVER_WORDS = {
    '줘', '줘요', '주세요', '줄래', '줄래요', '주라', '달라', '가져와', '가져와줘',
    '가져다', '가져다줘', '가져다주세요', '갖다', '갖다줘', '갖다주세요',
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

# 자 고정과 놓기. 띄어쓰기와 문장부호를 뺀 문장 전체가 맞아야 한다. "차, 짜, 좌, 쟈"는 "자"를 잘못 적은 것이다
_PLEASE = '(?:줘|조|죠|져|주세)요?'
HOLD = re.compile(
    '(?:이제)?(?:(?:이|그)?(?:쇠자|[자차짜좌쟈])|이거|그거|이것)?(?:좀|즘|를|을)*(?:꽉|꼭|잘|단단히)?(?:좀)?'
    f'(?:잡아|고정(?:좀)?해|고정시켜|눌러){_PLEASE}')
RELEASE = re.compile(f'(?:이제|그만|자)*(?:(?:놔|나|놓아|노아|놰){_PLEASE}|놔|놓아)')


class Result(NamedTuple):
    action: str = ''
    tool: str = ''
    ask: str = ''  # 비어 있지 않으면 명령 대신 되물을 말
    unsure: bool = False  # 자를 고정하거나 놓으라는 말일 수도 있어 더 판단해 볼 만함
    say: str = ''  # 명령과 함께 알려 줄 까닭


def with_labels(aliases):
    """갱신 전 DB에도 있는 공구만 화면의 색 이름으로 부를 수 있게 한다."""
    tools = set().union(*aliases.values())
    labels = {names[0].replace(' ', ''): {t} for t, names in ALIASES.items() if t in tools}
    return {**labels, **aliases}


def distinct_name(tool, aliases):
    """그 공구만 가리키는 짧은 별명. 공통 이름 앞은 띄어 읽는다."""
    name = min((a for a, targets in aliases.items() if targets == {tool}), key=len, default=tool)
    for a, targets in aliases.items():
        if len(targets) > 1 and tool in targets and name.endswith(a):
            return name[:-len(a)].rstrip() + ' ' + a
    return name


def distinct_names(tools, aliases):
    return ', '.join(distinct_name(tool, aliases) for tool in sorted(tools))


def parse(text, aliases):
    """aliases는 {별명: 공구 이름 집합}. 공구 전달(deliver), 자 고정(hold), 놓기(release)를 해석한다."""
    whole = re.sub(r'[\W_]', '', text)
    if HOLD.fullmatch(whole):
        return Result(action='hold')
    if RELEASE.fullmatch(whole):
        return Result(action='release')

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

    # 음성 인식이 "줘"를 "조, 죠, 져"로 자주 잘못 적는다
    words = [re.sub(r'[조죠져](요?)$', r'줘\1', word) for word in rest.split()]
    sides = {side for word in words for side, name in SIDES.items() if name.fullmatch(word)}
    words = [w for w in words if not any(name.fullmatch(w) for name in SIDES.values())]
    if sides:
        words = ['줘' if w in PUT_WORDS else w for w in words]
    wants = any(word in DELIVER_WORDS for word in words)
    unknown = [w for w in words if w not in DELIVER_WORDS and w not in FILLER_WORDS or sides and w == '가']      # "왼쪽으로 가 줘"는 달라는 말이 아니다
    tools = set().union(*(aliases[name] for name in found))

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


# 비슷하게 들린 것도 받는다. "하이" 없이 "가제툴"만 있으면 받지 않는다(로봇이 움직이므로)
WAKE = re.compile(r"(?:하이|하위|아이|헤이|hi|hey)[\s,.!]*[가까카][제재젯잿젝][\s,.]*[툴톨틀투둘트][\s,.!?야아]*", re.I)
HALT = re.compile(r"(?:(?:로봇|빨리|당장|이제|야)*(?:멈춰|멈추세요|멈춰라|정지|스톱|그만|잠깐만?)(?:줘|주세요|요|해|해요|하세요|해줘|해주세요)*)+")
CANCEL = re.compile(r"(?:작업|이제)*(?:취소|됐어)(?:요|해|할게|할게요|해줘|해주세요)*")


def stop_action(text):
    """시동어를 뺀 문장 전체가 멈춤이나 취소일 때만 보낸다."""
    whole = re.sub(r'[\W_]', '', WAKE.sub('', text))
    return 'stop' if HALT.fullmatch(whole) else 'cancel' if CANCEL.fullmatch(whole) else ''
