# 초안: 해석이 끝난 음성 명령
string action    # deliver, deliver_left, deliver_right, hold(자 고정), release(놓기), check(걸이판 보고 오기), catch(든 자 잡기), nut(너트에 맞추기), register(새 공구 등록). 나머지는 docs/commands.md
string tool      # 공구 이름. 대상이 없으면 빈 문자열. register는 "이름|두께mm"
string[] hooks   # return에서 이번에만 걸 후크 id(r2c8-9). 비면 정해 둔 자리
