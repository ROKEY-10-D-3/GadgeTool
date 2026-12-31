# 공구 값 DB (MongoDB)

공구마다의 값(이름, 분류, 정리 방식, 걸기 치수, 길이, 무게, 색, 건넬 방향)을 MongoDB에 둔다. 로봇, 음성, 화면이 모두 이 값을 읽는다. 위치와 별명은 [Neo4j](places.md)에 있다.

> 2026-12-31에 단위 시험과 임시 MongoDB, 임시 Neo4j로 확인했다. **실제 로봇으로는 아직 확인하지 않았다.** 팀 DB에도 아직 넣지 않았다.

## 자주 쓰는 명령

```bash
bin/gt-tool list                                  # 공구 목록
bin/gt-tool show wrench                           # 값 전부, 부르는 말, 걸 수 있는 후크
bin/gt-tool add                                   # 새 공구 등록. 물어보는 대로 답한다
bin/gt-tool edit wrench hang.hole=22.4            # 값 하나 고치기. 항목 이름은 show의 괄호 안에 나온다
bin/gt-tool edit saw_red --alias 빨간톱 줄톱       # 부르는 말을 모두 이것으로 바꾸기
bin/gt-tool remove monkey_wrench_blue             # 지우기
bin/gt-tool undo monkey_wrench_blue               # 마지막 변경 되돌리기. 여러 번 하면 차례로 거슬러 간다
bin/gt-tool verify saw_red                        # 실기로 확인했다고 적기
bin/gt-tool doctor                                # 두 DB가 맞는지 보기. --fix면 고친다
```

로봇은 움직이지 않는다. 쓰기 전에 **어느 DB에 쓰는지** 보여 주고 묻는다. 그만두려면 `q`. **DB는 모두가 함께 쓰므로 고치면 모두에게 바뀐다.**

## 공구함 화면

개발 화면 위쪽의 **공구함**(`/tools`)에서도 같은 일을 한다. 공구를 누르면 값, 부르는 말, 걸 수 있는 후크가 나오고, 고치기, 지우기, 되돌리기, 실기 확인을 할 수 있다. **+ 새 공구 등록**에서 잰 기록을 고르면 잰 값이 채워진다. 저장하기 전에 바뀌는 값, 빌린 값, 주의할 점을 보여 준다.

- 고치는 일은 **화면 서버를 켠 노트북에서만** 된다. 다른 노트북과 휴대폰에서는 보기만 한다.
- MongoDB가 꺼지면 마지막으로 읽은 목록만 보이고 고칠 수 없다.
- 두 DB가 어긋난 것을 찾는 `doctor`와 처음 옮기는 `seed`는 터미널에만 있다.

## 새 공구 등록하기

1. [`tool_grab`](tool_grab.md)으로 잡아 본다. 무게, 구멍, 잡은 곳이 `docs/devlog/files/…-tilt-이름/`에 남는다. 건너뛰어도 되지만 그러면 직접 재야 한다.
2. 두께를 자로 잰다. `tool_grab`은 두께와 길이를 재지 않는다.
3. `bin/gt-tool add`를 실행해 기록을 고르고 나머지에 답한다. 마지막에 보이는 값에서 **`빌림`이 붙은 것은 재지 않은 값**이다. 맞는지 보고 "예"라고 답한다.
4. 화면에 나온 걸 수 있는 후크에서 자리를 정한다: `python3 -m gt_task.places home 공구 번호`
5. 실기로 걸고 건네 본 뒤 `bin/gt-tool verify 공구`

켜 둔 음성과 화면에는 5초쯤 뒤에 새 이름이 나온다. 로봇 작업은 다음 명령을 시작할 때 다시 읽는다. **움직이는 도중에는 값이 바뀌지 않는다.**

- 같은 분류에서 거는 방식이 같고 치수가 가장 비슷한 공구 **하나**에서 못 잰 값을 빌린다. 사람이 맞춘 자리(`nudge`)는 빌리지 않는다. 있으면 로봇이 묻지 않고 끼우기 때문이다. 구멍 모양이 `drop`이나 `ring`인 새 공구는 처음에 `board_return … --tune`으로 맞춰야 한다.
- 분류를 부르는 말("몽키")이 저절로 붙는다. 그래서 "몽키 줘"라고 하면 어느 몽키인지 되묻는다.
- 카메라는 같은 분류의 공구를 **색으로만** 가린다. 가릴 수 있는 색은 빨강, 주황, 노랑, 초록, 파랑이다. 다른 색이거나 비워 두면 두 공구를 바꿔 집을 수 있어 경고가 나온다.
- 색을 넣으면 "빨간색 몽키 줘"나, "어느 것을 드릴까요?"에 "빨간 거"라고 답하는 것도 알아듣는다. 말로는 보라, 검정, 은색(회색)도 된다.
- 꽂이에 꽂는 공구는 등록해도 로봇이 꽂지 못한다. 칸이 코드(`holder_put.PLACE`)에 정해져 있다.

## 원래 공구 12개 옮기기

처음 한 번만 한다. `docs/scene/tools.json`, `stores.json`과 코드에 흩어져 있던 값을 넣는다. 이미 있는 공구는 건드리지 않는다.

```bash
bin/gt-tool seed --check      # 넣지 않고, 무엇을 넣을지와 옮기기 전후의 차이만 본다
bin/gt-tool seed
```

- **옮긴 뒤에는 `docs/scene/tools.json`을 고쳐도 로봇이 쓰지 않는다.** `bin/gt-tool edit`로 고친다. 파일과 달라진 값은 `seed --check`가 보여 준다.
- 옮기기 전에는 파일의 값을 쓴다. 공구마다 따로 보므로 일부만 옮겨도 된다.
- `docs/scene/tools.json`이 아닌 치수 파일을 따로 둔 폴더(연습용 `GT_SCENE`, 시험용)는 그 파일만 쓴다.
- 플라이어와 톱은 걸기 치수를 아직 안 재서 비어 있다.
- 팀원 모두 이 코드를 받은 뒤에 옮긴다. **옛 코드로 켠 화면은 `sync`를 하면서 지운 공구를 되살리고 새 공구의 걸 수 있는 후크를 지운다.** `doctor --fix`가 되살아난 공구를 다시 지운다.

## 어디에 무엇이 있나

| 곳 | 내용 |
|---|---|
| MongoDB `gadgetool.tools` | 공구 하나에 문서 하나. `_id`는 영어 이름 |
| MongoDB `gadgetool.tool_changes` | 바꾸기 전과 뒤. `undo`와 `doctor`가 쓴다 |
| Neo4j | 부르는 말, 분류, 할 수 있는 작업, 정한 자리, 걸린 곳. 치수는 화면에서 보려고 베껴 둔 것이다 |
| `~/gadgetool_data/tools/이름.json` | PC마다 남는 사본. MongoDB가 꺼졌을 때 읽는다. 직접 고치지 않는다 |

문서의 항목:

| 항목 | 뜻 |
|---|---|
| `ko`, `kind` | 한국어 이름, 분류(YOLO가 부르는 이름) |
| `store` | `hook` 후크에 걸기, `holder` 꽂이에 꽂기, `desk` 책상에 두기 |
| `hang` | 거는 방식(`way`)과 치수(mm). `hole` 구멍, `head` 머리, `fork` 벌어진 손잡이. 렌치는 작은 것도 있어 `hang_small`이 더 있다 |
| `borrowed` | 빌린 치수와 어느 공구에서 빌렸는지 |
| `give` | 걸었을 때 후크에 걸리는 쪽. `handle` 손잡이, `head` 머리 |
| `look` | 같은 분류에서 가려내는 색. `{"color": "blue", "vivid": 170}` |
| `length_mm`, `height_mm`, `weight_g`, `holes`, `record` | 길이, 누웠을 때 두께, 무게, 구멍, 잰 기록 폴더. 재지 않았으면 없다 |
| `verified` | `false`면 등록하고 아직 실기로 확인하지 않은 것 |
| `removed` | 지운 공구. 코드에 이름이 있는 원래 공구도 이 표시로 빠진다 |

`gt_vision/grasp_view.py`의 길이와 두께(`LENGTHS`, `HEIGHTS`)는 컨테이너 안에서 쓰여 그대로 두었다. MongoDB의 값과 다르면 단위 시험이 실패한다.

## 꺼지거나 끊기면

| 상황 | 결과 |
|---|---|
| MongoDB가 꺼짐 | 마지막으로 읽은 값이나 사본으로 계속 일한다. 등록과 고치기는 안 된다. 30초마다 한 번씩 다시 찾는다 |
| 이 PC에 사본도 없음 | 원래 공구 12개를 파일의 값으로 쓴다 |
| 저장하다가 한쪽 DB가 끊김 | 바꾸기 전으로 되돌리고 까닭을 말한다 |
| 되돌리지도 못하거나 프로그램이 꺼짐 | 그 공구는 더 바꿀 수 없게 막힌다. DB가 켜진 뒤 1분 지나 `doctor --fix`를 한다 |
| 두 사람이 한 공구를 함께 고침 | 한 사람만 된다 |

멈춤은 MongoDB를 쓰지 않는다.

## 백업

값을 많이 바꾸기 전에 MongoDB가 있는 PC에서 떠 둔다. 되살리기는 지금 값을 백업의 값으로 덮으므로 팀에 알리고 한다. 되살린 뒤에는 `bin/gt-tool doctor`로 Neo4j와 맞는지 본다.

```bash
docker exec gadgetool-mongo mongodump --quiet --db gadgetool --archive > 공구값.bin
docker exec -i gadgetool-mongo mongorestore --drop --archive < 공구값.bin      # 되살리기
```

## 접속

주소는 `GT_MONGO_URI`다. 비우면 `NEO4J_HTTP_URL`과 같은 PC의 27017번, 그것도 없으면 이 PC다. 그래서 `.env`에 Neo4j 주소만 있으면 따로 적지 않아도 된다. `off`로 두면 MongoDB를 보지 않고 사본만 읽는다(시험용). 비밀번호는 쓰지 않는다. 설치는 [개발 환경](setup.md#mongodb-접속)에 있다.

## 코드

| 파일 | 하는 일 |
|---|---|
| `gt_voice/tool_repo.py` | MongoDB를 직접 아는 유일한 파일. 읽은 값 기억, 사본, 변경 기록 |
| `gt_voice/tools.py` | 이름표 `NAMES`와 다시 읽기 `refresh()` |
| `gt_control/rack/hang.py`의 `sizes()` | 걸기 치수. MongoDB가 먼저이고 없으면 파일 |
| `gt_task/tools/tool_store.py` | 등록, 고치기, 지우기, 되돌리기, 끊긴 변경 마무리 |
| `gt_task/tools/tool_seed.py` | 원래 공구 12개 옮기기와 전후 비교 |
| `gt_task/tools/tool_form.py` | 명령과 화면이 함께 쓰는 항목 이름, 잰 기록 읽기, 경고 |
| `gt_task/tools/tool_cli.py` | `bin/gt-tool` |
| `gt_ui/tool_page.py`, `static/toolbox.*` | 공구함 화면 |

실제 DB 시험은 버려도 되는 DB가 있을 때만 돈다. **두 DB의 내용을 모두 지우므로 팀 DB 주소를 넣지 않는다**(7474와 27017번은 건너뛴다).

```bash
docker run -d --name test-mongo -p 127.0.0.1:37018:27017 mongo:7
docker run -d --name test-neo -p 127.0.0.1:37474:7474 -e NEO4J_AUTH=none neo4j:5-community
GT_TEST_MONGO=mongodb://127.0.0.1:37018 GT_TEST_NEO4J=http://127.0.0.1:37474 python3 -m pytest src/gt_task/test/test_tool_store.py
```

## 남은 일

- [ ] 팀 MongoDB에 원래 공구 12개 넣기
- [ ] 새 공구를 등록해 실제로 걸고 건네 보기
- [ ] 플라이어, 톱의 걸기 치수 재기
- [ ] 공구를 지울 때 로봇이 걸이판에서 빼 주기. 지금은 사람이 먼저 뺀다
