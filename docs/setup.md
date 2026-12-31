# 개발 환경

팀 PC의 환경을 맞추기 위한 기준이다. 협동1에서 확인한 값과 협동2 수업 자료를 바탕으로 정리했다. (2026-12-24)

## 공통 기준

| 항목 | 기준 | 근거 |
|---|---|---|
| OS, Python, ROS | Ubuntu 24.04, Python 3.12, ROS 2 Jazzy | 협동1과 같음 |
| RMW | `rmw_cyclonedds_cpp` | 협동2 수업 `a08_cyclone.sh`. **협동1은 Fast DDS였다** |
| `ROS_DOMAIN_ID` | 70 | 협동1과 같음 |
| 통신 범위 | 같은 PC 안(`lo`)만 | 수업의 `cyclonedds.xml` |
| 두산 드라이버 | `m0609_rg2_bringup`, `dsr_msgs2` | 협동1과 launch 이름이 같음 |
| `pymodbus` | 3.6.9 | 협동1 실기 PC에서 확인. 그리퍼 드라이버가 사용 |
| `numpy` | 1.26.4 (2 미만) | 협동1과 협동2 수업 모두 2 미만. 올리면 ROS의 OpenCV 연동이 깨질 수 있다 |

여러 PC에서 통신할 때도 이 설정은 그대로 두고 [중계 노드](network.md)를 쓴다.

## 처음 한 번 설치

CycloneDDS는 `sudo apt install ros-jazzy-rmw-cyclonedds-cpp`로 설치하고, `~/.config/cyclonedds/cyclonedds.xml`이 없으면 다음과 같이 만든다. 파일이 없으면 ROS 2 노드를 만들 때 화면이 종료될 수 있다.

```bash
mkdir -p ~/.config/cyclonedds
cat > ~/.config/cyclonedds/cyclonedds.xml <<'XML'
<CycloneDDS xmlns="https://cdds.io/config"><Domain id="any"><General><Interfaces><NetworkInterface name="lo" multicast="true"/></Interfaces><AllowMulticast>true</AllowMulticast></General></Domain></CycloneDDS>
XML
```

음성 노드용 가상환경은 저장소 루트에 만든다. PortAudio가 없으면 `sudo apt install libportaudio2`를 먼저 한다.

```bash
python3 -m venv --system-site-packages .venv
touch .venv/COLCON_IGNORE
.venv/bin/pip install -r src/gt_voice/requirements.txt
.venv/bin/pip install --no-deps openwakeword==0.6.0

# openwakeword가 찾는 tflite_runtime을 ai-edge-litert로 연결하고, 기본 모델을 받는다
d=.venv/lib/python3.12/site-packages/tflite_runtime
mkdir -p $d && touch $d/__init__.py
echo 'from ai_edge_litert.interpreter import Interpreter' > $d/interpreter.py
.venv/bin/python -c "import openwakeword.utils as u; u.download_models()"
```

## 터미널 설정

새 터미널마다 저장소의 `env.bash`를 불러온다. RMW, 도메인, 두산 드라이버, 가제툴을 한 번에 설정한다.

```bash
source ./env.bash  # 저장소 루트에서
```

매번 치지 않으려면 `~/.bashrc`에 저장소의 절대 경로로 바꿔 넣는다. 협동1에서 넣은 `export RMW_IMPLEMENTATION=rmw_fastrtps_cpp`가 있으면 주석 처리한다. 두산 드라이버가 `~/ws_cobot_pjt/ws_dsr`에 없으면 `GT_DSR_WS`에 경로를 먼저 지정한다.

RMW를 바꾼 뒤 `ros2 topic list`에 토픽이 안 보이면 예전 설정의 데몬이 남은 것이다. `ros2 daemon stop`을 한 번 실행한다.

확인:

```bash
echo "$RMW_IMPLEMENTATION $ROS_DOMAIN_ID"
python3 -c "import numpy, pymodbus; print(numpy.__version__, pymodbus.__version__)"
ros2 pkg list | grep -E "m0609_rg2_bringup|dsr_msgs2|rmw_cyclonedds_cpp"
```

## UI 실행 준비

저장소 루트에서 실행한다. `bin/gt-ui`는 이 폴더의 `.venv`가 없고 `~/ws_gadgetool`이 있을 때만 그쪽의 환경과 `.env`를 쓴다. 선택한 폴더에 가상환경 파이썬이 없으면 `python3`를 쓴다.

```bash
bin/gt-ui --no-mic
```

브라우저에서 [연습용 화면](http://127.0.0.1:8100)을 연다. 걸이판까지 쓰려면 [DB 접속](#neo4j-접속)을 설정하고 같은 터미널에서 다시 실행한다.

## 기능별 환경

| 기능 | 실행 위치 | 필요한 것 |
|---|---|---|
| `gt_voice` | 호스트 | `openwakeword` 0.6.0, `ai-edge-litert`, `openai`, `sounddevice`, PortAudio |
| `gt_vision` | `yolo-detection` 컨테이너 | `ultralytics`, `torch`. 호스트와 통신하려면 `--network host`와 같은 RMW, 도메인이 필요하다 |
| 카메라 | 호스트 | `pyrealsense2` 2.59.2 |
| 공구 관계 | 로봇 PC의 `gadgetool-neo4j` 컨테이너 | `neo4j:5-community` |
| 공구 값 | 로봇 PC의 `gadgetool-mongo` 컨테이너 | `mongo:7`. 읽는 PC마다 `python3-pymongo` |

음성 노드는 `.venv`의 파이썬으로 실행한다.

```bash
set -a; source .env; set +a
.venv/bin/python -m gt_voice.listen_node
```

API 키와 비밀번호는 `.env`에 둔다. 모델 파일은 저장소에 올리지 않는다.

## 시동어

`listen`, `give-voice`, 화면의 기본 설정(`wake_engine=auto`)은 있는 것을 모두 듣는다. 시동어를 들으면 띠링 소리가 난다.

- **가제툴**, **하이 가제툴:** `GT_EARS_ENV`에 인식기가 있을 때. "가제툴, 망치 좀 줘"처럼 한 번에 말해도 된다. "하이" 없이 부를 때는 말의 맨 앞이어야 한다. 노트북 안에서 듣고, 부른 말만 OpenAI로 보낸다.
- **헬로 로키:** `~/corecode/VoiceProcessing/hello_rokey_8332_32.tflite`가 있을 때.
- 둘 다 없으면 화면의 **말하기** 버튼이나 터미널의 Enter를 쓴다.

인식기는 `bin/voice-setup`이 [목소리와 함께](#스피커-대답) 설치한다. 그래픽카드가 없으면 말이 끝나고 1~2초 뒤에 반응한다. `GT_EARS_ENV`의 기본은 `~/corecode/RulerHold/ears_env`이고, 없으면 `GT_DATA_DIR/ears_env`다. 그래픽카드로 듣는 환경은 [자 고정 문서](ruler_hold.md#따로-준비할-것)를 본다.

헬로 로키만 쓰려면 `GT_EARS_ENV=/nonexistent bin/gt-ui`로 실행한다.

## 스피커 대답

`bin/talk-robot`, `bin/give-voice`, `bin/gt-ui`는 대답을 스피커로도 말한다. 소리는 이 프로그램을 켠 노트북에서 난다. 노트북 안에서 도는 한국어 목소리 [Supertonic 3](https://github.com/supertone-inc/supertonic)를 쓰므로 키도 인터넷도 필요 없다. 노트북마다 한 번 설치한다. 위의 음성 노드용 `.venv`를 먼저 만들어야 한다.

```bash
bin/voice-setup      # 목소리와 "가제툴" 인식기, 모델을 받고(약 1.2GB) 자주 쓰는 대답을 미리 만든다
```

패키지 버전은 `src/gt_voice/requirements-tts.txt`와 `requirements-ears.txt`에 고정했다. numpy 판이 음성 노드와 달라 가상환경을 따로 쓴다. 목소리 모델은 OpenRAIL-M 라이선스다.

처음 하는 말은 만드는 데 2초쯤 걸리고, 한 번 만든 소리는 `GT_DATA_DIR/voice`에 남아 바로 나온다. 준비하지 않은 노트북은 `libespeak-ng1`의 기계 같은 목소리로 말하고, 그것도 스피커도 없으면 글로만 답한다. 목소리는 `GT_SPEAK_VOICE`(`F1`~`F5`, `M1`~`M5`, 기본 `F1`), 설치한 곳은 `GT_TTS_ENV`로 바꾼다. `.env`의 `GT_SPEAK_KEY`에 음성 모델(`gpt-4o-mini-tts`)을 쓸 수 있는 OpenAI 키를 넣으면 OpenAI 목소리를 먼저 쓴다. 이때는 대답할 글이 OpenAI로 나간다.

```bash
bin/give-voice --say "망치는 3, 4번에 걸칠게요."    # 한 문장 들어 보기. 로봇에 연결하지 않는다
GT_SPEAK_VOICE=M1 bin/give-voice --say "네, 망치를 가져올게요."    # 다른 목소리
GT_SPEAK=0 bin/talk-robot                           # 소리 끄기
```

## Neo4j 접속

DB는 PC마다 따로 두지 않는다. **로봇 PC(192.168.1.32)의 컨테이너 `gadgetool-neo4j` 하나를 모두가 쓴다.** 공구 자리와 후크 번호를 고치면 모두에게 바뀐다. 유선랜에서만 비밀번호로 접속한다.

다른 노트북은 UI가 읽는 폴더의 `.env`에 다음을 넣는다. `.env`가 없으면 `.env.example`을 복사한다. 비밀번호 값은 팀에서 따로 받고 저장소에 적지 않는다.

```bash
NEO4J_HTTP_URL=http://192.168.1.32:7474
NEO4J_PASSWORD=받은_비밀번호
```

로봇 PC에서는 `NEO4J_HTTP_URL`을 비우면 같은 PC의 DB를 쓴다. 컨테이너는 `--restart unless-stopped`로 띄워 로봇 PC가 켜지면 함께 켜진다. **재부팅해서 확인하지는 않았다.**

[db/tools.cypher](../db/tools.cypher)를 고쳤으면 로봇 PC에서 넣는다. 후크나 치수를 고쳤으면 [sync](places.md#쓰기)를 한다.

```bash
source ./env.bash; set -a; source .env; set +a
docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD gadgetool-neo4j cypher-shell < db/tools.cypher
```

### MongoDB 접속

[공구 값](tool_db.md)이 있다. Neo4j처럼 **로봇 PC의 컨테이너 `gadgetool-mongo` 하나를 모두가 쓴다.** PC마다 한 번 설치한다.

```bash
sudo apt install python3-pymongo
```

`.env`에 `NEO4J_HTTP_URL`이 있으면 같은 PC의 MongoDB를 찾으므로 더 적을 것이 없다. 다른 곳을 쓸 때만 `GT_MONGO_URI=mongodb://주소:27017`을 넣는다. `bin/gt-tool doctor`로 확인한다. `.venv`는 `--system-site-packages`로 만들었으면 따로 설치하지 않아도 된다.

로봇 PC의 컨테이너는 다음처럼 띄웠다. 비밀번호가 없으므로 유선랜 주소에만 연다.

```bash
docker run -d --name gadgetool-mongo --restart unless-stopped \
  -p 127.0.0.1:27017:27017 -p 192.168.1.32:27017:27017 -v gadgetool-mongo:/data/db mongo:7
```

### 로컬 컨테이너

로봇 없이 혼자 연습할 때만 쓴다. `.env`에서 `NEO4J_HTTP_URL`을 빼고 `NEO4J_PASSWORD`에 8자 이상의 연습용 비밀번호를 넣는다. **로봇 PC에서는 실행하지 않는다.**

```bash
set -a; source .env; set +a
docker run -d --name gadgetool-neo4j \
  -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -v gadgetool-neo4j:/data \
  -e "NEO4J_AUTH=neo4j/${NEO4J_PASSWORD:?NEO4J_PASSWORD를 설정하세요}" \
  neo4j:5-community
```

`docker logs gadgetool-neo4j`에서 시작 완료를 확인한 뒤 위의 `cypher-shell` 명령과 [sync](places.md#쓰기)를 한다. 이후에는 `docker start gadgetool-neo4j`로 켠다. 기존 볼륨을 쓰면 처음 설정한 비밀번호가 유지된다. 끝나면 `.env`를 되돌린다.

## 로봇 PC에 코드 반영하기

**로봇 PC에서는 코드를 직접 고치지 않는다.** 자기 노트북에서 push한 뒤 로봇 PC에서 맞춘다.

```bash
gt-deploy              # main
gt-deploy 브랜치이름
```

고친 파일이 있거나 로봇을 쓰는 중이면 거절한다. 처음 한 번 `bin/gt-deploy`를 로봇 PC의 자기 계정 `~/bin`에 복사해 둔다.

로봇을 움직이는 명령은 앞에 `robot-run`을 붙인다. 한 번에 한 명만 쓸 수 있다. `grip`류와 `tool_task`는 같은 잠금을 스스로 잡으므로 붙이지 않는다.

## PC마다 다른 것

| 항목 | 수업 기준 | 로봇 PC | 음성 개발 PC (`.venv`) |
|---|---|---|---|
| `openai` | 3 미만 | 2.54.0 | 2.54.0 |
| 음성 환경의 `numpy` | 2 미만 | 미확인 | 1.26.4 |
| GPU | - | faster-whisper용 CUDA 패키지 사용 | NVIDIA 없음 |

로봇 PC의 값은 `feat/sbh-ruler-hold` 브랜치의 `docs/ruler_hold.md`에서 옮겼다.

## 정할 것

- [ ] 팀 PC별로 위의 확인 명령을 실행하고 결과 비교
- [ ] 실기에 쓸 PC와 GPU 사용 여부

## 참고

- 협동1 설치 문서: [hanseokbot `docs/SETUP.md`](https://github.com/ROKEY-10-D-3/hanseokbot/blob/main/docs/SETUP.md)
