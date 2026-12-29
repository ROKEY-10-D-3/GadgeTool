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

브라우저에서 [연습용 화면](http://127.0.0.1:8100)을 연다. 걸이판까지 쓰려면 아래 DB 설정을 마치고 같은 터미널에서 다시 실행한다.

## 기능별 환경

| 기능 | 실행 위치 | 필요한 것 |
|---|---|---|
| `gt_voice` | 호스트 | `openwakeword` 0.6.0, `ai-edge-litert`, `openai`, `sounddevice`, PortAudio |
| `gt_vision` | `yolo-detection` 컨테이너 | `ultralytics`, `torch`. 호스트와 통신하려면 `--network host`와 같은 RMW, 도메인이 필요하다 |
| 카메라 | 호스트 | `pyrealsense2` 2.59.2 |
| 공구 관계 | `gadgetool-neo4j` 컨테이너 | `neo4j:5-community` |

음성 노드는 `.venv`의 파이썬으로 실행한다.

```bash
set -a; source .env; set +a
.venv/bin/python -m gt_voice.listen_node
```

API 키와 비밀번호는 `.env`에 둔다. 모델 파일은 저장소에 올리지 않는다.

## 시동어

당분간 팀 시동어는 **헬로 로키**다. 부른 뒤 삐 소리가 나면 명령을 말한다. 화면의 기본 설정(`wake_engine=auto`)은 다음 순서로 고른다.

1. `GT_EARS_ENV`(기본 `~/corecode/RulerHold/ears_env`)에 `bin/python`이 있고 인식기가 켜지면 **하이 가제툴**을 쓴다.
2. 위 인식기가 없거나 켜지지 않으면 `~/corecode/VoiceProcessing/hello_rokey_8332_32.tflite`로 **헬로 로키**를 듣는다.
3. 모델도 없으면 화면의 **말하기** 버튼을 누른다.

두 가지가 모두 있는 PC에서 헬로 로키를 쓰려면 모델을 위 경로에 두고 `GT_EARS_ENV=/nonexistent bin/gt-ui`로 실행한다.

## Neo4j 처음 켜기

DB는 PC마다 따로 둔다. **공구 자리와 후크 번호는 다른 PC와 공유되지 않는다.** UI가 읽는 폴더에 `.env`가 없으면 `.env.example`을 복사하고 `NEO4J_PASSWORD`에 8자 이상의 비밀번호를 넣는다. 아래 명령은 그 폴더가 현재 저장소인 경우다.

```bash
set -a; source .env; set +a
docker run -d --name gadgetool-neo4j \
  -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -v gadgetool-neo4j:/data \
  -e "NEO4J_AUTH=neo4j/${NEO4J_PASSWORD:?NEO4J_PASSWORD를 설정하세요}" \
  neo4j:5-community
```

`docker logs gadgetool-neo4j`에서 시작 완료를 확인한 뒤 저장소 루트에서 공구와 별명을 넣고 후크를 동기화한다.

```bash
source ./env.bash; set -a; source .env; set +a
docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD gadgetool-neo4j cypher-shell < db/tools.cypher
PYTHONPATH=$PWD/src/gt_control:$PWD/src/gt_vision:$PWD/src/gt_task:$PYTHONPATH python3 -m gt_task.places sync
```

이후에는 `docker start gadgetool-neo4j`로 다시 켠다. 기존 볼륨을 쓰면 처음 설정한 비밀번호가 유지된다.

## PC마다 다른 것

| 항목 | 수업 기준 | 로봇 노트북 | 음성 개발 PC (`.venv`) |
|---|---|---|---|
| `openai` | 3 미만 | 2.54.0 | 2.54.0 |
| 음성 환경의 `numpy` | 2 미만 | 미확인 | 1.26.4 |
| GPU | - | faster-whisper용 CUDA 패키지 사용 | NVIDIA 없음 |

로봇 노트북의 값은 `feat/sbh-ruler-hold` 브랜치의 `docs/ruler_hold.md`에서 옮겼다.

## 정할 것

- [ ] 팀 PC별로 위의 확인 명령을 실행하고 결과 비교
- [ ] 실기에 쓸 PC와 GPU 사용 여부

## 참고

- 협동1 설치 문서: [hanseokbot `docs/SETUP.md`](https://github.com/ROKEY-10-D-3/hanseokbot/blob/main/docs/SETUP.md)
