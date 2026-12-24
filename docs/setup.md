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

여러 PC에서 통신하려면 `cyclonedds.xml`의 네트워크 설정을 바꿔야 한다. 바꾸기 전에 팀에 알린다.

## 처음 한 번 설치

CycloneDDS는 `sudo apt install ros-jazzy-rmw-cyclonedds-cpp`로 설치하고, `~/.config/cyclonedds/cyclonedds.xml`은 수업의 `a08_cyclone.sh`대로 만든다. 음성 노드용 가상환경은 저장소 루트에 만든다. PortAudio가 없으면 `sudo apt install libportaudio2`를 먼저 한다.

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
source ~/ws_gadgetool/env.bash
```

매번 치지 않으려면 `~/.bashrc`에 위 줄을 넣는다. 협동1에서 넣은 `export RMW_IMPLEMENTATION=rmw_fastrtps_cpp`가 있으면 주석 처리한다. 두산 드라이버가 `~/ws_cobot_pjt/ws_dsr`에 없으면 `GT_DSR_WS`에 경로를 먼저 지정한다.

RMW를 바꾼 뒤 `ros2 topic list`에 토픽이 안 보이면 예전 설정의 데몬이 남은 것이다. `ros2 daemon stop`을 한 번 실행한다.

확인:

```bash
echo "$RMW_IMPLEMENTATION $ROS_DOMAIN_ID"
python3 -c "import numpy, pymodbus; print(numpy.__version__, pymodbus.__version__)"
ros2 pkg list | grep -E "m0609_rg2_bringup|dsr_msgs2|rmw_cyclonedds_cpp"
```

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
