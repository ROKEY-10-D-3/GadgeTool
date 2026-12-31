# 자 고정

"하이 가제툴, 자 좀 잡아줘"라고 하면 로봇이 책상 위의 쇠자를 찾아 벌린 두 손끝으로 약 10N으로 누르고, "놔줘"라고 하면 놓고 돌아온다. 집어 올리는 것이 아니라 눌러서 움직이지 않게 한다.

> [실기 확인 목록](field_test.md) 2-1은 옮기기 전 코드의 기록이다. 처음에는 `check`부터 한다.

## 구성

| 패키지 | 파일 | 하는 일 |
|---|---|---|
| `gt_vision` | `ruler_detect.py` | [공구 모델](tool_model.md)로 후보를 찾고 실제 크기(328×26mm)로 자를 고른다. 모델 파일이 없으면 YOLOE를 쓴다 |
| | `ruler_pub.py` | 결과를 토픽으로 보낸다. `yolo-detection` 컨테이너 안에서 자동으로 켜진다 |
| `gt_voice` | `listen_node.py`, `wake.py`, `wake_ear.py` | 호출어, 받아쓰기, 뜻 판단. `hold`와 `release`를 발행한다 |
| | `ruler_voice.py` | 합치기 전의 음성 프로그램. 판단 문장과 삐 소리는 `listen`도 가져다 쓴다 |
| `gt_task` | `ruler_task.py` | `hold`와 `release`를 받아 고정과 놓기를 시킨다 |
| | `give_task.py`, `side_jobs.py` | 공구 건네기와 함께 켜 두고 같은 말을 받는다([설명](commands.md#자-너트-새-공구를-말로-시키기)). `ruler_task`와 함께 켜지 않는다. 실기 전 |
| `gt_control` | `ruler_hover.py` → `ruler_touch.py` → `ruler_hold.py` | 자 위로 이동 → 닿기 → 누르고 유지. 뒤의 것이 앞의 것을 이어 쓴다 |
| | `ruler_shake.py`, `shake_report.py`, `ruler_views.py` | 흔들기 시험과 결과, 각도별 인식 시험 |
| | `auto_calib.py` | 체커보드 자동 촬영과 카메라 위치 계산 |
| | `robot.py`, `settings.py` | 로봇·그리퍼·카메라 공통 부분, 설정 읽기 |
| `gt_bringup` | `config/ruler_hold.yaml` | 캘리브레이션 파일, 책상 높이, 그리퍼 주소 |

[현재 연결](overview.md#구조)을 action으로 바꿀지는 팀과 정한다.

### 토픽

[음성 명령](commands.md)은 `voice_command`로 받는다. 이동 중에도 `stop`, `cancel`은 받는다. 자를 누르는 중에 `cancel`이 오면 `release`처럼 놓는다. 대기 시작 3초 안에 온 `hold`는 버린다.

아래 토픽의 `번호`는 실행할 때마다 달라진다. 앞서 켠 인식 프로그램과 섞이지 않게 하기 위해서다.

| 토픽 | 형식 | 방향 | 내용 |
|---|---|---|---|
| `/ruler/result_번호` | `std_msgs/String` (JSON) | `gt_vision` → `gt_control` | `state`(`full`, `part`, `none`), `size_m`(길이, 폭, m), `angle_rad`(영상에서의 각도, rad), `center`와 `box`(컬러 영상의 픽셀), `conf`(점수), `shot`(찍은 시각, 초), `maybe`(탈락한 후보의 이유) |
| `/ruler/alive_번호` | `std_msgs/Float32` | `gt_control` → `gt_vision` | 몇 초마다 찾을지. 5초 동안 오지 않으면 인식 프로그램이 스스로 꺼진다 |

로봇 좌표로 바꾸는 계산은 `gt_control`이 한다.

## 따로 준비할 것

저장소에 넣지 않은 것들이다. 기본 경로는 로봇 PC 기준이고, 다르면 바꾼다.

| 필요한 것 | 기본 위치 | 바꾸는 법 |
|---|---|---|
| 수업의 `onrobot.py` | `~/corecode/Calibration_Tutorial` | `ruler_hold.yaml`의 `onrobot_dir` |
| 수업의 `audio_device.py` | `~/corecode/VoiceProcessing` | 환경변수 `GT_VOICE_DIR` |
| faster-whisper 가상환경 (`models/small` 포함) | `~/corecode/RulerHold/ears_env` | 환경변수 `GT_EARS_ENV` |
| `tools12_s17.pt`, `webcam_s14.pt`, 없을 때 쓰는 `yoloe-26m-seg.pt`와 `yolov8n_tools_0122.pt` | 컨테이너의 `/yolo_train/ruler_test` | 컨테이너의 환경변수 `GT_MODEL_DIR` |
| OpenAI API 키 | 저장소 루트의 `.env` | 저장소 루트에서 실행 |

파이썬 패키지(버전은 로봇 PC에서 쓰는 것):

- 노트북: `openai` 2.54.0, `python-dotenv` 1.2.4, `sounddevice` 0.5.6, `pymodbus` 3.6.9 (`onrobot.py`가 사용)
- faster-whisper 가상환경: `faster-whisper` 1.2.1, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`
- `yolo-detection` 컨테이너: `ultralytics`, `torch`, `ftfy`, `regex`, `tqdm`, `clip`(ultralytics용)

`gt_control`은 `gt_bringup`의 설정을 읽으므로 저장소 전체를 빌드한다. 두산 패키지(`dsr_msgs2`)도 먼저 `source`해야 한다. 기록과 사진은 `~/gadgetool_data`에 남는다(`GT_DATA_DIR`로 변경).

## 실행

로봇, 카메라, `yolo-detection` 컨테이너를 켠 뒤 저장소 루트에서 실행한다.

```bash
ros2 run gt_voice listen               # 음성. 공구 전달과 함께 쓴다. 로봇에 연결하지 않음
ros2 run gt_control ruler_hold check   # 계산만. 로봇이 움직이지 않음
robot-run ros2 run gt_control ruler_hold run     # 로봇이 움직임
robot-run ros2 run gt_task ruler_task run        # 말로 시키기. listen을 다른 터미널에 켜 둔다. 로봇이 움직임
```

`ruler_voice`와 `listen`을 같이 켜지 않는다. 둘 다 마이크를 듣는다. `listen`에는 환경변수 `OPENAI_API_KEY`와 `NEO4J_PASSWORD`가 필요하다.

> 음성을 `voice_command`로 바꾼 뒤에는 단위 테스트와 토픽 연결만 확인했다. **마이크와 실제 로봇으로는 아직 확인하지 않았다.**

**`run`은 로봇 옆에서 직접 실행한다.** 터미널에서 `y`를 입력해야 시작하므로 launch로는 켤 수 없다.

## 주의

- 책상 받침을 깔거나 빼면 `table_z`를, 카메라를 건드리면 캘리브레이션을 다시 한다.
- 카메라는 약 28cm보다 가까우면 거리를 못 잰다. 자 위 10cm 아래에서는 손을 볼 수 없고 힘으로만 감시한다.
- `ruler_task`는 이동 중에 자 고정과 놓기 명령을 받지 않는다. 영상 창의 Esc나 비상정지 버튼을 쓴다.
- 칼로 자르는 작업에는 쓰지 않는다. 자 끝을 밀면 돌아간다(10N에서 약 1.2도).
- 성공률과 선의 정확도는 재지 않았다. 15N은 가짜 로봇으로만 시험했다.
