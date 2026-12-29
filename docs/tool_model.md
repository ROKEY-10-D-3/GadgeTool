# 공구 인식 모델

우리 공구 10개로 학습한 YOLO26s-seg 모델이다. [자 고정](ruler_hold.md)에서 쇠자를 찾거나 화면에 인식한 공구를 보여 줄 때 쓴다. [실기 확인 목록](field_test.md) 참고.

모델 파일 `tools10_s.pt`(23MB)는 규칙에 따라 저장소에 없다. 로봇 노트북의 `~/corecode/yolo_train/ruler_test`(컨테이너의 `GT_MODEL_DIR`)에 있다. 자 고정은 파일이 없으면 전에 쓰던 YOLOE를 쓴다. 전의 방식으로 돌리려면 `ruler_detect.py`의 `OUR_MODEL`을 `""`로 바꾼다.

## 화면에 인식한 공구 보내기

로봇 노트북에서 카메라와 `yolo-detection` 컨테이너가 켜져 있을 때 저장소 루트에서 실행한다. `tools10_s.pt`가 꼭 필요하다. 2026-12-28에 저장한 스캔 영상과 깊이, 관절각을 토픽으로 흘려 확인했다(노트북 한 대, 초당 2.5번, 찍은 뒤 약 0.3초, CPU 0.5개). **실제 카메라와 로봇으로는 아직 확인하지 않았다.**

```bash
docker exec yolo-detection mkdir -p /tmp/gt_tools
docker cp src/gt_vision/gt_vision yolo-detection:/tmp/gt_tools/
docker cp src/gt_bringup/gt_bringup yolo-detection:/tmp/gt_tools/
docker cp src/gt_control/gt_control yolo-detection:/tmp/gt_tools/
docker cp src/gt_bringup/config/ruler_hold.yaml yolo-detection:/tmp/gt_tools/
docker cp src/gt_bringup/config/T_gripper2camera.npy yolo-detection:/tmp/gt_tools/
docker exec -it yolo-detection bash -c 'source /opt/ros/jazzy/setup.bash; export PYTHONPATH=/tmp/gt_tools:$PYTHONPATH GT_RULER_CONFIG=/tmp/gt_tools/ruler_hold.yaml; python3 -m gt_vision.tools_pub --ros-args -p hz:=2.5'
```

[화면](ui.md#인식한-공구-보기)이 `tools_seen`을 받을 때만 최신 컬러 한 장을 인식한다. `hz`는 1초에 확인할 횟수다. 공구가 없으면 빈 목록을 보내고 새 영상이 없으면 보내지 않는다.

3D 이름표에는 컬러와 0.2초 안에 찍힌 정렬 깊이, 카메라 내부 보정값, 촬영 시각 앞뒤의 관절각과 위에서 복사한 보정 파일이 필요하다. 컨테이너에서 `gt_control`이나 보정 파일을 못 읽으면 이유를 한 번 알리고 영상에만 표시한다. 위치는 윤곽 안에서 잰 점들의 중앙값이다. 보기만 하는 값이다.

## 이름

| 번호 | 모델 이름 | 공구 | 번호 | 모델 이름 | 공구 |
|---|---|---|---|---|---|
| 0 | `hammer` | 망치 | 5 | `wrench` | 렌치 |
| 1 | `cutter` | 커터칼 | 6 | `file` | 쇠줄 |
| 2 | `ruler` | 쇠자 | 7 | `square` | 직각자 |
| 3 | `screwdriver` | 드라이버 | 8 | `saw` | 톱 |
| 4 | `monkey_wrench` | 몽키 | 9 | `pliers` | 플라이어 |

## 만든 방법

1. 로봇이 같은 자세 42곳에서 빈 책상과 공구를 찍었다([자동 촬영](tool_shoot.md)과 같은 방식).
2. 바퀴마다 기준 사진 한 장에서 공구 자리를 정하고, SAM 2.1로 윤곽을 땄다. 로봇 위치로 계산해 나머지 사진에도 옮겼다.
3. 공구만 오려 다른 배경에 겹치거나 가려지게 붙였다. 라벨은 붙인 자리에서 자동으로 나온다.
4. 채점에서 틀린 원인을 찾아 합성 사진에 더하고 이어서 학습했다.
   - 공개 사진(Open Images)에서 오린 다른 모양의 망치, 드라이버, 렌치, 몽키, 쇠자
   - 라벨 없이 넣은 것: 전선, 그리퍼의 파란 손끝, 체커보드, 가위와 펜 같은 물건, COCO 배경
5. 마지막 두 학습 결과의 가중치를 평균 냈다. 각각보다 착각이 적었다.

학습 한 번에 합성 사진 4,500장과 실제 사진 204장을 썼다. 이미지 크기 640, 배치 16. 시험 사진은 학습에 넣지 않았다.

## 결과 (테스트)

점수 0.5 이상을 셌다. 로봇을 움직인 시험이 아니라 저장된 사진으로 잰 것이다.

| 확인한 것 | 첫 모델 | 지금 모델 |
|---|---|---|
| 우리 공구 9개를 겹쳐 놓은 42장 (378개) | 368 | 374 |
| 카메라 선을 톱으로 본 사진 (67장) | 53 | 0 |
| 파란 손끝을 커터칼로 본 사진 (자만 있는 23장) | 23 | 0 |
| 공구가 거의 없는 COCO 사진 300장에서 착각 | 159 | 9 |
| 처음 보는 다른 공구 26개, 로봇이 보는 크기 | 3 | 16 |

42장에서 놓친 것은 쇠자 3개와 쇠줄 1개다. 톱은 시험 사진이 없어 재지 못했다. 이 42장의 틀린 원인을 보며 합성 사진을 고치고 마지막 모델도 골랐으므로, 새 장면에서는 점수가 더 낮을 수 있다.

쇠자 찾기를 전의 방식과 같은 크기 검사로 비교했다.

| 사진 | YOLOE | 지금 모델 |
|---|---|---|
| 공구와 겹친 자 42장 | 29 | 40 |
| 예전 사진, 자가 있는 40장 | 37 | 39 |
| 예전 사진, 자가 없는 27장에서 착각 | 0 | 0 |

두 방식이 모두 자 전체를 본 27장에서 위치 차이는 폭 방향 최대 1.8mm, 길이 방향 최대 4.7mm, 각도는 최대 1.0도였다. 밝기를 0.5, 0.7, 1.4배로 바꿔도 자가 없는 27장에서 착각은 0이었다.

## 알려진 문제

- **다른 사람의 공구는 아직 믿고 쓰기 어렵다.** 처음 보는 공구 26개 중 몽키 5/6, 렌치 4/6, 쇠자 2/2, 망치 5/9, 드라이버 0/3이다. 공구가 화면을 꽉 채우면 8개로 줄어든다.
- 커터칼, 쇠줄, 직각자, 톱, 플라이어는 우리 것 하나씩만 배웠다. 다른 모양은 확인하지 않았다. 새 공구를 쓰려면 [자동 촬영](tool_shoot.md)으로 찍어 더한다.
- 드라이버가 자와 거의 나란히 겹쳐 가운데를 길게 가리면 자를 놓칠 수 있다.
- 몽키를 커터칼로 함께 답할 때가 있다.
- 학습하지 않은 망치를 자로 본 적이 있다. 같은 자리에 다른 공구가 있으면 자로 보지 않는 검사는 끄지 않는다.
- 실제 공구 사진은 모두 같은 흰 책상에서 찍었다. 타공보드에서는 확인하지 않았다.

## 사용한 공개 데이터

[Open Images](https://storage.googleapis.com/openimages/web/index.html)(사진 CC BY 2.0, 라벨 CC BY 4.0), [COCO](https://cocodataset.org) 2017 val, Roboflow 과일 데이터(CC BY 4.0). 사진과 모델은 저장소에 올리지 않는다. 합성 사진을 공개할 때는 출처를 적는다.
