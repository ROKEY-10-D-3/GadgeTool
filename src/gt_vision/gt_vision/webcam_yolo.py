"""컨테이너 안에서 돌며, 표준 입력으로 받은 사진에서 공구를 찾아 표준 출력으로 답한다. gt_control의 webcam_look이 켠다.

입력: 길이(4바이트)와 JPEG. 출력: 한 줄에 JSON 하나.
  [{"name": 이름, "conf": 확신도, "outline": [[x, y], ...]}]    입력이 끊기면 스스로 꺼진다.
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"

SIZES = (480, 640)            # 2026-12-28 웹캠 사진 두 장에서 가장 잘 찾은 크기. 더 크면 오히려 놓쳤다
CONF = 0.3


def main():
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)                                            # 라이브러리가 찍는 글이 답에 섞이지 않게
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    from gt_vision.tool_outline import merge
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = YOLO(os.path.join(os.getenv("GT_MODEL_DIR", "/yolo_train/ruler_test"), "webcam_s14.pt"))  # 웹캠용 최신 모델
    keep = [i for i, n in model.names.items() if n not in ("nut_plate", "bolt")]  # 너트 플레이트, 볼트는 공구가 아니라 뺀다
    device = 0 if torch.cuda.is_available() else "cpu"
    while len(head := sys.stdin.buffer.read(4)) == 4:
        img = cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(int.from_bytes(head, "big")), np.uint8), 1)
        masks, confs, names = [], [], []
        for size in SIZES:
            r = model.predict(img, classes=keep, conf=CONF, imgsz=size, retina_masks=True, device=device, verbose=False)[0]
            if r.masks is not None:
                masks += list(r.masks.data.cpu().numpy() > 0)
                confs += r.boxes.conf.tolist()
                names += [r.names[int(k)] for k in r.boxes.cls]
        # merge의 확신도는 합친 것 가운데 가장 높은 값이라, 그 값으로 이름을 찾는다
        out.write(json.dumps([dict(name=names[confs.index(c)], conf=c, outline=line.tolist()) for c, line in merge(masks, confs)]) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
