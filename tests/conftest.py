import os

# 단위 테스트는 실제 MongoDB를 보지 않는다
os.environ["GT_MONGO_URI"] = "off"
