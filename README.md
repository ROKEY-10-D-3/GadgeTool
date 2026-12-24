# 가제툴 (GadgeTool)

> 필요한 공구를, 필요한 순간에.

음성 명령 및 RGB-D 비전 기반 공구 자동 정리·전달 및 작업 보조 협동로봇

## 개발 규칙
1. main에 직접 push하지 않고 `feat/…`, `fix/…` 브랜치 → PR로 합친다.
2. 커밋은 `type(scope): 한국어 요약`으로 쓴다. (feat, fix, docs, test, refactor, chore)
3. 올리기 전에 `git pull --rebase origin main`을 하고, 빌드·테스트를 확인한다.
4. msg·srv·action과 좌표계·단위는 팀에 알린 뒤 바꾼다.
5. API 키, 모델 가중치, rosbag, 대용량 데이터는 커밋하지 않는다. 텍스트 로그와 캡처는 올린다.
6. main에 force push하지 않는다. 되돌릴 때는 `git revert`를 쓴다.
7. 작업 로그는 `docs/logs/YYYY-MM-DD_이니셜.md`에 쓰고, 첨부는 `docs/logs/files/`에 같은 이름으로 시작해 넣는다. 양식: [TEMPLATE.md](docs/logs/TEMPLATE.md)
