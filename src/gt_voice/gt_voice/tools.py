"""공구 이름과 한국어 이름. 다른 패키지도 여기서 가져간다. db/tools.cypher의 ko와 같아야 한다.

새로 등록한 공구(gt_task.tool_store가 쓴 ~/gadgetool_data/tools/<id>.json 가운데 걸기 치수 hang이 있는 것)도
NAMES에 더한다. 프로그램을 켤 때 한 번 읽으므로, 등록한 뒤에는 다시 켜야 음성과 걸기에 나온다."""
import json
import os


def data_dir():
    """기록과 새로 등록한 공구를 두는 폴더"""
    return os.path.expanduser(os.getenv('GT_DATA_DIR', '~/gadgetool_data'))


def _items(folder):
    folder = folder or os.path.join(data_dir(), 'tools')
    if not os.path.isdir(folder):
        return
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.json'):
            continue
        try:
            with open(os.path.join(folder, name), encoding='utf-8') as f:
                item = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(item, dict):
            yield item.get('id') or name[:-5], item


def removed(folder=None):
    """지운 공구 이름들. tool_store.remove가 {"id": ..., "removed": true}만 남긴 파일"""
    return {name for name, item in _items(folder) if item.get('removed') is True}


def registered(folder=None):
    """{이름: 공구 파일 내용}. 걸기 치수(hang)와 한국어 이름(ko)이 있는 파일만. 읽지 못한 파일은 건너뛴다."""
    return {name: item for name, item in _items(folder)
            if not item.get('removed') and isinstance(item.get('hang'), dict) and item.get('ko')}


BUILT_IN = {
    'hammer': '망치',
    'screwdriver': '드라이버',
    'wrench': '렌치',
    'monkey_wrench': '검은 몽키',
    'monkey_wrench_blue': '파란 몽키',
    'pliers': '플라이어',
    'long_nose': '롱노즈',
    'cutter': '커터칼',
    'saw': '톱',
    'file': '쇠줄',
    'ruler': '쇠자',
    'square': '직각자',
}

# 지운 공구는 원래 있던 공구라도 뺀다. 시연에서 파란 몽키를 지웠다가 다시 등록할 때
NAMES = {name: ko for name, ko in {**BUILT_IN, **{n: item['ko'] for n, item in registered().items()}}.items()
         if name not in removed() or name in registered()}
