"""설정 파일과 기록 폴더. 설정은 gt_bringup/config/ruler_hold.yaml에 있다."""
import os

import yaml

DATA_DIR = os.path.expanduser(os.getenv("GT_DATA_DIR", "~/gadgetool_data"))   # 힘 기록, 사진, log.txt가 남는 곳
os.makedirs(DATA_DIR, exist_ok=True)


def path(name):
    """~는 홈 폴더, 그 밖의 상대 경로는 설정 파일이 있는 폴더 기준"""
    return os.path.join(os.path.dirname(config_file()), os.path.expanduser(name))


def config_file():
    if os.getenv("GT_RULER_CONFIG"):
        return os.path.abspath(os.path.expanduser(os.environ["GT_RULER_CONFIG"]))
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("gt_bringup"), "config", "ruler_hold.yaml")


def load():
    with open(config_file()) as f:
        return yaml.safe_load(f)
