# 가제툴 터미널 설정. 실행하지 말고 source 한다: source ~/ws_gadgetool/env.bash
# 협동2 기준(CycloneDDS, 도메인 70)으로 맞춘다. PC마다 경로가 다르면 먼저 환경변수로 지정한다.

_gt_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_gt_dsr="${GT_DSR_WS:-$HOME/ws_cobot_pjt/ws_dsr}"        # 두산 드라이버 워크스페이스
_gt_local="${GT_COBOT2_WS:-$HOME/cobot2_ws}"             # apt 대신 사용자 폴더에 설치한 라이브러리

# 같은 경로를 두 번 넣지 않는다
_gt_prepend() {
    [ -d "$2" ] || return 0
    case ":${!1}:" in
        *":$2:"*) ;;
        *) export "$1=$2${!1:+:${!1}}" ;;
    esac
}

source /opt/ros/jazzy/setup.bash

# CycloneDDS가 apt로 설치되어 있지 않으면 사용자 폴더의 것을 쓴다
if [ ! -e /opt/ros/jazzy/lib/librmw_cyclonedds_cpp.so ]; then
    _gt_ros="$_gt_local/camera/local/opt/ros/jazzy"
    _gt_prepend LD_LIBRARY_PATH "$_gt_ros/lib/x86_64-linux-gnu"
    _gt_prepend LD_LIBRARY_PATH "$_gt_ros/lib"
    _gt_prepend AMENT_PREFIX_PATH "$_gt_ros"
    [ -e "$_gt_ros/lib/librmw_cyclonedds_cpp.so" ] || echo "[가제툴] CycloneDDS가 없습니다. docs/setup.md를 확인하세요." >&2
fi
_gt_prepend LD_LIBRARY_PATH "$_gt_local/voice/local/usr/lib/x86_64-linux-gnu"    # PortAudio

if [ -r "$_gt_dsr/install/local_setup.bash" ]; then
    source "$_gt_dsr/install/local_setup.bash"
    _gt_prepend PYTHONPATH "$_gt_dsr/install/dsr_common2/lib/dsr_common2/imp"    # DSR_ROBOT2
    _gt_prepend PYTHONPATH "$(dirname "$_gt_dsr")/python-deps"                   # pymodbus
fi
if [ -r "$_gt_root/install/local_setup.bash" ]; then source "$_gt_root/install/local_setup.bash"; fi

_gt_prepend PATH "$_gt_root/bin"    # grip, gripopen, gripclose, gt-ui

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.config/cyclonedds/cyclonedds.xml"
if [ ! -f "$HOME/.config/cyclonedds/cyclonedds.xml" ]; then
    echo "[가제툴] ~/.config/cyclonedds/cyclonedds.xml이 없습니다. docs/setup.md에 따라 파일을 만든 뒤 다시 실행하세요." >&2
fi
export ROS_DOMAIN_ID=70

unset -f _gt_prepend
unset _gt_root _gt_dsr _gt_local _gt_ros
