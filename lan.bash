# 로봇 노트북이 아닌 노트북에서, 유선랜으로 로봇 쪽과 토픽을 주고받을 때 env.bash 대신 source 한다.
#   source ~/ws_gadgetool/lan.bash
# 로봇 노트북에는 lan_bridge가 켜져 있어야 한다. 정해 둔 토픽만 오간다(docs/network.md).

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.bash"

_gt_robot="${GT_ROBOT_HOST:-192.168.1.32}"
_gt_address="$(ip -4 -o addr | grep -oE '192\.168\.1\.[0-9]+/' | head -1 | tr -d /)"
if [ -z "$_gt_address" ]; then
    echo "[가제툴] 유선랜 주소(192.168.1.x)가 없습니다. 랜선을 확인하세요." >&2
else
    mkdir -p "$HOME/.config/cyclonedds"
    cat > "$HOME/.config/cyclonedds/gt_lan.xml" <<XML
<CycloneDDS xmlns="https://cdds.io/config"><Domain id="any">
<General><Interfaces><NetworkInterface address="$_gt_address"/></Interfaces><AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>
<Peers><Peer address="$_gt_robot"/><Peer address="$_gt_address"/></Peers></Discovery>
</Domain></CycloneDDS>
XML
    export CYCLONEDDS_URI="file://$HOME/.config/cyclonedds/gt_lan.xml"
    export ROS_DOMAIN_ID="${GT_LAN_DOMAIN:-71}"
fi
unset _gt_robot _gt_address
