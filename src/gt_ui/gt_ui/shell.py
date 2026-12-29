"""3D 화면에 그릴 로봇의 실제 겉모양. 이 PC에 설치된 두산, OnRobot 패키지의 모델 파일을 읽는다.

보기만 하는 것이다. 부딪힘 검사는 gt_control.space의 공으로 한다. 패키지가 없으면 화면은 공만 그린다."""
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gt_control import settings
from gt_control.auto_calib import TCP_LENGTH
from gt_control.space import joints

CORNER = np.dtype([("p", "<f4", 3), ("c", "u1", 3), ("part", "u1"), ("n", "i1", 4)])     # 삼각형 꼭짓점 하나. 길이는 m, n은 면의 방향
FINE = 0.001                    # 이보다 가까운 꼭짓점은 합쳐 가볍게 한다
WHITE, GRAY, DARK, BLUE = (236, 239, 240), (150, 158, 162), (58, 64, 70), (72, 140, 205)
CREASE = np.cos(np.radians(40))   # 이보다 크게 꺾인 면은 이어 칠하지 않고 모서리로 남긴다
OPEN = 60.0                     # 손가락 폭을 모를 때 그릴 폭(mm)


def at(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_euler("xyz", rpy).as_matrix(), xyz
    return T


# m0609_rg2_bringup의 m0609_with_rg2_camera.urdf.xacro에 적힌 값
HALF = np.pi / 2
TOOL = at(rpy=(np.pi, -HALF, 0))
RG2 = TOOL @ at((0.004, 0, 0), (HALF, 0, HALF))
BRACKET = TOOL @ at((-0.002, 0, -0.01), (0, -HALF, HALF))
OUTER, INNER, TIP = (0, -0.017178, 0.125797), (0, -0.007678, 0.142297), (0, -0.039592, 0.038177)
# 움직이는 부분: 0=받침 1~6=관절 7~12=손가락 마디. (파일, 부분, 그 부분에서의 자리, 색)
ARM = [("0_0", 0), ("1_0", 1), ("2_0", 2), ("2_1", 2), ("2_2", 2), ("3_0", 3), ("4_0", 4), ("4_1", 4), ("5_0", 5), ("6_0", 6)]
FINGER = ["outer_knuckle", "inner_knuckle", "inner_finger"]


def read_dae(file):
    """삼각형 (n, 3, 3). 파일에 적힌 자리(matrix)까지 옮긴다."""
    root = ET.fromstring(re.sub(rb' xmlns="[^"]+"', b"", file.read_bytes(), count=1))
    shapes, out = {}, []
    for g in root.iter("geometry"):
        mesh = g.find("mesh")
        lists = {s.get("id"): np.array(s.find("float_array").text.split(), float).reshape(-1, 3)
                 for s in mesh.findall("source") if s.find("technique_common/accessor").get("stride") == "3"}
        spots = lists[mesh.find("vertices/input[@semantic='POSITION']").get("source")[1:]]
        for t in mesh.findall("triangles"):
            step = max(int(i.get("offset")) for i in t.findall("input")) + 1
            first = next(int(i.get("offset")) for i in t.findall("input") if i.get("semantic") == "VERTEX")
            shapes.setdefault(g.get("id"), []).append(spots[np.array(t.find("p").text.split(), int)[first::step]].reshape(-1, 3, 3))

    def walk(node, T):
        for m in node.findall("matrix"):
            T = T @ np.array(m.text.split(), float).reshape(4, 4)
        for use in node.findall("instance_geometry"):
            out.extend(s @ T[:3, :3].T + T[:3, 3] for s in shapes[use.get("url")[1:]])
        for child in node.findall("node"):
            walk(child, T)

    for scene in root.iter("visual_scene"):
        for node in scene.findall("node"):
            walk(node, np.eye(4))
    return np.concatenate(out)


def read_stl(file):
    data = file.read_bytes()
    row = np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("x", "<u2")])
    return np.frombuffer(data, row, int.from_bytes(data[80:84], "little"), 84)["p"].astype(float)


def box(size):
    """가운데가 원점인 상자"""
    out = []
    for k in range(3):
        for s in (-1, 1):
            a, b = np.eye(3)[(k + 1) % 3], np.eye(3)[(k + 2) % 3]
            c = [np.eye(3)[k] * s + a * i + b * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            out += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    return np.array(out) * np.array(size) / 2


def normals(shape, spots):
    """꼭짓점마다 매끈하게 이은 방향 (n, 3, 3). 같은 자리(spots)에서 만나는 면을 넓이만큼 섞는다."""
    face = np.cross(shape[:, 1] - shape[:, 0], shape[:, 2] - shape[:, 0])
    unit = face / np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-20)
    _, which, count = np.unique(spots.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    order, first = np.argsort(which, kind="stable"), np.cumsum(count) - count
    out = np.zeros((len(which), 3))
    for k in range(count.max()):                              # 같은 자리의 k번째 면을 한꺼번에 더한다
        mine = np.flatnonzero(count[which] > k)
        other = order[first[which[mine]] + k] // 3
        near = (unit[mine // 3] * unit[other]).sum(1) > CREASE
        out[mine[near]] += face[other[near]]
    size = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(size > 1e-20, out / np.maximum(size, 1e-20), unit.repeat(3, 0)).reshape(-1, 3, 3)


def corners(shape, part, color, T=np.eye(4)):
    shape = shape @ T[:3, :3].T + T[:3, 3]
    p = np.round(shape / FINE)
    flat = (p[:, 0] == p[:, 1]).all(1) | (p[:, 1] == p[:, 2]).all(1) | (p[:, 0] == p[:, 2]).all(1)
    out = np.zeros((int((~flat).sum()), 3), CORNER)
    out["p"], out["c"], out["part"] = shape[~flat], color, part
    out["n"][..., :3] = np.round(normals(shape, p)[~flat] * 127)
    return out.ravel()


def share(package):
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory(package)) / "meshes"


def camera():
    """손-카메라 캘리브레이션으로 놓은 D435i 상자. 색 카메라는 몸통 가운데에서 32.5mm 옆에 있다."""
    T = np.load(Path(settings.config_file()).with_name("T_gripper2camera.npy"))
    T[:3, 3] = (T[:3, 3] + [0, 0, TCP_LENGTH]) / 1000
    return T @ at((0.0325, 0, -0.008))


@lru_cache(1)
def skin():
    """그릴 꼭짓점 전부. 모델을 못 찾으면 빈 bytes"""
    try:
        arm, hand = share("dsr_description2") / "m0609_white", share("onrobot_rg_description") / "rg2/visual"
        out = [corners(read_dae(arm / f"MF0609_{name}.dae") / 1000, part, BLUE if name in ("2_2", "4_1") else WHITE) for name, part in ARM]
        out.append(corners(read_stl(hand / "base_link.stl"), 6, GRAY, RG2))
        for i in range(6):
            out.append(corners(read_stl(hand / f"{FINGER[i % 3]}.stl"), 7 + i, DARK))
    except (ImportError, LookupError, OSError, ValueError, AttributeError, StopIteration):
        return b""
    for more in (lambda: corners(read_stl(share("m0609_rg2_bringup") / "mount_bracket.stl") / 1000, 6, DARK, BRACKET),
                 lambda: corners(box((0.09, 0.025, 0.025)), 6, GRAY, camera())):
        try:
            out.append(more())
        except (LookupError, OSError, ValueError):           # 거치대나 카메라가 없어도 로봇은 그린다
            pass
    return np.concatenate(out).tobytes()


def knuckles(angle):
    """그리퍼 몸통에서 본 손가락 마디 여섯 개의 자리"""
    turn, out = at(rpy=(-angle, 0, 0)), []
    for side in (np.eye(4), at(rpy=(0, 0, np.pi))):
        outer = side @ at(OUTER) @ turn
        out += [outer, side @ at(INNER) @ turn, outer @ at(TIP) @ at(rpy=(angle, 0, 0))]
    return out


@lru_cache(1)
def widths():
    """(폭 mm, 마디 각도)의 표. 모델의 손끝 안쪽 면 사이를 잰다."""
    tip = read_stl(share("onrobot_rg_description") / "rg2/visual/inner_finger.stl").reshape(-1, 3)
    angles = np.linspace(-0.6, 1.0, 81)
    gap = []
    for a in angles:
        T = knuckles(a)[2]
        gap.append(-2000 * (tip @ T[:3, :3].T + T[:3, 3])[:, 1].max())
    order = np.argsort(gap)
    return np.array(gap)[order], angles[order]


def pose(q, width=None):
    """관절각과 손가락 폭에서 부분마다의 4x4(세로로 적음, m). 모델이 없으면 빈 bytes"""
    if not skin():
        return b""
    F = joints(q)
    F[:, :3, 3] /= 1000
    hand = F[5] @ RG2
    parts = [np.eye(4), *F, *(hand @ k for k in knuckles(np.interp(OPEN if width is None else width, *widths())))]
    return np.array([p.T for p in parts], "<f4").tobytes()
