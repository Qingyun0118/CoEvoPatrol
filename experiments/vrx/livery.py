"""把 VRX 2.3.2 实测回合的 WAM-V 着色后另存为回放世界，保留原始世界和校验值。"""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .sea import VRX


BASE = VRX / "vrx_urdf/wamv_description/models/WAM-V-Base/mesh/WAM-V-Base.dae"
EMBLEM = Path(__file__).with_name("zju_logo.png")
EMBLEM_RADIUS = 0.255
EMBLEM_SIZE = 1024
# 材质数值为线性反射率。白底、橙色艏带、海军蓝艉段，甲板中央为纹理校徽。
PALETTE = {
    "porcelain": (0.98, 0.99, 1.0),
    "ocean": (0.023, 0.105, 0.265),
    "ink": (0.009, 0.025, 0.053),
    "signal": (1.0, 0.235, 0.018),
    "alloy": (0.47, 0.57, 0.66),
}


def hull_paint(x):
    """艇体系 x 轴朝向船艏，单位 m。"""
    if x < -1.42:
        return "ocean"
    if x < -1.37 or 0.37 <= x < 0.41 or 1.15 <= x < 1.19:
        return "ink"
    return "signal" if 0.41 <= x < 1.15 else "porcelain"


def panels(face, planes):
    """沿分色线切开三角面。对交点的法线同步插值，保持艇身原有曲率。"""
    pieces = [face]
    for axis, boundary in planes:
        result = []
        for poly in pieces:
            d = poly[:, axis] - boundary
            if d.min() >= 0 or d.max() <= 0:
                result.append(poly)
                continue
            left, right = [], []
            for i, p in enumerate(poly):
                if d[i] * d[i - 1] < 0:
                    q = p + (poly[i - 1] - p) * (d[i] / (d[i] - d[i - 1]))
                    left.append(q)
                    right.append(q)
                if d[i] <= 0:
                    left.append(p)
                if d[i] >= 0:
                    right.append(p)
            result.extend((np.array(left), np.array(right)))
        pieces = result
    for poly in pieces:
        for i in range(1, len(poly) - 1):
            yield poly[[0, i, i + 1]]


def read_base():
    """读取随仓库提供的单网格 COLLADA，转为艇体系米制坐标和单位法线。"""
    tree = ET.parse(BASE)

    def values(tag, dtype=float):
        return np.fromstring(tree.find(".//{*}" + tag).text, dtype=dtype, sep=" ")

    pos = values("float_array[@id='WamV-POSITION-array']").reshape(-1, 3)
    normals = values("float_array[@id='WamV-Normal0-array']").reshape(-1, 3)
    idx = values("triangles/{*}p", int).reshape(-1, 3, 3)
    transform = values("matrix").reshape(4, 4)
    scale = float(tree.find(".//{*}unit").get("meter"))
    xyz = (pos @ transform[:3, :3].T + transform[:3, 3]) * scale
    normals = normals @ np.linalg.inv(transform[:3, :3])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return xyz, normals, idx


def paint():
    """按网格连通区域区分浮筒、甲板、支架和五金件，不依赖顶点编号。"""
    xyz, normals, idx = read_base()
    faces = idx[:, :, 0]
    edges = (faces.ravel(), np.roll(faces, 1, axis=1).ravel())
    graph = coo_matrix((np.ones(faces.size), edges), shape=(len(xyz), len(xyz)))
    count, group = connected_components(graph, directed=False)
    spans = np.array([np.ptp(xyz[group == i], axis=0) for i in range(count)])
    for face, ni in zip(faces, idx[:, :, 1]):
        tri = np.column_stack((xyz[face], normals[ni]))
        length, width, height = spans[group[face[0]]]
        if length > 4 or length > 2 and width < .4:
            for piece in panels(tri, [(0, s) for s in (-1.42, -1.37, .37, .41, 1.15, 1.19)]):
                yield hull_paint(piece[:, 0].mean()), piece
        elif length > 1.6 and width > .95:
            for piece in panels(tri, [(0, -.55), (0, .55), (1, -.325), (1, .325)]):
                x, y, z = piece[:, :3].mean(axis=0)
                white = z > 1.29 and abs(x) < .55 and abs(y) < .325
                yield "porcelain" if white else "ocean", piece
        elif height > .29 or width > 1.5:
            yield "ocean", tri
        elif tri[:, 0].mean() < -1.25:
            yield "ink", tri
        else:
            yield "alloy" if height < .12 else "ink", tri

    # 甲板中心的圆形校徽底片，仅生成朝上的视觉面片，贴图由 write_mesh 写入。
    z = xyz[:, 2].max() + .002

    def point(radius, angle):
        return [radius * np.cos(angle), radius * np.sin(angle), z, 0, 0, 1]

    angles = np.linspace(0, 2 * np.pi, 65)
    for a, b in zip(angles, angles[1:]):
        yield "emblem", np.array([point(0, a), point(EMBLEM_RADIUS, a), point(EMBLEM_RADIUS, b)])


def _linear_to_srgb_u8(rgb):
    """将线性反射率转换为 8 位 sRGB，用于校徽底色与白甲板平滑衔接。"""
    arr = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    srgb = np.where(arr <= 0.0031308, arr * 12.92, 1.055 * np.power(arr, 1.0 / 2.4) - 0.055)
    return tuple(int(round(c * 255.0)) for c in srgb)


def write_emblem_texture(source, target):
    """裁切校徽外接正方形、叠加白甲板底色并缩放为 2 的幂次 PNG 纹理。"""
    image = Image.open(source).convert("RGBA")
    arr = np.asarray(image)
    mask = arr[:, :, 3] > 8
    if not np.any(mask):
        mask = arr[:, :, :3].mean(axis=2) < 250
    if np.any(mask):
        ys, xs = np.nonzero(mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        span = max(x1 - x0, y1 - y0)
        pad = max(2, int(round(span * 0.015)))
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        half = 0.5 * span + pad
        crop_box = (
            max(0, int(np.floor(cx - half))),
            max(0, int(np.floor(cy - half))),
            min(image.width, int(np.ceil(cx + half))),
            min(image.height, int(np.ceil(cy + half))),
        )
        image = image.crop(crop_box)
        if image.width != image.height:
            side = max(image.width, image.height)
            square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
            image = square
    image = image.resize((EMBLEM_SIZE, EMBLEM_SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", image.size, (*_linear_to_srgb_u8(PALETTE["porcelain"]), 255))
    canvas.alpha_composite(image)
    canvas.convert("RGB").save(target, format="PNG")
    return target


def write_mesh(directory, emblem=EMBLEM, emblem_yaw_deg=0.0):
    """OBJ 只替换底座视觉网格，保留电池、推进器等其他部件。"""
    mesh = directory / "patrol.obj"
    texture = write_emblem_texture(Path(emblem), directory / "emblem.png")
    with mesh.with_suffix(".mtl").open("x", encoding="utf-8") as out:
        for name, rgb in PALETTE.items():
            color = " ".join(map(str, rgb))
            out.write(f"newmtl {name}\nKa {color}\nKd {color}\nKs 0.12 0.12 0.12\nNs 50\n")
        out.write(
            f"newmtl emblem\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\n"
            f"Ks 0.12 0.12 0.12\nNs 50\nmap_Kd {texture.name}\n"
        )
    groups = {name: [] for name in (*PALETTE, "emblem")}
    for name, tri in paint():
        groups[name].append(tri)
    yaw = np.radians(emblem_yaw_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    with mesh.open("x", encoding="utf-8") as out:
        out.write("mtllib patrol.mtl\n")
        first = 1
        first_vt = 1
        for name, faces in groups.items():
            out.write(f"o patrol_{name}\nusemtl {name}\n")
            v = np.vstack(faces)
            v[:, 3:] /= np.linalg.norm(v[:, 3:], axis=1, keepdims=True)
            np.savetxt(out, v[:, :3], fmt="v %.8f %.8f %.8f")
            if name == "emblem":
                # 默认 0° 时校徽顶部朝向船艏（+x），左侧朝向左舷（+y）。
                xr = v[:, 0] * cy + v[:, 1] * sy
                yr = -v[:, 0] * sy + v[:, 1] * cy
                uv = np.column_stack((0.5 - yr / (2.0 * EMBLEM_RADIUS),
                                      0.5 + xr / (2.0 * EMBLEM_RADIUS)))
                np.savetxt(out, uv, fmt="vt %.8f %.8f")
            np.savetxt(out, v[:, 3:], fmt="vn %.8f %.8f %.8f")
            if name == "emblem":
                for offset in range(0, len(v), 3):
                    tri_str = " ".join(
                        f"{first + offset + j}/{first_vt + offset + j}/{first + offset + j}"
                        for j in range(3)
                    )
                    out.write(f"f {tri_str}\n")
                first_vt += len(v)
            else:
                for i in range(first, first + len(v), 3):
                    out.write("f " + " ".join(f"{k}//{k}" for k in range(i, i + 3)) + "\n")
            first += len(v)
    return mesh


def prepare(episode, output, emblem=EMBLEM, emblem_yaw_deg=0.0):
    """另存回放用世界。禁止覆盖已有目录，原始模型和场景文件不变。"""
    output = Path(output).resolve()
    episode = Path(episode).resolve()
    emblem = Path(emblem).resolve()
    if not emblem.is_file():
        raise FileNotFoundError(f"找不到校徽图片：{emblem}")
    ship = ET.parse(episode / "wamv.urdf")
    world = ET.parse(episode / "world.sdf")
    base = ship.find("./link[@name='wamv/base_link']/visual/geometry/mesh")
    material = ship.find("./gazebo[@reference='wamv/base_link']/visual/material")
    ref = world.find("./world/include[name='wamv']/uri")
    if (base is None or not base.get("filename", "").endswith("/WAM-V-Base.dae")
            or material is None or ref is None or ref.text != (episode / "wamv.urdf").as_uri()):
        raise ValueError("需要原始 VRX 2.3.2 WAM-V 回合及其世界")
    output.mkdir(parents=True, exist_ok=False)
    base.set("filename", write_mesh(output, emblem=emblem, emblem_yaw_deg=emblem_yaw_deg).as_uri())
    ship.find("./gazebo[@reference='wamv/base_link']/visual").remove(material)
    ship.write(output / "wamv.urdf", encoding="utf-8", xml_declaration=True)
    ref.text = (output / "wamv.urdf").as_uri()
    world.write(output / "world.sdf", encoding="utf-8", xml_declaration=True)
    return output / "world.sdf"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--emblem", type=Path, default=EMBLEM, help="甲板校徽图片路径")
    parser.add_argument("--emblem-yaw-deg", type=float, default=0.0,
                        help="校徽绕 +z 逆时针偏转角（度），0 表示顶部朝向船艏")
    args = parser.parse_args()
    print(prepare(args.episode, args.output, emblem=args.emblem, emblem_yaw_deg=args.emblem_yaw_deg))
