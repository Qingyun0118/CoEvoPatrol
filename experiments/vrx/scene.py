"""Gazebo 三维场景。光照、水面和任务标记均无碰撞体。"""

import math
import xml.etree.ElementTree as ET


def write_marker(path, radius, *, star=True):
    """站点采样区仅显示虚线圈，保留旧场景的五角星。"""
    path.with_suffix(".mtl").write_text(
        "newmtl waypoint\nKa 0.01 0.86 0.25\nKd 0.01 0.9 0.23\nKs 0 0 0\n", encoding="utf-8")
    with path.open("w", encoding="utf-8") as mesh:
        print("mtllib waypoint.mtl\no waypoint\nusemtl waypoint\nvn 0 0 1", file=mesh)
        index = 0

        def point(r, theta):
            nonlocal index
            x, y = r*math.cos(theta), r*math.sin(theta)
            index += 1
            print(f"v {x} {y} 0\nvt {0.5+x/(2*radius+1)} {0.5+y/(2*radius+1)}", file=mesh)
            return f"{index}/{index}/1"

        if star:
            center = point(0, 0)
            vertices = [point(0.48 if i % 2 else 1.15, math.pi / 2 + i * math.pi / 5) for i in range(10)]
            for a, b in zip(vertices, vertices[1:] + vertices[:1]):
                print(f"f {center} {a} {b}", file=mesh)
        segments = max(16, round(5 * radius))
        for i in range(segments):
            a, b, c, d = (point(r, angle * 2 * math.pi / segments) for angle in (i, i + 0.64)
                          for r in (radius - 0.095, radius + 0.095))
            print(f"f {a} {b} {d}\nf {a} {d} {c}", file=mesh)


def material(visual, rgb):
    mat = ET.SubElement(visual, "material")
    for key in ("ambient", "diffuse"):
        ET.SubElement(mat, key).text = rgb + " 1"


def station(body, base):
    """锚泊式太阳能监测浮标，返航基地采用红白通信塔。碰撞外包络由世界生成器设置。"""
    white, dark, metal = "0.96 0.97 0.95", "0.025 0.05 0.08", "0.50 0.64 0.69"
    paint = "0.93 0.055 0.02" if base else "1.0 0.65 0.015"

    def part(name, xyz, shape, dimensions, rgb, rotation=(0, 0, 0)):
        visual = ET.SubElement(body, "visual", name=name)
        ET.SubElement(visual, "pose").text = " ".join(map(str, (*xyz, *rotation)))
        solid = ET.SubElement(ET.SubElement(visual, "geometry"), shape)
        if shape == "box":
            ET.SubElement(solid, "size").text = " ".join(map(str, dimensions))
        else:
            ET.SubElement(solid, "radius").text = str(dimensions[0])
            if shape == "cylinder":
                ET.SubElement(solid, "length").text = str(dimensions[1])
        material(visual, rgb)
        return visual

    def drum(name, z, radius, height, color):
        return part(name, (0, 0, z), "cylinder", (radius, height), color)

    drum("float", 0, 1.16, 1.32, paint)
    drum("fender", 0.17, 1.2, 0.14, dark)
    drum("reflector", 0.49, 1.17, 0.11, white)
    drum("deck", 0.69, 1.04, 0.08, metal)
    drum("cabinet", 1.08, 0.44, 0.72, white)
    drum("cap", 1.46, 0.47, 0.09, paint)
    drum("mast", 2.18, 0.105, 1.44, metal)
    for side in (-1, 1):
        part(f"support{side}", (0.63*side, 0, 1.01), "cylinder", (0.05, 0.6), metal)
        tilt = (0, side*0.44, 0)
        part(f"frame{side}", (0.65*side, 0, 1.29), "box", (0.77, 1.02, 0.07), white, tilt)
        for j in range(3):
            part(f"panel{side}_{j}", (0.67*side, (j-1)*0.32, 1.336), "box",
                 (0.70, 0.30, 0.04), "0.025 0.095 0.29", tilt)
    part("beam", (0, 0, 2.32), "box", (1.36, 0.08, 0.08), metal)
    part("aerial", (0.58, 0, 2.66), "cylinder", (0.035, 0.68), white)
    part("instrument", (-0.53, 0, 2.49), "sphere", (0.18,), white)
    if base:
        drum("tower", 2.07, 0.255, 1.17, paint)
        drum("stripe", 2.04, 0.26, 0.35, white)
        part("radio", (0, 0, 2.78), "cylinder", (0.52, 0.20), white)
    drum("lantern_seat", 2.9, 0.215, 0.12, dark)
    light = drum("lantern", 3.11, 0.16, 0.31, white)
    ET.SubElement(light.find("material"), "emissive").text = "1 0.05 0 1" if base else "0.01 1 0.32 1"


def decorate(world, env, directory, gui):
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "grid").text = "false"
    ET.SubElement(scene, "ambient").text = "0.55 0.61 0.68 1"
    ET.SubElement(scene, "background").text = "0.70 0.84 0.96 1"
    sun = ET.SubElement(world, "light", name="sun", type="directional")
    ET.SubElement(sun, "direction").text = "-0.5 0.3 -0.85"
    ET.SubElement(sun, "diffuse").text = "0.93 0.88 0.79 1"
    ET.SubElement(sun, "cast_shadows").text = "true"
    for i, body in enumerate(world.findall("model/link")):
        if i in env.station_ids:
            station(body, base=i == env.station_ids[-1])
            continue
        moving = i in env.drifter_ids
        material(body.find("visual"), "0.82 0.035 0.035" if moving else "0.92 0.23 0.04")
        radius = float(body.findtext("collision/geometry/cylinder/radius"))
        band = ET.SubElement(body, "visual", name="reflector")
        ET.SubElement(band, "pose").text = "0 0 1 0 0 0" if moving else "0 0 2 0 0 0"
        cylinder = ET.SubElement(ET.SubElement(band, "geometry"), "cylinder")
        ET.SubElement(cylinder, "radius").text = str(radius + 0.008)
        ET.SubElement(cylinder, "length").text = "0.45"
        material(band, "0.98 0.97 0.89")
    marker = directory / "waypoint.obj"
    write_marker(marker, env.visit_radius, star=not env.communication)
    for i, (x, y) in enumerate([*env._fixed_waypoints, env.goal]):
        name = f"waypoint_{i+1}" if i < env.num_waypoints else "goal"
        model = ET.SubElement(world, "model", name=name)
        ET.SubElement(model, "static").text = "true"
        ET.SubElement(model, "pose").text = f"{x} {y} 0.5 0 0 0"
        link = ET.SubElement(model, "link", name="body")
        vis = ET.SubElement(link, "visual", name="marker")
        mesh = ET.SubElement(ET.SubElement(vis, "geometry"), "mesh")
        ET.SubElement(mesh, "uri").text = marker.resolve().as_uri()
        ET.SubElement(vis, "cast_shadows").text = "false"
        material(vis, "0.02 0.91 0.33")
    env.sea.add_water(world, directory)
    if gui:
        ET.SubElement(world, "plugin", filename="gz-sim-scene-broadcaster-system",
                      name="gz::sim::systems::SceneBroadcaster")


def gui_config(template, output):
    """沿用 Garden 原生相机和交互控件，时钟由评估器统一控制。"""
    raw = template.read_text(encoding="utf-8").split("?>", 1)[-1]
    root = ET.fromstring(f"<root>{raw}</root>")
    root.find("dialog").set("show_again", "false")
    root.find("window/width").text = "1280"
    root.find("window/height").text = "800"
    root.find("window/dialog_on_exit").text = "false"
    root.find(".//camera_pose").text = "100 55 125 0 1.22 1.570796"
    for plugin in root.findall("plugin"):
        if plugin.get("filename") not in {"MinimalScene", "GzSceneManager", "InteractiveViewControl",
                                         "CameraTracking", "SelectEntities", "WorldStats", "Screenshot"}:
            root.remove(plugin)
    output.write_text("".join(ET.tostring(node, encoding="unicode") for node in root), encoding="utf-8")
