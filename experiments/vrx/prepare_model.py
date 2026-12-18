"""在 Garden 环境展开仓库内的 WAM-V 双推进器模型，无需 ROS 包索引。"""

import argparse
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import xacro


SOURCE = Path(__file__).resolve().parents[2] / "vrx-2.3.2" / "vrx_urdf"


def generate(output):
    """只改临时目录内的引用路径，保留原船体、关节、推进器和水动力参数。"""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for source in SOURCE.glob("*/urdf/**/*.xacro"):
            path = work / source.relative_to(SOURCE)
            path.parent.mkdir(parents=True, exist_ok=True)
            text = source.read_text(encoding="utf-8")
            for package in ("wamv_description", "wamv_gazebo"):
                text = text.replace(f"$(find {package})", str(work / package))
            path.write_text(text, encoding="utf-8")
        entry = work / "wamv_gazebo/urdf/wamv_gazebo.urdf.xacro"
        model = xacro.process_file(str(entry), mappings={"namespace": "wamv", "thruster_config": "H"})
    root = ET.fromstring(model.toxml())
    # 静水模板只保留物理插件，运行时再按回合注入波浪和海流。
    keep = {"vrx::Surface", "vrx::SimpleHydrodynamics", "gz::sim::systems::Thruster",
            "gz::sim::systems::JointPositionController"}
    for gazebo in root.findall("gazebo"):
        for plugin in gazebo.findall("plugin"):
            if plugin.get("name") not in keep:
                gazebo.remove(plugin)
            elif plugin.get("name") == "vrx::Surface":
                wave = ET.SubElement(plugin.find("wavefield"), "wave")
                ET.SubElement(wave, "gain").text = "0"
        for sensor in gazebo.findall("sensor"):
            gazebo.remove(sensor)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
