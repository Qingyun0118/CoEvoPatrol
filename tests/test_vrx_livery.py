"""WAM-V 回放涂装不改变实测回合的艇体、碰撞和传感器。"""

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from PIL import Image
import numpy as np

from experiments.vrx.livery import (
    EMBLEM,
    EMBLEM_RADIUS,
    EMBLEM_SIZE,
    PALETTE,
    hull_paint,
    paint,
    prepare,
    read_base,
)


def surface_area(triangles):
    """计算分色前后的网格表面积，单位 m²。"""
    a, b, c = triangles.transpose(1, 0, 2)
    return .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()


class LiveryTest(unittest.TestCase):
    def test_panel_geometry(self):
        xyz, _, index = read_base()
        pieces = list(paint())
        self.assertEqual({name for name, _ in pieces}, {*PALETTE, "emblem"})
        emblem = np.array([face[:, :3] for name, face in pieces if name == "emblem"])
        self.assertAlmostEqual(
            surface_area(emblem),
            64 * 0.5 * EMBLEM_RADIUS**2 * np.sin(2 * np.pi / 64),
            places=8,
        )
        # 排除甲板上方 2 mm 处的纯视觉圆标。
        split = np.array([face[:, :3] for _, face in pieces
                          if face[:, 2].max() <= xyz[:, 2].max() + 1e-7])
        self.assertAlmostEqual(surface_area(xyz[index[:, :, 0]]), surface_area(split), places=8)
        np.testing.assert_allclose(split.min(axis=(0, 1)), xyz.min(axis=0))
        np.testing.assert_allclose(split.max(axis=(0, 1)), xyz.max(axis=0))
        self.assertEqual([hull_paint(x) for x in (2., .8, 0., -2.)],
                         ["porcelain", "signal", "porcelain", "ocean"])

    def test_derived_world_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "wamv.urdf"
            world = root / "world.sdf"
            model = """<robot name="WAM-V"><link name="wamv/base_link">
<visual><geometry><mesh filename="package://wamv_description/WAM-V-Base.dae"/></geometry></visual>
<collision name="port"/><inertial><mass value="180"/></inertial></link>
<gazebo reference="wamv/base_link"><visual><material/></visual></gazebo>
<gazebo reference="wamv/base_link"><sensor name="lidar"/></gazebo></robot>"""
            scene = (f"<sdf><world><include><uri>{source.as_uri()}</uri><name>wamv</name>"
                     "</include><model name='drifter_10'/></world></sdf>")
            world.write_text(scene)
            source.write_text(model)
            out = root / "replay"
            result = prepare(root, out)
            self.assertEqual(source.read_text(), model)
            self.assertEqual(world.read_text(), scene)
            expected = ET.fromstring(model)
            expected.find("./link/visual/geometry/mesh").set("filename", (out / "patrol.obj").as_uri())
            expected.find("./gazebo/visual").remove(expected.find("./gazebo/visual/material"))
            self.assertEqual(ET.tostring(ET.parse(out / "wamv.urdf").getroot()), ET.tostring(expected))
            self.assertEqual(ET.parse(result).findtext("./world/include/uri"), (out / "wamv.urdf").as_uri())
            self.assertTrue((out / "patrol.mtl").is_file())
            self.assertTrue((out / "patrol.obj").is_file())
            self.assertTrue((out / "emblem.png").is_file())
            self.assertTrue(EMBLEM.is_file())
            self.assertIn("map_Kd emblem.png", (out / "patrol.mtl").read_text(encoding="utf-8"))
            obj_text = (out / "patrol.obj").read_text(encoding="utf-8")
            self.assertIn("usemtl emblem\n", obj_text)
            self.assertIn("\nvt ", obj_text)
            with Image.open(out / "emblem.png") as tex:
                self.assertEqual(tex.size, (EMBLEM_SIZE, EMBLEM_SIZE))
                self.assertEqual(tex.mode, "RGB")
            with self.assertRaises(FileExistsError):
                prepare(root, out)
