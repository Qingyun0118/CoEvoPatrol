"""VRX 海况。将同一组物理参数写入艇体、世界和可视水面。"""

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET


VRX = Path(__file__).resolve().parents[2] / "vrx-2.3.2"
PHYSICS_DT = 0.01
SETTLE_STEPS = 80
START_TIME = SETTLE_STEPS * 0.05


def write_water_mesh(path):
    """任务区用 2 m 网格采样波面，远处稀疏延伸至原 VRX 海面边缘，保持相同 UV 比例。"""
    # 原 waterlow.dae 在 200 m 巡航区的顶点间距为 18.75 m，会混叠周期 5 s 的短波分量。
    axis = [-3000, -1000, -400, -160, -80, -60, *range(-40, 241, 2), 260, 280, 360, 600, 1200, 3000]
    n = len(axis)
    with path.open("w", encoding="utf-8") as mesh:
        print("o sea\nvn 0 0 1", file=mesh)
        for y in axis:
            for x in axis:
                print(f"v {x} {y} 0\nvt {0.5 + x/6000:.8f} {0.5 + y/6000:.8f}", file=mesh)
        for j in range(n-1):
            for i in range(n-1):
                k = 1 + j*n + i
                a, b, c, d = (f"{v}/{v}/1" for v in (k, k+1, k+n+1, k+n))
                print(f"f {a} {b} {c}\nf {a} {c} {d}", file=mesh)


@dataclass(frozen=True)
class Sea:
    """流速按东、北分量给定，风与浪的角度均为从东向北逆时针的传播方向。"""

    current_mps: tuple[float, float] = (0.0, 0.0)
    wind_mps: float = 0.0
    wind_deg: float = 0.0
    gust_mps: float = 0.0
    gust_tau_s: float = 2.0
    wind_seed: int = 10
    wave_gain: float = 0.0
    wave_period_s: float = 5.0
    wave_deg: float = 0.0

    def __post_init__(self):
        if not isinstance(self.current_mps, (tuple, list)) or len(self.current_mps) != 2:
            raise ValueError("海流须为二维向量")
        values = (*self.current_mps, self.wind_mps, self.wind_deg, self.gust_mps,
                  self.gust_tau_s, self.wave_gain, self.wave_period_s, self.wave_deg)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError("所有海况参数均须为有限实数")
        if min(self.wind_mps, self.gust_mps, self.wave_gain) < 0 or min(self.gust_tau_s, self.wave_period_s) <= 0:
            raise ValueError("风速、阵风幅度、波谱增益须非负，时间常数和周期须为正")
        if type(self.wind_seed) is not int or not 0 < self.wind_seed < 2**32:
            raise ValueError("VRX 风场种子须为非零 uint32")
        # USVWind 显式积分的一阶阵风滤波器要求 |1 - dt/tau| < 1。
        if self.gust_mps and self.gust_tau_s <= PHYSICS_DT / 2:
            raise ValueError("阵风时间常数须大于物理步长的一半")
        object.__setattr__(self, "current_mps", tuple(self.current_mps))

    def configure_wave(self, plugin):
        """物理浮筒与着色器均采用相同的三分量 Pierson–Moskowitz 波谱。"""
        ET.SubElement(plugin, "start_time").text = str(START_TIME)
        field = plugin.find("wavefield")
        wave = field.find("wave")
        if wave is None:
            wave = ET.SubElement(field, "wave")
        wave.clear()
        for key, value in dict(model="PMS", number=3, scale=1.1, angle=0.4, steepness=0,
                               gain=self.wave_gain, period=self.wave_period_s, tau=2.0,
                               direction=math.radians(self.wave_deg)).items():
            ET.SubElement(wave, key).text = str(value)

    def write_ship(self, template, path, current_topic=None):
        """逐回合生成 URDF，避免并行任务改动共享模板。"""
        tree = ET.parse(template)
        surfaces = tree.findall(".//plugin[@name='vrx::Surface']")
        drag = tree.find(".//plugin[@name='vrx::SimpleHydrodynamics']")
        if len(surfaces) != 2 or drag is None:
            raise ValueError("WAM-V 缺少双浮筒或水动力插件")
        for surface in surfaces:
            self.configure_wave(surface)
        ET.SubElement(drag, "start_time").text = str(START_TIME)
        east, north = self.current_mps
        ET.SubElement(drag, "current_world").text = f"{east} {north} 0"
        if current_topic:
            ET.SubElement(drag, "current_topic").text = current_topic
        tree.write(path, encoding="utf-8", xml_declaration=True)

    def add_wind(self, world):
        if not (self.wind_mps or self.gust_mps):
            return
        plugin = ET.SubElement(world, "plugin", filename="libUSVWind.so", name="vrx::USVWind")
        obj = ET.SubElement(plugin, "wind_obj")
        ET.SubElement(obj, "name").text = "wamv"
        ET.SubElement(obj, "link_name").text = "wamv/base_link"
        ET.SubElement(obj, "coeff_vector").text = "0.5 0.5 0.33"
        for key, value in dict(start_time=START_TIME, wind_direction=self.wind_deg,
                               wind_mean_velocity=self.wind_mps, var_wind_gain_constants=self.gust_mps,
                               var_wind_time_constants=self.gust_tau_s, random_seed=self.wind_seed).items():
            ET.SubElement(plugin, key).text = str(value)

    def add_water(self, world, directory):
        """保持局部网格与世界原点重合。仅引用 VRX 本地资源，无 Fuel 请求。"""
        source = VRX / "vrx_gz/models/coast_waves"
        water = directory / "coast_waves"
        water.mkdir()
        for item in ("materials", "model.config"):
            (water / item).symlink_to(source / item)
        tree = ET.parse(source / "model.sdf")
        visual = tree.find(".//visual")
        write_water_mesh(water / "sea.obj")
        visual.find("geometry/mesh/uri").text = "sea.obj"
        self.configure_wave(visual.find("plugin"))
        tree.write(water / "model.sdf", encoding="utf-8", xml_declaration=True)
        ET.SubElement(ET.SubElement(world, "include"), "uri").text = water.resolve().as_uri()
