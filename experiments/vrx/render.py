"""用 Gazebo Ogre2 离屏重放已完成的 VRX 回合，导出带同步航迹的 MP4。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .comm import CommunicationSpec, replay_telemetry
from .garden import BUILD, PREFIX, garden_settings


WIDTH, HEIGHT = 1280, 720


def camera_path(poses, stations=False):
    """缓慢改变相机方位和俯角。保留实测姿态，避免艇体大幅转向引起镜头旋转。"""
    phase = np.linspace(0, 2 * np.pi, len(poses))
    azimuth = (1.55 if stations else 1.05) + 0.6 * np.sin(phase)
    pitch = 0.65 + 0.42 * np.sin(phase)**2 if stations else 0.45 + 0.54 * np.sin(phase)**2
    distance = 30 + 11 * np.sin(phase)**2 if stations else 12 + 22 * np.sin(phase)**2
    x = poses[:, 1] - distance * np.cos(pitch) * np.cos(azimuth)
    y = poses[:, 2] - distance * np.cos(pitch) * np.sin(azimuth)
    return np.column_stack([poses, x, y, distance * np.sin(pitch) + 0.6, pitch - 0.03, azimuth])


def telemetry(data, manifest, stride):
    """从全频真值判定到达，并以选定帧采样。最后一帧保留任务终态。"""
    poses = np.column_stack([data[key] for key in ("time", "x", "y", "z", "roll", "pitch", "yaw")])
    if not np.isfinite(poses).all() or not np.allclose(np.diff(poses[:, 0]), manifest["sample_dt"]):
        raise ValueError("回放数据非有限值或仿真时钟不连续")
    indices = np.arange(0, len(poses), stride)
    if indices[-1] != len(poses) - 1:
        indices = np.append(indices, len(poses) - 1)
    points = np.asarray(manifest["scene"]["waypoints"]).reshape(-1, 2)
    inside = np.linalg.norm(poses[:, None, 1:3] - points, axis=2) <= manifest.get("visit_radius_m", 3.0)
    inside[0] = False  # 对齐评估器，静浮末帧不结算访问。
    comm_raw = manifest["communication"] if "communication" in manifest else manifest["scene"].get("communication")
    spec = CommunicationSpec.from_config(comm_raw)
    if spec is not None and spec.enabled:
        visited, _, _ = replay_telemetry(inside, poses[:, 0] - poses[0, 0], spec, manifest["sample_dt"])
    else:
        visited = np.logical_or.accumulate(inside, axis=0)
    camera = camera_path(poses[indices], bool(manifest.get("stations")))
    return camera, visited[indices], np.hypot(data["vx"], data["vy"])[indices]


def ocean_frames(data, manifest, frames):
    """取与艇体同帧的真实障碍坐标。无漂移的旧回合仍使用原有场景。"""
    ids = manifest.get("drifter_ids", [])
    if manifest.get("flow_mode") != "local_enu":
        if ids:
            raise ValueError("移动场景缺少同步流场")
        return frames, None
    indices = np.searchsorted(data["time"], frames[:, 0])
    moving = data["gazebo_drifter_xy_m"]
    if (data["drifter_ids"].tolist() != ids or moving.shape != (len(data["time"]), len(ids), 2)
            or not np.isfinite(moving).all()):
        raise ValueError("动态障碍编号或帧数与回放不符")
    frames = np.column_stack([frames, moving[indices].reshape(len(indices), 2*len(ids))])
    return frames, (data["current_enu_mps"][indices], data["vortices"][indices])


def draw_track(frames, visited, speed, manifest, stride, ocean=None):
    """绘制北向上的等比例航迹图。圆点为航点，方框为终点，三角形为实测艏向。"""
    scene, sea = manifest["scene"], manifest["sea"]
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    panel, accent = (5, 25, 43, 214), "#70f5cc"
    base = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle((26, 26, 400, 127), 12, fill=panel)
    draw.text((44, 39), "CoEvoPatrol   /   VRX 2.3.2", font=bold, fill=accent)
    radio = scene.get("communication_radius_m")
    note = f"    Radio  {radio:g} m" if radio else ""
    draw.text((44, 96), f"Wave gain  {sea['wave_gain']:g}{note}    Replay  {stride}x", font=font, fill="white")
    draw.rounded_rectangle((1034, 26, 1254, 311), 12, fill=panel)
    scale = 192 / max(manifest["encoder"]["map_size"])

    def point(x, y):
        return 1048 + scale*x, 232 - scale*y

    ids = manifest.get("drifter_ids", [])
    for i, obs in enumerate(scene["obstacles"]):
        if i in ids:
            continue
        x, y, radius = (obs[k] for k in ("x", "y", "radius")) if isinstance(obs, dict) else obs[:3]
        draw.ellipse((*point(x-radius, y+radius), *point(x+radius, y-radius)), fill="#ff9755")
    for station in manifest.get("stations", []):
        u, v = point(station["x"], station["y"])
        if radio:
            r = radio * scale
            draw.ellipse((u-r, v-r, u+r, v+r), outline="#4f918c")
        draw.rectangle((u-2, v-2, u+2, v+2), fill="#ffda6c")
    x, y = point(*(scene.get("goal") or scene["start"]))
    draw.rectangle((x-5, y-5, x+5, y+5), outline="white", width=2)
    track = []
    for i, (frame, done, velocity) in enumerate(zip(frames, visited, speed)):
        layer = base.copy()
        draw = ImageDraw.Draw(layer)
        current = sea["current_mps"] if ocean is None else ocean[0][i]
        draw.text((44, 70), f"Mean wind  {sea['wind_mps']:g} m/s   Current  {math.hypot(*current):.2f} m/s",
                  font=font, fill="white")
        if ocean is not None:
            for cx, cy, radius, edge, clockwise in ocean[1][i]:
                u, v = point(cx, cy)
                # 核半径按地图缩放，弧线方向和长度区分旋向与相对强度。
                angle = np.linspace(0, min(5.8, 2.5+edge), 22) * (1 if clockwise else -1)
                r = scale * radius * np.linspace(0.3, 1, len(angle))
                draw.line(list(zip(u+r*np.cos(angle), v+r*np.sin(angle))), fill="#ae9aff", width=2)
            for index, (cx, cy) in zip(ids, frame[12:].reshape(-1, 2)):
                obs = scene["obstacles"][index]
                radius = obs["radius"] if isinstance(obs, dict) else obs[2]
                draw.ellipse((*point(cx-radius, cy+radius), *point(cx+radius, cy-radius)), fill="#ff5454")
        x, y = point(*frame[1:3])
        track.append((x, y))
        draw.line(track, fill="#6cbfff", width=2)
        for wp, reached in zip(scene["waypoints"], done):
            u, v = point(*wp)
            draw.ellipse((u-4, v-4, u+4, v+4), outline=accent, fill=accent if reached else None, width=2)
        draw.polygon([(x + r*math.cos(frame[6]+a), y - r*math.sin(frame[6]+a))
                      for r, a in ((10, 0), (7, 2.4), (7, -2.4))], fill="white")
        label = "stations" if manifest.get("stations") else "waypoints"
        draw.text((1053, 243), f"{sum(done)} / {len(done)}  {label}", font=bold, fill=accent)
        seconds = frame[0] - frames[0, 0]
        draw.text((1053, 275), f"{seconds:5.1f} s     {velocity:.2f} m/s", font=font, fill="white")
        yield layer


def render(folder, output, stride):
    if stride <= 0:
        raise ValueError("回放倍速须为正整数")
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "vrx_result.json").read_text(encoding="utf-8"))
    for name, key in (("world.sdf", "sdf_sha256"), ("wamv.urdf", "urdf_sha256"),
                      ("coast_waves/model.sdf", "water_sha256"), ("coast_waves/sea.obj", "water_mesh_sha256")):
        if key not in manifest or hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"缺少或不匹配三维回合指纹：{name}")
    with np.load(folder / "gazebo.npz") as data:
        frames, visited, speed = telemetry(data, manifest, stride)
        frames, ocean = ocean_frames(data, manifest, frames)
    if sum(visited[-1]) != len(result["visit_order"]) or set(np.flatnonzero(visited[-1]).tolist()) != set(result["visit_order"]):
        raise ValueError("真值与访问记录不符")
    video = [PREFIX / "bin/ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(1 / manifest["sample_dt"]), "-i", "-",
             "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", "-n"]
    # 未完成的视频和 Gazebo 缓存与原回合隔离，成功后才保留成片。
    with TemporaryDirectory(dir=output.parent) as tmp, TemporaryFile() as poses:
        movie = Path(tmp) / "replay.mp4"
        settings = garden_settings(Path(tmp))
        settings.setdefault("EGL_PLATFORM", "surfaceless")
        np.savetxt(poses, frames, fmt="%.16g")
        poses.seek(0)
        cmd = [BUILD / "vrx_render", folder.resolve() / "world.sdf", str(WIDTH), str(HEIGHT)]
        cmd.extend(f"drifter_{i}" for i in manifest.get("drifter_ids", []))
        with subprocess.Popen(cmd, stdin=poses, stdout=subprocess.PIPE, env=settings) as camera, \
                subprocess.Popen([*video, movie], stdin=subprocess.PIPE) as encoder:
            for layer in draw_track(frames, visited, speed, manifest, stride, ocean):
                rgb = camera.stdout.read(WIDTH * HEIGHT * 3)
                if len(rgb) != WIDTH * HEIGHT * 3:
                    raise RuntimeError("Gazebo 渲染中断")
                frame = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb)
                frame.paste(layer, mask=layer)
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if camera.stdout.read(1) or camera.wait() or encoder.wait():
                raise RuntimeError("Gazebo 或 FFmpeg 异常退出")
        output.hardlink_to(movie)
    print(f"已保存 {len(frames)} 帧至 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--speed", type=int, default=6, help="回放倍速，1 时使用全部 20 Hz 遥测")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.episode, args.output or args.episode / "replay.mp4", args.speed)


if __name__ == "__main__":
    main()
