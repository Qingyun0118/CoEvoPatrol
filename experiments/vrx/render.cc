// 用 Gazebo RenderUtil 和 VRX 原生波面着色器重放实测六自由度位姿。
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <gz/rendering/Camera.hh>
#include <gz/rendering/Image.hh>
#include <gz/rendering/Scene.hh>
#include <gz/rendering/Visual.hh>
#include <gz/sim/EventManager.hh>
#include <gz/sim/Server.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/Visual.hh>
#include <gz/sim/rendering/Events.hh>
#include <gz/sim/rendering/RenderUtil.hh>
#include <gz/plugin/Loader.hh>

namespace sim = gz::sim;
namespace comp = sim::components;

class Playback final : public sim::System, public sim::ISystemPreUpdate {
 public:
  Playback(int w, int h) : width(w), height(h) {}

  // 只运行一个暂停的仿真步，全部渲染操作留在同一线程。
  void PreUpdate(const sim::UpdateInfo &info, sim::EntityComponentManager &ecm) override {
    sim::RenderUtil render;
    render.SetEngineName("ogre2");
    render.SetHeadlessRendering(true);
    render.Init();
    auto scene = render.Scene();
    if (!scene)
      throw std::runtime_error("Ogre2 初始化失败");
    render.UpdateFromECM(info, ecm);
    render.Update();
    auto model = ecm.EntityByComponents(comp::Model(), comp::Name("wamv"));
    auto ship = render.SceneManager().NodeById(model);
    std::vector<gz::rendering::NodePtr> moving;
    for (const auto &name : drifters) {
      auto id = ecm.EntityByComponents(comp::Model(), comp::Name(name));
      auto node = render.SceneManager().NodeById(id);
      if (!node)
        throw std::runtime_error("找不到漂移障碍 " + name);
      moving.push_back(node);
    }
    auto water = ecm.EntityByComponents(comp::Visual(), comp::Name("wave_visual"));
    auto plugin = ecm.Component<comp::VisualPlugin>(water);
    if (!ship || !plugin)
      throw std::runtime_error("未找到 WAM-V 或 VRX 波面");
    sim::EventManager events;
    gz::plugin::Loader loader;
    auto dir = std::filesystem::canonical("/proc/self/exe").parent_path();
    loader.LoadLib((dir / "libWaveVisual.so").string());
    auto wave = loader.Instantiate("vrx::WaveVisual");
    if (!wave)
      throw std::runtime_error("无法加载 VRX 波面插件");
    wave->QueryInterface<sim::ISystemConfigure>()->Configure(water, plugin->Data(), ecm, events);
    auto pre = wave->QueryInterface<sim::ISystemPreUpdate>();
    auto camera = scene->CreateCamera("patrol");
    camera->SetImageWidth(width);
    camera->SetImageHeight(height);
    camera->SetAspectRatio(static_cast<double>(width) / height);
    camera->SetHFOV(1.04);
    camera->SetNearClipPlane(0.12);
    camera->SetFarClipPlane(2000);
    camera->SetAntiAliasing(2);
    scene->RootVisual()->AddChild(camera);
    auto image = camera->CreateImage();
    if (image.MemorySize() != static_cast<unsigned>(width * height * 3))
      throw std::runtime_error("相机未输出 RGB8");
    sim::UpdateInfo frame;
    double t, x, y, z, roll, pitch, yaw, cx, cy, cz, cp, ca;
    while (std::cin >> t >> x >> y >> z >> roll >> pitch >> yaw >> cx >> cy >> cz >> cp >> ca) {
      frame.simTime = std::chrono::nanoseconds(std::llround(t * 1e9));
      pre->PreUpdate(frame, ecm);
      events.Emit<sim::events::SceneUpdate>();
      ship->SetWorldPose({x, y, z, roll, pitch, yaw});
      for (auto &node : moving) {
        double ox, oy;
        if (!(std::cin >> ox >> oy))
          throw std::runtime_error("漂移障碍回放帧不完整");
        node->SetWorldPose({ox, oy, 0, 0, 0, 0});
      }
      camera->SetWorldPose({cx, cy, cz, 0, cp, ca});
      camera->Capture(image);
      std::cout.write(static_cast<const char *>(image.Data()), image.MemorySize()).flush();
      if (!std::cout)
        break;
      ++frames;
    }
    scene->DestroySensor(camera);
    camera.reset();
    scene.reset();
    render.Destroy();
  }
  int width, height, frames = 0;
  std::vector<std::string> drifters;
};

int main(int argc, char **argv) {
  if (argc < 4)
    return 1;
  sim::ServerConfig config;
  config.SetSdfFile(argv[1]);
  sim::Server server(config);
  auto playback = std::make_shared<Playback>(std::stoi(argv[2]), std::stoi(argv[3]));
  playback->drifters.assign(argv + 4, argv + argc);
  if (!server.AddSystem(playback).value_or(false) || !server.RunOnce(true))
    return 2;
  return playback->frames > 0 ? 0 : 3;
}
