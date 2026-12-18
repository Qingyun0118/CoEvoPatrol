// 在单独进程中同步步进 Garden。Python 推理时仿真时钟停止，不丢控制周期。
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <cstdlib>
#include <functional>
#include <gz/msgs/laserscan.pb.h>
#include <thread>
#include <vector>

#include <gz/msgs/double.pb.h>
#include <gz/msgs/vector3d.pb.h>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/Server.hh>
#include <gz/sim/System.hh>
#include <gz/sim/components/Collision.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/transport/Node.hh>

namespace sim = gz::sim;
namespace comp = sim::components;

// 漂移轨迹由项目的外生海洋模型求解，艇撞击后不得改变下一物理步的外生轨迹。
struct Drifter {
  explicit Drifter(const std::string &id) : name(id) {}
  std::string name;
  sim::Model model;
  sim::Link body;
  gz::math::Vector3d from, to, measured;
};

// 在物理求解后采集艇体世界系状态和接触，排除障碍物之间的接触。
class Telemetry final : public sim::System, public sim::ISystemPreUpdate,
                        public sim::ISystemPostUpdate {
 public:
  void PreUpdate(const sim::UpdateInfo &, sim::EntityComponentManager &ecm) override {
    if (link.Entity() == sim::kNullEntity) {
      link = sim::Link(ecm.EntityByComponents(comp::Name("wamv/base_link")));
      if (!link.Valid(ecm))
        return;
      link.EnableVelocityChecks(ecm);
      auto ship = sim::topLevelModel(link.Entity(), ecm);
      for (const auto id : ecm.EntitiesByComponents(comp::Collision()))
        if (sim::topLevelModel(id, ecm) == ship)
          ecm.CreateComponent(id, comp::ContactSensorData());
      for (auto &d : drifters) {
        d.model = sim::Model(ecm.EntityByComponents(comp::Model(), comp::Name(d.name)));
        d.body = sim::Link(d.model.LinkByName(ecm, "body"));
        if (!d.body.Valid(ecm))
          throw std::runtime_error("缺少漂移障碍物 " + d.name);
        d.from = sim::worldPose(d.model.Entity(), ecm).Pos();
      }
    }
    // 每个 50 ms 窗口内按 5 个 DART 步同步位置与接触速度。单连杆始终保持零姿态。
    for (auto &d : drifters) {
      const auto delta = d.to - d.from;
      auto start = d.from + delta * (substep / 5.0);
      d.model.SetWorldPoseCmd(ecm, {start, gz::math::Quaterniond::Identity});
      d.body.SetLinearVelocity(ecm, delta / 0.05);
      d.body.SetAngularVelocity(ecm, gz::math::Vector3d::Zero);
    }
    ++substep;
  }

  void PostUpdate(const sim::UpdateInfo &info, const sim::EntityComponentManager &ecm) override {
    if (!link.Valid(ecm))
      return;
    const auto p = link.WorldPose(ecm);
    const auto v = link.WorldLinearVelocity(ecm);
    const auto w = link.WorldAngularVelocity(ecm);
    if (!p || !v || !w)
      return;
    pose = *p;
    linear = *v;
    angular = *w;
    time = std::chrono::duration<double>(info.simTime).count();
    for (auto &d : drifters)
      d.measured = sim::worldPose(d.model.Entity(), ecm).Pos();
    ecm.Each<comp::ContactSensorData>([&](const sim::Entity &, const auto *data) {
      contact |= data->Data().contact_size() > 0;
      return !contact;
    });
  }

  sim::Link link;
  gz::math::Pose3d pose;
  gz::math::Vector3d linear, angular;
  double time = 0;
  bool contact = false;
  int substep = 0;
  std::vector<Drifter> drifters;
};

int main(int argc, char **argv) {
  if (argc < 2)
    return 1;
  sim::ServerConfig config;
  config.SetSdfFile(argv[1]);
  const char *lidar = std::getenv("COEVO_LIDAR_TOPIC");
  if (lidar)
    config.SetHeadlessRendering(true);
  sim::Server server(config);
  server.SetUpdatePeriod(std::chrono::nanoseconds(0));
  auto state = std::make_shared<Telemetry>();
  // 第三个参数是可选的局地流速话题，后接各移动模型名。
  for (int i = 3; i < argc; ++i)
    state->drifters.emplace_back(argv[i]);
  if (!server.AddSystem(state).value_or(false))
    return 2;
  // 渲染线程独立出帧，只转发最近一帧的原始量程与传感器时间戳。
  std::mutex scanMutex;
  gz::msgs::LaserScan scan;
  gz::transport::Node node;
  if (lidar) {
    std::function<void(const gz::msgs::LaserScan &)> receive =
        [&](const gz::msgs::LaserScan &msg) {
          std::lock_guard<std::mutex> guard(scanMutex);
          scan = msg;
        };
    if (!node.Subscribe(lidar, receive))
      return 10;
  }
  auto left = node.Advertise<gz::msgs::Double>("/wamv/thrusters/left/thrust");
  auto right = node.Advertise<gz::msgs::Double>("/wamv/thrusters/right/thrust");
  gz::transport::Node::Publisher flow;
  if (argc > 2)
    flow = node.Advertise<gz::msgs::Vector3d>(argv[2]);
  auto ready = [&]() {
    return left.HasConnections() && right.HasConnections() && (argc == 2 || flow.HasConnections());
  };
  for (int i = 0; i < 200 && !ready(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  if (!ready()) {
    std::cerr << "未连接到 WAM-V 推进器或局地海流插件" << std::endl;
    return 3;
  }

  // 通过原生 Thruster 话题下发牛顿值。每次返回 5 个 10 ms 物理步后的状态。
  // Garden 的普通 Publish 会把本进程的订阅回调排入异步队列。
  // PublishRaw 在调用线程内分发给本地 Thruster，确保两桨都在同一物理步生效。
  auto setThrust = [](auto &publisher, double newtons) {
    gz::msgs::Double msg;
    msg.set_data(newtons);
    return publisher.PublishRaw(msg.SerializeAsString(), msg.GetTypeName());
  };
  double l, r;
  while (std::cin >> l >> r) {
    if (!std::isfinite(l) || !std::isfinite(r) || l < -500 || r < -500 || l > 1000 || r > 1000)
      return 4;
    if (argc > 2) {
      double x, y;
      if (!(std::cin >> x >> y) || !std::isfinite(x) || !std::isfinite(y))
        return 7;
      gz::msgs::Vector3d msg;
      msg.set_x(x);
      msg.set_y(y);
      if (!flow.PublishRaw(msg.SerializeAsString(), msg.GetTypeName()))
        return 8;
      for (auto &d : state->drifters) {
        if (!(std::cin >> x >> y) || !std::isfinite(x) || !std::isfinite(y))
          return 9;
        d.from = d.to;
        d.to.Set(x, y, 0.0);
      }
    }
    if (!setThrust(left, l) || !setThrust(right, r))
      return 6;
    state->contact = false;
    state->substep = 0;
    if (!server.Run(true, 5, false) || state->time <= 0)
      return 5;
    const auto &pos = state->pose.Pos();
    const auto &rot = state->pose.Rot();
    std::cout << std::setprecision(17) << "VRX " << state->time << " "
              << pos.X() << " " << pos.Y() << " " << pos.Z() << " "
              << rot.Roll() << " " << rot.Pitch() << " " << rot.Yaw() << " "
              << state->linear.X() << " " << state->linear.Y() << " "
              << state->angular.Z() << " " << state->contact;
    for (const auto &d : state->drifters)
      std::cout << " " << d.measured.X() << " " << d.measured.Y();
    gz::msgs::LaserScan frame;
    if (lidar) {
      std::lock_guard<std::mutex> guard(scanMutex);
      frame.Swap(&scan);
      const auto &stamp = frame.header().stamp();
      std::cout << " " << stamp.sec() + stamp.nsec() * 1e-9
                << " " << frame.count() << " " << frame.vertical_count()
                << " " << frame.angle_min() << " " << frame.angle_step()
                << " " << frame.vertical_angle_min() << " " << frame.vertical_angle_step();
    }
    std::cout << '\n';
    if (frame.ranges_size()) {
      if (frame.count() * frame.vertical_count() != static_cast<unsigned>(frame.ranges_size()))
        return 11;
      std::cout.write(reinterpret_cast<const char *>(frame.ranges().data()),
                      frame.ranges_size() * sizeof(double));
    }
    std::cout.flush();
  }
  setThrust(left, 0);
  setThrust(right, 0);
}
