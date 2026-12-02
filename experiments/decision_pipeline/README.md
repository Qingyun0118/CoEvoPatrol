# 历史静态实验目录说明（已于 Clear-Redesign 迁移至全动态海洋基准）

> **注意**：原静态海流场的独立预训练配置（`pretrain.json`、`finetune_*.json`）、静态任务配置及 30 例静态固定诊断场景（`scenarios/`）已按 `Clear-Redesign` 全动态海洋基准重构要求清理退役，不再作为当前实验入口。

## 当前有效全动态基准入口

全部场景现统一升级为**全向随机动态背景流 + 全涡旋平流漂移 + 50% 静态岛礁 / 50% 随流漂移障碍 + 刚体弹性碰撞与损耗瘫痪（`visit_radius = 3.0 m`）**，请使用 [experiments/dynamic_benchmark/](../dynamic_benchmark/) 下的统一入口：

```bash
# 1. 生成并校验全部 5 大全动态场景套件（core / structured / scale / ood / continual）
python -m experiments.dynamic_benchmark.suites

# 2. 运行动态 single_leg 预训练（Scheme B）
python -m experiments.dynamic_benchmark.run_baselines --pretrain-only --pretrain-strategy scheme_b --device cuda

# 3. 复用预训练模型运行 7 大 Liu TVT 外部基线微调与 5 大套件评估
python -m experiments.dynamic_benchmark.run_baselines \
  --pretrained <dynamic single_leg best.pt> --device cuda

# 4. 独立单航段 / 八点全动态规范任务配置位于：
#    experiments/dynamic_benchmark/configs/dynamic_single_leg.json
#    experiments/dynamic_benchmark/configs/dynamic_patrol8.json
```

本目录当前仅保留 `design_scenarios.py` 中的几何构型与净空核验辅助函数，供 [experiments/dynamic_benchmark/suites.py](../dynamic_benchmark/suites.py) 生成全动态结构化绕行（`detour`）场景时复用。
