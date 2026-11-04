# 八途径点固定诊断场景

三类各10例，统一8途径点/20障碍/8涡旋，闭环返回(5,5)，2000控制步。

`test.json`为evaluate_suite兼容的version1套件；完整动力学任务参数在env，固定布局和初始艏向在cases[].scene，感知随机性由case.seed复现。

order以欧氏最近邻相对最短巡回多走至少20%筛选；turn使用自然名义前缀的转角/距离比分档；detour使用A*路径比和左右绕行分档。所有筛选只用几何，不读取模型表现。

复合岛内部圆障碍中心距至少8.5m，物理圆不重叠，但放松随机布局的额外净空。外绕净宽按障碍膨胀(船体半径+1m)后的复合岛与补充障碍及船体中心边界的最小距离核验，至少30m；随机训练规则未变。

见证前缀是名义几何次序，不强制决策器沿此前缀；不注入中途速度、推力或艏向，不把A*路径作为控制中间目标。真实控制可达性和代价改善需在新模型完成后另外测量。本次未进行模型评估。

复现：`python -m experiments.decision_pipeline.design_scenarios`；只核验：追加`--verify-only`。图默认保存Results/scenario_design/patrol8_20_8，PNG与SVG各30张。

| 场景 | 种子 | 类别 | 机制参数 |
|---|---:|---|---:|
| order_01 | 40000 | order | 1.2838 |
| order_02 | 40001 | order | 1.2468 |
| order_03 | 40002 | order | 1.2628 |
| order_04 | 40003 | order | 1.2579 |
| order_05 | 40004 | order | 1.2055 |
| order_06 | 40005 | order | 1.3285 |
| order_07 | 40006 | order | 1.3271 |
| order_08 | 40007 | order | 1.2156 |
| order_09 | 40008 | order | 1.2019 |
| order_10 | 40009 | order | 1.2401 |
| turn_01 | 40010 | turn | 97.1386 |
| turn_02 | 40011 | turn | 104.6034 |
| turn_03 | 40012 | turn | 116.9582 |
| turn_04 | 40013 | turn | 110.9740 |
| turn_05 | 40014 | turn | 137.0306 |
| turn_06 | 40015 | turn | 149.2797 |
| turn_07 | 40016 | turn | 150.0088 |
| turn_08 | 40017 | turn | 164.7023 |
| turn_09 | 40018 | turn | 169.4834 |
| turn_10 | 40019 | turn | 168.2741 |
| detour_01 | 40020 | detour | 1.2250 |
| detour_02 | 40021 | detour | 1.2248 |
| detour_03 | 40022 | detour | 1.3755 |
| detour_04 | 40023 | detour | 1.3752 |
| detour_05 | 40024 | detour | 1.5250 |
| detour_06 | 40025 | detour | 1.5250 |
| detour_07 | 40026 | detour | 1.7008 |
| detour_08 | 40027 | detour | 1.6994 |
| detour_09 | 40028 | detour | 1.9017 |
| detour_10 | 40029 | detour | 1.9010 |
