# 本地站址规划实验结果整理

## 主对照：一个现网站，新增 K=2–7 站

三块 RadioMap 验证区域 `amsterdam_west`、`barcelona_nw`、`berlin_east`，每区一个固定现网站。三种方法使用相同候选池、站间距约束和最终 Sionna-RT 评价器。`RadioMap` 仅预测候选站 RSS，现网站 RSS 仍取 RT。表格取四个接收高度层全部有效栅格的 `joint_coverage`；这 18 组结果中它与 `sinr_coverage` 完全相同。默认门限为 RSS −100 dBm、SINR 0 dB。三种方法的频点组合均在规划过程中优化。

| 区域 | K | 贪心 | Direct RT：Beam＋1-Swap＋精修 | RadioMap：Beam＋1-Swap＋精修，RT复评 |
|---|---:|---:|---:|---:|
| Amsterdam West | 2 | 33.707 | 34.136 | 34.136 |
| Amsterdam West | 3 | 46.195 | 46.198 | **46.394** |
| Amsterdam West | 4 | 55.006 | **55.016** | 55.000 |
| Amsterdam West | 5 | 59.602 | **59.835** | 59.811 |
| Amsterdam West | 6 | 64.139 | **64.165** | 63.891 |
| Amsterdam West | 7 | 68.356 | **68.371** | 68.371 |
| Barcelona NW | 2 | **24.139** | **24.139** | 24.136 |
| Barcelona NW | 3 | **30.445** | **30.445** | 30.441 |
| Barcelona NW | 4 | **35.268** | **35.268** | 35.264 |
| Barcelona NW | 5 | **39.528** | **39.528** | 39.421 |
| Barcelona NW | 6 | **43.464** | **43.464** | 43.444 |
| Barcelona NW | 7 | 47.156 | **47.383** | 46.467 |
| Berlin East | 2 | 50.669 | **50.670** | 50.665 |
| Berlin East | 3 | **57.876** | **57.876** | 57.347 |
| Berlin East | 4 | 64.896 | **64.919** | 63.123 |
| Berlin East | 5 | 70.437 | **70.458** | 70.285 |
| Berlin East | 6 | 75.296 | **75.316** | 74.884 |
| Berlin East | 7 | 78.765 | **78.775** | 78.357 |

数值单位为百分比；表中三位小数仅用于展示，统计量使用 JSON 原始精度计算。

| 区域 | 贪心均值 | Direct RT 均值 | RadioMap 的 RT 复评均值 | RadioMap−Direct RT |
|---|---:|---:|---:|---:|
| Amsterdam West | 54.501 | 54.620 | 54.601 | −0.019 pp |
| Barcelona NW | 36.667 | 36.705 | 36.529 | −0.176 pp |
| Berlin East | 66.323 | 66.336 | 65.777 | −0.559 pp |
| **18 组总体** | **52.497** | **52.553** | **52.302** | **−0.251 pp** |

Direct RT 相比贪心平均提高 **0.057 pp**；RadioMap 方案相比贪心平均低 **0.195 pp**。RadioMap 与 Direct RT 在 **8/18** 组中选出相同的新增站址集合。Amsterdam West 的 K=7 两者均约 68.371%，且选择了相同的七站集合；差别主要在顺序及扇区频点。最大 RadioMap 落后出现在 Berlin East K=4，约 **−1.796 pp**；最大领先出现在 Amsterdam West K=3，约 **+0.196 pp**。

主对照的 `top_m=16`、`beam_width=3`，包含单站替换和两轮频点精修。18 组平均规划耗时约为 Direct RT **12.67 s/组**、RadioMap **11.31 s/组**；这不包含离线 RT 数据生成，RadioMap 模型推理时间另列于原始 JSON。该对照运行在 RadioMap **验证区域**，其 checkpoint 也由验证数据选择，因此不能写成独立测试集泛化结果。

## 探索性学习基线

以下运行使用相同的三个验证区域与 K=2–7，但属于不同训练/推理实验，不应与主表拼成单一消融表。

| 实验 | 18 组平均联合覆盖率 | 说明 |
|---|---:|---|
| Joint MAPPO 初版 | 28.750% | 联合选址、扇区与频点策略的早期运行 |
| Joint MAPPO v3 | 50.810% | 改进后的联合策略 |
| Joint MAPPO v3 扩展训练 | 50.273% | 训练区域扩至 225；此运行的原始策略结果 |
| v3 扩展策略＋Best-of 采样＋1-opt | 52.435% | 推理搜索后的结果；其配套贪心为 52.511% |

推理搜索将扩展策略的均值从 **50.273%** 提高到 **52.435%**，仍比同一搜索实验中的贪心低 **0.076 pp**。这说明后处理补回了大部分差距，但不能把这部分增益归因于 MAPPO 权重本身。

## 结果解读与论文使用边界

1. 当前可复现的主结论是：在这三个验证区域和单现网站设置下，Direct RT 搜索平均略优于贪心；RadioMap 驱动的同一搜索流程平均接近 Direct RT，但存在明显区域差异。
2. Amsterdam West K=7 可展示 RadioMap 选址接近 RT 选址的成功实例；Berlin East K=4 应作为预测误差影响组合选址的反例讨论。
3. 目前没有来自多块独立 RadioMap test 区域、多个随机种子的最终规划均值与标准差。论文中应将这 18 组标为验证集对照，而非最终泛化性能。

数据来源：`v4_radiomap_random_p0.json`、`radiomap_beam_rt.json`、`joint_rt_mappo.json`、`joint_rt_mappo_v3.json`、`joint_rt_mappo_v3_expanded.json`、`joint_rt_search_full_1opt.json`。逐站址及扇区频点清单见 `initial_site_comparison.md`。
