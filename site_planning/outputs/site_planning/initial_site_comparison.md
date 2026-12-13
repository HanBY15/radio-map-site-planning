# 单现网站新增 K=2～7 站：站址与频点对照

三块 RadioMap 验证区域，每区一个现网站。三条方法使用相同的现网站、候选集合和 RT 评价器。
RadioMap 只预测候选站传播图，现网站仍使用 RT；后面的覆盖率表将最终方案放入 RT 评价器复评。
贪心结果来自 `v4_radiomap_random_p0.json`，两条 Beam 结果来自 `radiomap_beam_rt.json`。

## 自制三扇区数据集上的 RadioMap 训练结果



| 训练记录 | 与规划实验的关系 | Epoch | 耗时 (h) | 最优验证零观测损失 | 零观测 RMSE | 零观测 MAE | 零观测 PSNR (dB) | 稀疏观测 RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| three_sector_planning_zero | 独立参考训练，未用于本次规划 | 50 | 6.18 | 0.01806 | 0.1417 | 0.0523 | 16.98 | 0.1419 |
| three_sector_planning_finetune | **本次规划使用的 checkpoint** | 20 | 2.55 | 0.01826 | 0.1424 | 0.0544 | 16.93 | 0.1427 |

本次规划实际加载 `/sdb/hby2024/site_planning/outputs/three_sector_planning_finetune/best.pt`（epoch 20）。该训练从 `/home/hby2024/radio_unfolding/outputs/three_sector_baseline/best.pt` 初始化权重；上表的独立参考训练 `three_sector_planning_zero` 不是这里记录的初始化 checkpoint。
训练设置：六次共享参数展开、物理 RSS 初值、四通道几何输入、`train_mode=zero`、`validity_mode=geometry`，RSS 归一化范围为 [−160, −30] dBm。RMSE、MAE 和损失在归一化 RSS 的有效栅格上计算。
表中的“稀疏观测”是同一零观测训练模型在稀疏输入下的验证诊断，本次站址规划推理并未输入候选站的采样 RSS。

| 接收高度层 | 零观测 RMSE | 零观测 MAE | 零观测 PSNR (dB) |
|---:|---:|---:|---:|
| 0 | 0.1334 | 0.0488 | 17.50 |
| 1 | 0.1322 | 0.0473 | 17.58 |
| 2 | 0.1426 | 0.0545 | 16.92 |
| 3 | 0.1573 | 0.0652 | 16.07 |

训练来源：`../three_sector_planning_finetune/summary.json`、`../three_sector_planning_finetune/metrics.jsonl`、`radiomap_beam_rt.json`；区域划分见 `v4_radiomap_split.json`。


## SINR 覆盖率（%）

| 区域 | K | 贪心 | Sionna-RT Beam | RadioMap Beam（RT复评） |
|---|---:|---:|---:|---:|
| amsterdam_west | 2 | 33.707 | 34.136 | 34.136 |
| amsterdam_west | 3 | 46.195 | 46.198 | 46.394 |
| amsterdam_west | 4 | 55.006 | 55.016 | 55.000 |
| amsterdam_west | 5 | 59.602 | 59.835 | 59.811 |
| amsterdam_west | 6 | 64.139 | 64.165 | 63.891 |
| amsterdam_west | 7 | 68.356 | 68.371 | 68.371 |
| barcelona_nw | 2 | 24.139 | 24.139 | 24.136 |
| barcelona_nw | 3 | 30.445 | 30.445 | 30.441 |
| barcelona_nw | 4 | 35.268 | 35.268 | 35.264 |
| barcelona_nw | 5 | 39.528 | 39.528 | 39.421 |
| barcelona_nw | 6 | 43.464 | 43.464 | 43.444 |
| barcelona_nw | 7 | 47.156 | 47.383 | 46.467 |
| berlin_east | 2 | 50.669 | 50.670 | 50.665 |
| berlin_east | 3 | 57.876 | 57.876 | 57.347 |
| berlin_east | 4 | 64.896 | 64.919 | 63.123 |
| berlin_east | 5 | 70.437 | 70.458 | 70.285 |
| berlin_east | 6 | 75.296 | 75.316 | 74.884 |
| berlin_east | 7 | 78.765 | 78.775 | 78.357 |

## 全部选点与配频

格式为 `站点(扇区0/1/2的频点编号)`；编号 0、1、2 表示三个频点，未提供实际中心频率。

| 区域 | K | 方法 | 新增站址与三扇区频点 |
|---|---:|---|---|
| amsterdam_west | 2 | 贪心 | roof_20(011), roof_23(022) |
| amsterdam_west | 2 | Sionna-RT Beam＋1-Swap＋精修 | roof_12(012), roof_23(021) |
| amsterdam_west | 2 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_12(012), roof_23(012) |
| amsterdam_west | 3 | 贪心 | roof_20(011), roof_23(022), roof_15(120) |
| amsterdam_west | 3 | Sionna-RT Beam＋1-Swap＋精修 | roof_20(011), roof_15(102), roof_23(120) |
| amsterdam_west | 3 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_12(012), roof_23(012), roof_15(012) |
| amsterdam_west | 4 | 贪心 | roof_20(011), roof_23(022), roof_15(120), roof_19(120) |
| amsterdam_west | 4 | Sionna-RT Beam＋1-Swap＋精修 | roof_20(011), roof_15(120), roof_23(120), roof_19(102) |
| amsterdam_west | 4 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_20(012), roof_23(012), roof_15(012), roof_19(201) |
| amsterdam_west | 5 | 贪心 | roof_20(011), roof_23(022), roof_15(120), roof_19(120), roof_12(102) |
| amsterdam_west | 5 | Sionna-RT Beam＋1-Swap＋精修 | roof_13(012), roof_23(120), roof_15(102), roof_19(210), roof_12(102) |
| amsterdam_west | 5 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_12(012), roof_23(012), roof_15(210), roof_19(021), roof_13(120) |
| amsterdam_west | 6 | 贪心 | roof_20(011), roof_23(022), roof_15(120), roof_19(120), roof_12(102), roof_24(201) |
| amsterdam_west | 6 | Sionna-RT Beam＋1-Swap＋精修 | roof_20(011), roof_23(120), roof_15(102), roof_19(120), roof_12(102), roof_24(120) |
| amsterdam_west | 6 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_20(012), roof_23(012), roof_15(012), roof_19(201), roof_12(210), roof_13(120) |
| amsterdam_west | 7 | 贪心 | roof_20(011), roof_23(022), roof_15(120), roof_19(120), roof_12(102), roof_24(201), roof_13(100) |
| amsterdam_west | 7 | Sionna-RT Beam＋1-Swap＋精修 | roof_20(011), roof_23(022), roof_15(102), roof_19(120), roof_12(102), roof_24(012), roof_13(100) |
| amsterdam_west | 7 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_20(012), roof_23(012), roof_15(012), roof_19(201), roof_12(210), roof_13(120), roof_24(012) |
| barcelona_nw | 2 | 贪心 | road_30(012), road_32(020) |
| barcelona_nw | 2 | Sionna-RT Beam＋1-Swap＋精修 | road_30(012), road_32(020) |
| barcelona_nw | 2 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(012), road_32(021) |
| barcelona_nw | 3 | 贪心 | road_30(012), road_32(020), road_39(011) |
| barcelona_nw | 3 | Sionna-RT Beam＋1-Swap＋精修 | road_30(012), road_32(020), road_39(011) |
| barcelona_nw | 3 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(012), road_32(021), road_39(012) |
| barcelona_nw | 4 | 贪心 | road_30(012), road_32(020), road_39(011), roof_0(100) |
| barcelona_nw | 4 | Sionna-RT Beam＋1-Swap＋精修 | road_30(012), road_32(020), road_39(011), roof_0(100) |
| barcelona_nw | 4 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(012), road_32(021), road_39(012), roof_0(021) |
| barcelona_nw | 5 | 贪心 | road_30(012), road_32(020), road_39(011), roof_0(100), roof_20(001) |
| barcelona_nw | 5 | Sionna-RT Beam＋1-Swap＋精修 | road_30(012), road_32(020), road_39(011), roof_0(100), roof_20(001) |
| barcelona_nw | 5 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(012), road_32(021), road_39(012), roof_0(021), roof_5(102) |
| barcelona_nw | 6 | 贪心 | road_30(012), road_32(020), road_39(011), roof_0(100), roof_20(001), roof_15(120) |
| barcelona_nw | 6 | Sionna-RT Beam＋1-Swap＋精修 | road_30(012), road_32(020), road_39(011), roof_0(100), roof_20(001), roof_15(120) |
| barcelona_nw | 6 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(012), road_32(021), road_39(012), roof_0(021), roof_5(102), roof_24(012) |
| barcelona_nw | 7 | 贪心 | road_30(012), road_32(020), road_39(011), roof_0(100), roof_20(001), roof_15(120), roof_5(001) |
| barcelona_nw | 7 | Sionna-RT Beam＋1-Swap＋精修 | road_30(012), road_32(020), road_39(011), roof_0(200), roof_24(001), roof_15(210), roof_5(001) |
| barcelona_nw | 7 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(012), road_32(021), road_39(012), roof_0(021), roof_5(102), roof_24(012), road_47(012) |
| berlin_east | 2 | 贪心 | roof_16(012), roof_0(210) |
| berlin_east | 2 | Sionna-RT Beam＋1-Swap＋精修 | roof_0(012), roof_16(021) |
| berlin_east | 2 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_16(012), roof_0(012) |
| berlin_east | 3 | 贪心 | roof_16(012), roof_0(210), roof_6(021) |
| berlin_east | 3 | Sionna-RT Beam＋1-Swap＋精修 | roof_16(012), roof_0(210), roof_6(021) |
| berlin_east | 3 | RadioMap Beam＋1-Swap＋精修；RT复评 | road_30(021), roof_0(201), roof_9(012) |
| berlin_east | 4 | 贪心 | roof_16(012), roof_0(210), roof_6(021), roof_25(120) |
| berlin_east | 4 | Sionna-RT Beam＋1-Swap＋精修 | roof_16(201), roof_0(201), roof_25(120), roof_6(201) |
| berlin_east | 4 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_16(012), roof_0(012), roof_15(021), roof_21(102) |
| berlin_east | 5 | 贪心 | roof_16(012), roof_0(210), roof_6(021), roof_25(120), roof_21(021) |
| berlin_east | 5 | Sionna-RT Beam＋1-Swap＋精修 | roof_16(201), roof_0(201), roof_25(120), roof_6(201), roof_21(021) |
| berlin_east | 5 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_16(012), roof_0(012), road_30(120), roof_21(102), roof_6(021) |
| berlin_east | 6 | 贪心 | roof_16(012), roof_0(210), roof_6(021), roof_25(120), roof_21(021), roof_17(012) |
| berlin_east | 6 | Sionna-RT Beam＋1-Swap＋精修 | roof_16(201), roof_0(201), roof_25(120), roof_6(201), roof_21(021), roof_17(120) |
| berlin_east | 6 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_5(021), roof_0(012), road_30(201), roof_21(102), roof_6(201), roof_9(012) |
| berlin_east | 7 | 贪心 | roof_16(012), roof_0(210), roof_6(021), roof_25(120), roof_21(021), roof_17(012), roof_20(212) |
| berlin_east | 7 | Sionna-RT Beam＋1-Swap＋精修 | roof_16(210), roof_0(210), roof_25(120), roof_6(120), roof_21(021), roof_17(021), roof_20(020) |
| berlin_east | 7 | RadioMap Beam＋1-Swap＋精修；RT复评 | roof_5(021), roof_0(012), road_30(201), roof_21(102), roof_6(201), roof_9(012), roof_20(102) |

## 栅格覆盖示例

![barcelona_nw K=7 三方法地面层频点覆盖](./coverage_frequency_barcelona_nw_k7.png)

图示为最低高度层，颜色表示达标栅格所选服务扇区的频点；白色为评价区外，灰色为未达标。
黑色叉号标出现网站 Tx（P0），黄色圆点标出新增 Tx；标注数字为新增顺序，后接站点 ID。
覆盖率表统计四个高度层的全部有效栅格，不能直接从单层图片估计。
