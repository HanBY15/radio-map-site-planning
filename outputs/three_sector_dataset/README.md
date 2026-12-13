# Three sector dataset 实验结果

按类别与指标整理的汇总见 [RESULTS.md](RESULTS.md)；便于分析的原始数值见 `results_normalized.csv`。

原始版（CNN 观测输入＋投影为主模型）的单张 LaTeX 消融表见 [`original_ablation_table.tex`](original_ablation_table.tex)。

以仅投影输入为主模型的新消融方案和 GPU 1 运行命令见 [PROJECTION_STUDY.md](PROJECTION_STUDY.md)。

`baseline/` 包含 `three_sector_baseline`（八组对比实验的基线）和 `three_sector_rss`（独立运行的原始配置）。两者是不同训练运行，不合并 checkpoint。

`ablations/` 包含七组消融：`three_sector_zero50`（零观测概率 0.5）、`three_sector_no_observation`（关闭观测）、`three_sector_projection_only`（仅投影输入）、`three_sector_no_antenna_gain`（关闭天线增益）、`three_sector_local_los`（局部 LOS）、`three_sector_width48`（48 通道）、`three_sector_unshared`（迭代参数不共享）。

每个实验保留 `best.pt`、`last.pt`、`metrics.jsonl`、`resolved_config.yaml`、`summary.json`。配置中 `experiment.output_dir` 已更新，后续按现有命令运行会写入对应分组。
