# 3D-RBF 与 3D-Kriging 重建比较

从同一站址、同一扇区的四个接收高度中抽取稀疏观测点，以三维坐标 `(x, y, z)` 和 RSS dBm 插值。两种方法使用完全相同的观测点与留出评估点。默认只评估建筑外且有射线命中的位置；旧 NPZ 没有 `ray_hit_mask` 时以 RSS 高于 `rss_floor_dbm` 判断。观测点不计入误差。每个方法的时间是一次模型构建加一次批量预测的墙钟时间，不含 NPZ 读取与指标写盘。

```bash
python -m pip install -r compare_3d_interpolation/requirements.txt
python compare_3d_interpolation/compare.py \
  --data-root /sdb/hby2024/three_sector_dataset \
  --max-samples 12 --observations 512 --evaluation-points 10000 \
  --output compare_3d_interpolation/results
```

`--data-root` 可传数据集根目录或 `artifacts` 目录。默认按路径排序后均匀选取 12 个“站址 × 扇区”样本；`--max-samples 0` 表示全部样本，`--evaluation-points 0` 表示评估全部留出点（耗时可能很长）。`--seed` 固定抽样。结果 `per_sample.csv` 含逐样本 MAE、RMSE、拟合时间、预测时间、合计时间；`summary.json` 含跨样本平均及整体加权指标、参数和机器信息。每行的 `prediction_seconds` 是指定数量留出点的一次批量计算时间，因此改变评估点数后不能直接比较耗时。RBF 使用 SciPy 局部 thin-plate spline；Kriging 使用局部普通 Kriging、指数协方差和固定范围参数。这是明确参数的基线比较，不进行超参数调优。

归一化误差按训练配置的 RSS 区间 `[-160, -30]` dBm 计算：`mae_normalized = mae_db / 130`，`rmse_normalized = rmse_db / 130`。这两个数是 `[0,1]` 尺度上的**误差**，越小越好；它们不是准确率。脚本同时保留原始 dB 指标。若插值误差超过整个 130 dB 区间，归一化误差理论上仍可能大于 1。
