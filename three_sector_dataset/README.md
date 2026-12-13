# 三扇区 RSS 数据集构建

## 数据来源与生成边界

1. **城市几何原始数据：OpenStreetMap (OSM)。** 输入为用户自行取得的城市/区域 `.osm.pbf` 文件，放在 `artifacts/pbf/<city_id>.osm.pbf`。`configs/cities_25.yaml` 只给出 25 个城市的近似中心坐标；`plan_regions.py` 据此规划区域，`extract_pbf.py` 从 PBF 提取建筑轮廓、道路及可用的建筑高度标签。OSM 数据署名为 **© OpenStreetMap contributors**。本仓库不含 PBF，也没有记录每份 PBF 的下载服务、快照日期或校验和；需要复现同一地图版本时，应自行记录这些信息。OSM 数据使用须遵守其适用许可与署名要求。
2. **缺失高度与站址：由本仓库规则生成。** 建筑高度优先取 OSM 的 `height`，其次用 `building:levels × 3 m`，仍缺失时填 20 m；这些推算值不是 OSM 实测高度。`prepare_scene.py` 根据提取的几何生成 3D 场景、建筑高度栅格，以及道路旁和屋顶候选站址。
3. **无线电标签：Sionna-RT 仿真生成。** `generate_rss.py` 在上述场景中进行射线追踪，输出每站三个扇区、四个接收高度的 RSS 张量和掩码。发射功率、天线、频率、射线数及传播开关由 `configs/generation_baseline.yaml` 定义。因此 RSS 是合成仿真数据，不是现场测量或 OSM 原生字段。

生成入口依次为 `plan_regions.py` → `extract_all_pbf.py`/`extract_pbf.py` → `prepare_scene.py` → `generate_rss.py` → `validate_rss.py`，也可由 `build_dataset.py` 调用。原始 PBF、生成后的 `artifacts/` 和外部依赖均未提交到本仓库。站址规划实验使用的三个城市区域来自此生成流程；请勿将计划的候选区域数当作已生成且合格的 RSS 样本数。

本目录负责从本地 OSM PBF 构建 1.28 km × 1.28 km 城市区域、三维场景和 Sionna RT RSS 标签。每张地图的接收网格为 256 × 256 × 4，栅格间距 5 m，接收高度为离地 5/10/15/20 m。每个站址生成三个相差 120° 的扇区；RSS 保留逐扇区结果，建筑内部接收点由 `valid_mask` 标为无效。

## 输入与生成产物

- `configs/cities_25.yaml`：25 个城市中心。`plan_regions.py` 从每城生成 4、8 或 12 张互不重叠的区域，对应 `artifacts/regions_100.jsonl`、`regions_200.jsonl`、`regions_300.jsonl`。
- `artifacts/pbf/<city_id>.osm.pbf`：需要用户提供的城市或区域 PBF 输入，文件名应与城市 ID 一致。
- `artifacts/<region_id>/`：运行后生成的 OSM 裁切数据、场景和 RSS 标签；本仓库不包含这些目录。
- `artifacts/audit_300.json`：运行审计后生成的区域质量报告。300 是候选区域数，不等于已生成的 RT 地图数。

## 本地：区域裁切与场景构建

从仓库根目录运行：

```bash
python -m pip install -r three_sector_dataset/requirements-local.txt
python three_sector_dataset/plan_regions.py
python three_sector_dataset/build_dataset.py --stage extract
python three_sector_dataset/build_dataset.py --stage scene
```

`extract` 从 PBF 裁切 `buildings.geojson`、`roads.geojson` 和元数据，随后审计建筑数至少 100、道路要素数至少 20 的区域。`scene` 只处理审计通过的区域，生成建筑与地面 OBJ、建筑高度网格和候选站址。两阶段均可重复运行；完整区域会跳过。若先处理 200 张候选，在两个命令中加入 `--plan three_sector_dataset/artifacts/regions_200.jsonl`。

单城裁切、单区域场景构建也可分别运行：

```bash
python three_sector_dataset/extract_pbf.py three_sector_dataset/artifacts/pbf/berlin.osm.pbf --city berlin
python three_sector_dataset/prepare_scene.py three_sector_dataset/artifacts/berlin_nw
```

## 远端 GPU：RSS 生成与校验

将此目录及 `artifacts` 同步到远端，从仓库根目录运行：

```bash
python -m pip install -r three_sector_dataset/requirements-remote.txt
python three_sector_dataset/build_dataset.py --stage rss --limit 2 --samples-per-tx 10000
python three_sector_dataset/build_dataset.py --stage rss
```

第一条构建命令只用于两张区域的 GPU 冒烟验证；正式命令使用 `configs/generation_baseline.yaml` 中的采样数。`rss` 会补建缺失场景，按区域生成逐站址的 `[3,4,256,256]` RSS、`[4,256,256]` 有效掩码及参数元数据，再调用 `validate_rss.py` 校验。已校验且采样数相同的 RSS 会跳过。若远端从 PBF 开始，可用 `--stage all` 一次执行裁切、审计、场景和 RSS 阶段。

每次批处理的完成与失败列表写入 `artifacts/build_status_<stage>_<计划数>.json`。构建过程中失败的区域可在修复后重新运行，现有完整区域不会重复生成。

## 可视化检查

RSS 生成后，可在本地或远端对一个区域的全部站址绘图：

```bash
python three_sector_dataset/visualize_rss.py three_sector_dataset/artifacts/amsterdam_outer_nw
python three_sector_dataset/visualize_rss.py three_sector_dataset/artifacts/amsterdam_outer_nw --site roof_0
```

结果保存到该区域的 `visualizations/`：每站址一张 `*_rss.png`（四个高度 × 三扇区及最佳扇区，统一色标）和一张 `*_diagnostics.png`（建筑高度、四层有效掩码、RSS 地板值占比）。灰色表示无效接收位置。可用 `--vmin` 和 `--vmax` 调整 RSS 色标。

## 配置和质量边界

`configs/grid_1280.yaml` 定义网格、高度与扇区；`configs/generation_baseline.yaml` 定义建筑高度填充值 20 m、UMi/UMa 候选站址与发射参数、3.5 GHz 试点频率及最多两次镜面反射。缺失建筑高度优先由 `height`、再由 `building:levels × 3 m` 推算，最后填 20 m。当前地面为平面，所有高度均相对地面。

300 张是候选数量；最终应根据 OSM 数量、场景构建成功率和 RSS 质量筛选。新环境先完成上述小规模 GPU 冒烟验证。

## 接入现有训练器

`radio_unfolding.three_sector.ThreeSectorRSSDataset` 将每个站址的 `[3,4,256,256]` RSS 按扇区拆成三个 `[1,4,256,256]` 样本。同一区域的全部站址和扇区进入同一 train/val/test 划分。只扫描已生成完整站址 RSS 的区域，默认要求每个站址至少使用 100 万条 RT 射线；低采样量冒烟结果不会混入正式训练。训练配置默认使用 `validity_mode: ray_hit`，只在建筑外且该扇区有有效射线结果的位置计算损失与指标；对旧 NPZ 用 RSS 是否高于 -160 dBm 推断，对新 NPZ 读取 `ray_hit_mask`。若需仅排除建筑内部，可改为 `validity_mode: geometry`。

```bash
export THREE_SECTOR_DATA=/sdb/hby2024/three_sector_dataset/artifacts
python run_experiment.py train --config configs/three_sector_rss.yaml
```

至少需要三个完成 RSS 的区域，才能同时形成非空训练、验证和测试划分。输入含建筑遮挡/高度、扇区方向增益近似图和站址高度；物理初始值使用站址功率、频率、距离与 LOS。RSS 在固定 `[-160,-30]` dBm 区间归一化到 `[0,1]`，指标目前也是归一化尺度；建筑内无效位置由 `valid_mask` 排除。方向图输入采用 3GPP 元件方向图的简化近似，尚未复现完整 10×1 阵列增益。

## 对比实验和预测图

`configs/three_sector_suite.yaml` 定义八组实验：基线、零观测概率 0.5、纯无观测、仅一致性投影、无天线增益、简化 LOS、48 通道和不共享迭代参数。统一使用 batch size 4 和 `cuda:1`；从仓库根目录运行：

```bash
bash scripts/run_three_sector_suite.sh
```

基线写入 `outputs/three_sector_dataset/baseline/<experiment_name>/`，消融实验写入 `outputs/three_sector_dataset/ablations/<experiment_name>/`。若 GPU 1 被 `CUDA_VISIBLE_DEVICES` 单独映射为唯一可见 GPU，应将配置中的设备改为 `cuda:0`。训练后绘制验证集真实 RSS、预测 RSS 和绝对误差：

```bash
python scripts/plot_three_sector_predictions.py \
  --checkpoint outputs/three_sector_dataset/baseline/three_sector_baseline/best.pt --mode zero --count 4
```

图像写入 `outputs/three_sector_dataset/baseline/three_sector_baseline/prediction_plots/zero/`。真实值与预测值共用 dBm 色标；仅在射线命中掩码内显示图像并计算图上 RMSE。`--mode sparse` 可查看有观测修正条件，误差图与 RMSE 会额外排除观测位置。
