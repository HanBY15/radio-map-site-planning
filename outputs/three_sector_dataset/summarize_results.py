"""Summarize best-validation-epoch metrics for three-sector experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GROUPS = [
    ("基线", "three_sector_baseline", "八组对比基线"),
    ("基线", "three_sector_rss", "独立基础配置"),
    ("观测消融", "three_sector_zero50", "零观测概率 0.5"),
    ("观测消融", "three_sector_no_observation", "关闭观测"),
    ("观测消融", "three_sector_projection_only", "仅投影输入"),
    ("物理信息消融", "three_sector_no_antenna_gain", "关闭天线增益"),
    ("物理信息消融", "three_sector_local_los", "局部 LOS"),
    ("模型结构消融", "three_sector_width48", "48 通道"),
    ("模型结构消融", "three_sector_unshared", "迭代参数不共享"),
]
FIELDS = ["category", "experiment", "change", "best_epoch", "val_loss", "elapsed_hours",
          "sparse_mae", "sparse_rmse", "sparse_psnr_db", "zero_mae", "zero_rmse", "zero_psnr_db"]


def main():
    rows = []
    for category, name, change in GROUPS:
        folder = ROOT / ("baseline" if category == "基线" else "ablations") / name
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        history = [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if not history:
            raise ValueError(f"Empty metrics history: {folder}")
        best = min(history, key=lambda item: item["val"][summary["monitor"]])
        if abs(best["val"][summary["monitor"]] - summary["best_value"]) > 1e-8:
            raise ValueError(f"Best epoch does not match summary: {folder}")
        val = best["val"]
        rows.append(dict(category=category, experiment=name, change=change,
                         best_epoch=best["epoch"], val_loss=val["loss"],
                         elapsed_hours=summary["elapsed_seconds"] / 3600,
                         sparse_mae=val["sparse/MAE"], sparse_rmse=val["sparse/RMSE"],
                         sparse_psnr_db=val["sparse/PSNR"],
                         zero_mae=val["zero/MAE"], zero_rmse=val["zero/RMSE"],
                         zero_psnr_db=val["zero/PSNR"]))
    with (ROOT / "results_normalized.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Three sector dataset 结果汇总", "",
             "以每组最低验证损失对应的 epoch（即 `best.pt`）为准。MAE、RMSE 和验证损失均使用 RSS `[-160,-30]` dBm 映射后的 `[0,1]` 尺度，越低越好；PSNR 单位为 dB，越高越好。`sparse` 为有稀疏观测的验证，`zero` 为零观测验证。训练耗时为整个运行的小时数，不是单次推理时间。没有独立测试集指标。", "",
             "| 分类 | 实验 | 改动 | 最佳轮次 | 验证损失 | 稀疏 MAE | 稀疏 RMSE | 稀疏 PSNR (dB) | 零观测 MAE | 零观测 RMSE | 零观测 PSNR (dB) | 训练时长 (h) |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| " + " | ".join([
            row["category"], row["experiment"], row["change"], str(row["best_epoch"]),
            f'{row["val_loss"]:.5f}', f'{row["sparse_mae"]:.4f}', f'{row["sparse_rmse"]:.4f}',
            f'{row["sparse_psnr_db"]:.2f}', f'{row["zero_mae"]:.4f}', f'{row["zero_rmse"]:.4f}',
            f'{row["zero_psnr_db"]:.2f}', f'{row["elapsed_hours"]:.2f}']) + " |")
    lines += ["", "各项消融与 `three_sector_baseline` 比较；`three_sector_rss` 是另一轮独立基础训练，供参考。CSV 保留原始精度。重新生成：`python outputs/three_sector_dataset/summarize_results.py`。", ""]
    (ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(rows)} experiments to {ROOT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
