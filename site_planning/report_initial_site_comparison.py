"""Summarize one-existing-site greedy, RT search and RadioMap search outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from site_planning.core import Choice, EvaluationConfig, NpzMapProvider


def training_section(root: Path, comparison: dict, data_root: Path) -> list[str]:
    """Summarize the exact RadioMap checkpoint used in the planning comparison."""
    split_path = root / "v4_radiomap_split.json"
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != comparison["radio_map_split_sha256"]:
        raise ValueError("RadioMap training split differs from the planning checkpoint")
    groups = json.loads(split_path.read_text(encoding="utf-8"))["regions"]
    summary = comparison["radiomap_training_summary"]
    metrics = comparison["radiomap_checkpoint_metrics"]
    if summary is None or abs(summary["best_value"] - metrics["zero/loss"]) > 1e-9:
        raise ValueError("RadioMap best-checkpoint metrics and training summary differ")

    sample_counts = {}
    for group in ("train", "val"):
        dirs = [data_root / name / "rss" for name in groups[group]]
        if all(path.is_dir() for path in dirs):
            sample_counts[group] = 3 * sum(len(list(path.glob("*.npz"))) for path in dirs)
    samples_note = (f"；本地数据快照含训练样本 {sample_counts['train']} 个、验证样本 "
                    f"{sample_counts['val']} 个" if len(sample_counts) == 2 else "")

    lines = ["", "## 自制三扇区数据集上的 RadioMap 训练结果", "",
             "本节记录用于下方 RadioMap 站址规划的传播图预测器。自制数据集以 Sionna-RT "
             "生成每站三个扇区、四个接收高度层的 RSS 图；一个训练样本对应一个站点扇区。",
             f"冻结的区域级划分为训练 {len(groups['train'])} 区、验证 {len(groups['val'])} 区、"
             f"保留测试 {len(groups['test'])} 区{samples_note}。区域按整体分配，不将同一区域的站点或扇区跨组拆分。",
             f"下方规划实验仅选取其中 {len(comparison['train_regions'])} 个训练区和 "
             f"{len(comparison['val_regions'])} 个验证区构建可规划案例；这不等于 RadioMap "
             "模型的训练/验证区域总数。三个规划区域属于 RadioMap 验证集，尚不是独立测试集。",
             "", "| 训练记录 | 与规划实验的关系 | Epoch | 耗时 (h) | 最优验证零观测损失 | "
             "零观测 RMSE | 零观测 MAE | 零观测 PSNR (dB) | 稀疏观测 RMSE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    reference_dir = root.parent / "three_sector_planning_zero"
    if (reference_dir / "summary.json").is_file() and (reference_dir / "metrics.jsonl").is_file():
        reference = json.loads((reference_dir / "summary.json").read_text(encoding="utf-8"))
        history = [json.loads(line) for line in (reference_dir / "metrics.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        best = min(history, key=lambda item: item["val"]["zero/loss"])
        val = best["val"]
        lines.append(f"| {reference['experiment']} | 独立参考训练，未用于本次规划 | "
                     f"{reference['epochs_completed']} | {reference['elapsed_seconds']/3600:.2f} | "
                     f"{val['zero/loss']:.5f} | {val['zero/RMSE']:.4f} | "
                     f"{val['zero/MAE']:.4f} | {val['zero/PSNR']:.2f} | "
                     f"{val['sparse/RMSE']:.4f} |")
    lines.append(f"| {summary['experiment']} | **本次规划使用的 checkpoint** | "
                 f"{summary['epochs_completed']} | {summary['elapsed_seconds']/3600:.2f} | "
                 f"{metrics['zero/loss']:.5f} | {metrics['zero/RMSE']:.4f} | "
                 f"{metrics['zero/MAE']:.4f} | {metrics['zero/PSNR']:.2f} | "
                 f"{metrics['sparse/RMSE']:.4f} |")
    lines += ["", f"本次规划实际加载 `{comparison['radiomap_checkpoint']}`（epoch "
              f"{comparison['radiomap_checkpoint_epoch']}）。该训练从 "
              f"`{comparison['radiomap_initial_checkpoint']}` 初始化权重；上表的独立参考训练 "
              "`three_sector_planning_zero` 不是这里记录的初始化 checkpoint。",
              "训练设置：六次共享参数展开、物理 RSS 初值、四通道几何输入、"
              "`train_mode=zero`、`validity_mode=geometry`，RSS 归一化范围为 "
              "[−160, −30] dBm。RMSE、MAE 和损失在归一化 RSS 的有效栅格上计算；"
              "它们不是 dBm 误差或覆盖率。",
              "表中的“稀疏观测”是同一零观测训练模型在稀疏输入下的验证诊断，"
              "本次站址规划推理并未输入候选站的采样 RSS。", "",
              "| 接收高度层 | 零观测 RMSE | 零观测 MAE | 零观测 PSNR (dB) |",
              "|---:|---:|---:|---:|"]
    for layer in range(4):
        lines.append(f"| {layer} | {metrics[f'zero/layer_{layer}/RMSE']:.4f} | "
                     f"{metrics[f'zero/layer_{layer}/MAE']:.4f} | "
                     f"{metrics[f'zero/layer_{layer}/PSNR']:.2f} |")
    lines += ["", "训练来源：`../three_sector_planning_finetune/summary.json`、"
              "`../three_sector_planning_finetune/metrics.jsonl`、"
              "`radiomap_beam_rt.json`；区域划分见 `v4_radiomap_split.json`。", ""]
    return lines


def colored_coverage(maps, geometry, config, choices, height=0):
    powers = np.concatenate([maps[c.site_id].rss_w for c in choices], axis=0)
    channels = np.asarray([ch for c in choices for ch in c.channels()])
    strongest = powers.argmax(0)
    signal = np.take_along_axis(powers, strongest[None], axis=0)[0]
    sums = np.stack([powers[channels == ch].sum(0, dtype=np.float64) for ch in range(3)])
    serving_freq = channels[strongest]
    same = np.take_along_axis(sums, serving_freq[None], axis=0)[0]
    noise = 1.380649e-23 * config.temperature_k * config.bandwidth_hz * 10**(config.noise_figure_db/10)
    sinr = signal / (np.maximum(same-signal, 0) + noise)
    joint = (geometry & (signal >= 10**((config.rss_threshold_dbm-30)/10))
             & (sinr >= 10**(config.sinr_threshold_db/10)))
    colored = np.where(geometry, 1, 0).astype(np.uint8)
    colored[joint] = serving_freq[joint] + 2
    return colored[height], joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--figure-region", default="barcelona_nw")
    parser.add_argument("--figure-k", type=int, default=7)
    parser.add_argument("--figure-only", action="store_true")
    parser.add_argument("--no-title", action="store_true")
    args = parser.parse_args()
    root = args.result_dir
    comparison = json.loads((root/"radiomap_beam_rt.json").read_text(encoding="utf-8"))
    greedy_result = json.loads((root/"v4_radiomap_random_p0.json").read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = EvaluationConfig(**json.loads(args.config.read_text(encoding="utf-8"))["evaluation"])
    by_greedy = {(r["region"],r["k"]):r for r in greedy_result["rows"]}
    by_rt = {(r["region"],r["k"]):r for r in comparison["rows"]}
    if by_greedy.keys() != by_rt.keys():
        raise ValueError("Region and K grids differ")
    for key, row in by_rt.items():
        if abs(row["baseline_rt"]["joint_coverage"]-
               by_greedy[key]["baseline"]["joint_coverage"]) > 1e-9:
            raise ValueError(f"Existing network baseline differs: {key}")
    names = (("贪心",lambda key:by_greedy[key]["greedy"]),
             ("Sionna-RT Beam＋1-Swap＋精修",lambda key:by_rt[key]["rt_direct"]),
             ("RadioMap Beam＋1-Swap＋精修；RT复评",lambda key:by_rt[key]["radiomap_rt_audit"]))
    lines = ["# 单现网站新增 K=2～7 站：站址与频点对照", "",
             "三块 RadioMap 验证区域，每区一个现网站；SINR 门限 0 dB。三条方法使用相同的现网站、候选集合和 RT 评价器。",
             "RadioMap 只预测候选站传播图，现网站仍使用 RT；后面的覆盖率表将最终方案放入 RT 评价器复评。",
             "贪心结果来自 `v4_radiomap_random_p0.json`，两条 Beam 结果来自 `radiomap_beam_rt.json`。"]
    lines += training_section(root, comparison, args.data_root)
    lines += ["", "## SINR 覆盖率（%）", "",
             "| 区域 | K | 贪心 | Sionna-RT Beam | RadioMap Beam（RT复评） |",
             "|---|---:|---:|---:|---:|"]
    for region in comparison["val_regions"]:
        for k in range(2,8):
            key = region,k
            values = [100*get(key)["metrics"]["sinr_coverage"] for _,get in names]
            lines.append(f"| {region} | {k} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |")
    lines += ["", "## 全部选点与配频", "",
              "格式为 `站点(扇区0/1/2的频点编号)`；编号 0、1、2 表示三个频点，未提供实际中心频率。",
              "", "| 区域 | K | 方法 | 新增站址与三扇区频点 |",
              "|---|---:|---|---|"]
    for region in comparison["val_regions"]:
        for k in range(2,8):
            key = region,k
            for label,get in names:
                selections = get(key)["added"]
                sites = ", ".join(f"{c['site_id']}({''.join(map(str,c['channel']))})"
                                  for c in selections)
                lines.append(f"| {region} | {k} | {label} | {sites} |")
    figure_path = root/f"coverage_frequency_{args.figure_region}_k{args.figure_k}.png"
    lines += ["", "## 栅格覆盖示例", "",
              f"![{args.figure_region} K={args.figure_k} 三方法地面层频点覆盖](./{figure_path.name})", "",
              "图示为最低高度层，颜色表示达标栅格所选服务扇区的频点；白色为评价区外，灰色为未达标。",
              "黑色叉号标出现网站 Tx（P0），黄色圆点标出新增 Tx；标注数字为新增顺序，后接站点 ID。",
              "覆盖率表统计四个高度层的全部有效栅格，不能直接从单层图片估计。", ""]
    report_path = root/"initial_site_comparison.md"
    if not args.figure_only:
        report_path.write_text("\n".join(lines),encoding="utf-8")

    region, k = args.figure_region, args.figure_k
    item = next(x for x in manifest["test"] if x["region"] == region)
    maps, geometry, _ = NpzMapProvider(args.data_root/region).load()
    scene = json.loads((args.data_root/region/"scene_manifest.json").read_text(encoding="utf-8"))
    site_info = {s["site_id"]:s for s in scene["sites"]}
    extent = float(scene["extent_m"])
    existing = [Choice(c["site_id"],tuple(c["channel"])) for c in item["existing"]]
    panels = []
    for label,(_,get) in zip(("Greedy","Sionna-RT Beam","RadioMap Beam"),names):
        additions = [Choice(c["site_id"],tuple(c["channel"])) for c in get((region,k))["added"]]
        layer, joint = colored_coverage(maps,geometry,config,existing+additions)
        rt_sinr = get((region,k))["metrics"]["sinr_coverage"]
        panels.append((label,layer,joint,rt_sinr,additions))
    cmap = ListedColormap(["white","#cccccc","#de4b43","#42a75c","#4175cf"])
    norm = BoundaryNorm(np.arange(-.5,5.5,1),cmap.N)
    fig, axes = plt.subplots(1,3,figsize=(14,5),constrained_layout=True)
    for ax,(label,layer,_,sinr_cov,additions) in zip(axes,panels):
        ax.imshow(layer,cmap=cmap,norm=norm,interpolation="nearest")
        if not args.no_title:
            ax.set_title(f"{label}\nSINR coverage {100*sinr_cov:.3f}%",fontsize=10)
        else:
            ax.set_xlabel(label,fontsize=12,labelpad=9)
        ax.set_xticks([]); ax.set_yticks([])
        height,width = layer.shape
        ax.set_xlim(-12,width+12)
        ax.set_ylim(height+12,-12)
        for number,choice in [(0,existing[0])]+list(enumerate(additions,1)):
            site = site_info[choice.site_id]
            col = (site["x_m"]/extent + .5)*width-.5
            row = (site["y_m"]/extent + .5)*height-.5
            if number == 0:
                ax.scatter(col,row,s=66,marker="X",c="black",edgecolors="white",
                           linewidths=.9,zorder=5)
                label_text = f"P0 {choice.site_id}"
            else:
                ax.scatter(col,row,s=45,marker="o",c="#ffe455",edgecolors="black",
                           linewidths=.9,zorder=5)
                label_text = f"{number} {choice.site_id}"
            dx = -9 if col > .75*width else 9
            dy = -12 if row > .75*height else 10
            ax.annotate(label_text,(col,row),xytext=(dx,dy),textcoords="offset points",
                        ha="right" if dx < 0 else "left",
                        va="bottom" if dy < 0 else "top",fontsize=7,color="black",
                        bbox={"boxstyle":"round,pad=.16","fc":"white","ec":"none","alpha":.85},
                        zorder=6)
    fig.legend(handles=[Patch(color=cmap.colors[i],label=txt)
                        for i,txt in enumerate(("Outside","Uncovered","Freq 0","Freq 1","Freq 2"))]
               + [Line2D([0],[0],marker="X",linestyle="None",color="black",label="Existing Tx"),
                  Line2D([0],[0],marker="o",linestyle="None",markerfacecolor="#ffe455",
                         markeredgecolor="black",label="New Tx")],
               loc="lower center",ncol=7,bbox_to_anchor=(.5,-.13 if args.no_title else -.08))
    fig.savefig(figure_path,dpi=180,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    print(f"Saved {figure_path}" if args.figure_only else
          f"Saved {report_path} and {figure_path}")


if __name__ == "__main__":
    main()
