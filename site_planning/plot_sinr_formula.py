"""Render the planning evaluator's SINR equation on a plain white canvas."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    output = Path("site_planning/outputs/site_planning/sinr_formula.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 2.2), dpi=220, facecolor="white")
    fig.text(
        0.5, 0.5,
        r"$\mathrm{SINR}(x)=\frac{P_{\mathrm{serv}}(x)}{\sum_{j:\,f_j=f_{\mathrm{serv}}}P_j(x)-P_{\mathrm{serv}}(x)+N}$",
        ha="center", va="center", fontsize=30, color="black",
    )
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    fig.savefig(output.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.3)
    transparent = output.with_name("sinr_formula_transparent.png")
    fig.savefig(transparent, dpi=220, transparent=True, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(output)
    print(transparent)


if __name__ == "__main__":
    main()
