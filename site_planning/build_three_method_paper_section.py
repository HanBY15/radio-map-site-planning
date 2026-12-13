"""Write the three-region, three-method site-planning paper section."""
from __future__ import annotations

import argparse
from pathlib import Path

from site_planning.build_three_method_comparison import RESULTS, load_rows


METHODS = ("greedy", "rt_direct", "radiomap_rt_audit")
REGIONS = (("amsterdam_west", "Amsterdam West"),
           ("barcelona_nw", "Barcelona NW"),
           ("berlin_east", "Berlin East"))


def write_section(output: Path) -> None:
    rows = load_rows()
    lines = [
        "% Manuscript fragment; requires graphicx and booktabs in the main preamble.",
        "% The three illustrated cities belong to the RadioMap validation split.",
        r"\subsection{Comparison across three validation regions}",
        r"\label{sec:site-planning-evaluation}",
        "",
        "We compare RT greedy, RT Beam search with one-site swap and frequency",
        "refinement, and RadioMap-guided Beam search with the same subsequent",
        "optimization. All final plans are audited with Sionna-RT RSS maps,",
        "including the RadioMap-selected plans. SINR coverage is the fraction",
        "of valid cells above the $0\\,$dB threshold across four receiver heights.",
        "The three methods use the same existing network and candidate pool in",
        "each paired region--budget case.",
        "",
        r"\paragraph{Regional site and coverage comparison.}",
        "Table~\\ref{tab:three-city-cases} compares the three methods' audited",
        "SINR coverage in Amsterdam West, Barcelona NW, and Berlin East for",
        "each budget. Site choices are examined separately in the city layouts",
        "and the representative cases below.",
        "",
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Four-height RT-audited SINR coverage (\%) in Amsterdam West, Barcelona NW, and Berlin East for each new-site budget. All three regions belong to the RadioMap validation split.}",
        r"\label{tab:three-city-cases}", r"\scriptsize",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Region & $K$ & Greedy & RT Beam & RM Beam \\",
        r"\midrule",
    ]
    for ri, (region, label) in enumerate(REGIONS):
        if ri:
            lines.append(r"\midrule")
        for k in range(2, 8):
            rec = rows[region, k]
            cov = [100 * rec[m]["metrics"]["sinr_coverage"] for m in METHODS]
            lines.append(f"{label} & {k} & " + " & ".join(f"{v:.3f}" for v in cov)
                         + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", "",
        r"\paragraph{Effect of the new-site budget.}",
        "Using the Sionna-RT-based plan as the reference, RadioMap-guided",
        "planning gives nearly the same RT-audited coverage when only a few",
        "sites are added. At $K=2$, the absolute gap is at most $0.005$",
        "percentage points across the three regions. At $K=3$, two regions",
        "remain within $0.196$ points, while Berlin East has a $0.529$-point",
        "gap. Larger budgets create more coupled site and frequency choices:",
        "errors in predicted candidate coverage or interference can change",
        "which sites enter a partial Beam plan, and later decisions are then",
        "evaluated from a different network state. This offers a plausible",
        "explanation for the larger gaps in some cases, notably Berlin East",
        "at $K=4$ ($1.796$ points) and Barcelona NW at $K=7$ ($0.917$ points).",
        "The gap does not increase monotonically with $K$ in every region;",
        "the results show possible sequential error propagation rather than",
        "a measured accumulation of map error at each step.",
        "",
        r"\paragraph{Relation to the building layouts.}",
        r"Figure~\ref{fig:three-city-layouts} places the selected sites on",
        "building-height rasters with the same $1.28\\times1.28\\,$km extent.",
        "Amsterdam West has an intermediate density of street blocks, Barcelona",
        "NW has more continuous and taller built-up blocks, and Berlin East",
        "contains larger open areas. Buildings occupy $35.7\\%$, $60.4\\%$, and",
        "$20.1\\%$ of the respective regions. Among built cells, their mean",
        "heights are $16.4$, $20.9$, and $17.6\\,$m; the 90th-percentile heights",
        "are $20$, $30$, and $27\\,$m. At the common final budget $K=7$, RT Beam",
        "achieves four-height SINR coverage of $68.371\\%$, $47.383\\%$, and",
        "$78.775\\%$, respectively. Thus the densest case, Barcelona NW, has",
        "the lowest coverage, while the most open case, Berlin East, has the",
        "highest. More continuous building blocks can obstruct propagation",
        "and leave shadowed receiver locations even after sites are added.",
        "This is an association across three regions, not an isolated density",
        "effect: existing-network SINR coverage already differs ($4.170\\%$,",
        "$3.924\\%$, and $18.569\\%$), and site geometry, building height,",
        "frequency assignments, and interference also affect final coverage.",
        "",
        "RadioMap Beam reproduces the RT Beam site set for four of six budgets",
        "in Amsterdam West, three in Barcelona NW, and one in Berlin East.",
        "Its mean RT-audited coverage gap relative to RT Beam across the six",
        "budgets is $-0.019$, $-0.176$, and $-0.559$ percentage points,",
        "respectively. The closest agreement occurs in Amsterdam West. Its",
        "building coverage is lower than Barcelona NW and higher than Berlin",
        "East, while its built-cell heights are lower than both. Building",
        "density alone does not predict the RadioMap planning gap; candidate",
        "ranking and frequency-dependent interference must also be considered.",
        "",
        "Figure~\\ref{fig:three-city-layouts} maps three representative cases.",
        "In Amsterdam West at $K=5$, the methods share four new sites. Both Beam",
        "pipelines choose \\texttt{roof\\_13} instead of greedy's \\texttt{roof\\_20}.",
        "Their audited coverage is $59.835\\%$ and $59.811\\%$, versus",
        "$59.602\\%$ for greedy. The two Beam site sets coincide, while their",
        "frequency assignments differ. Figure~\\ref{fig:amsterdam-k5-sinr}",
        "shows their $5\\,$m SINR fields on the same color scale.",
        "",
        "In Barcelona NW at $K=7$, five new sites are shared by all methods.",
        "RT Beam replaces greedy's \\texttt{roof\\_20} with \\texttt{roof\\_24},",
        "then RadioMap Beam replaces RT Beam's \\texttt{roof\\_15} with",
        "\\texttt{road\\_47}. Their respective complete-plan audited coverage",
        "is $47.156\\%$, $47.383\\%$, and $46.467\\%$. In Berlin East at",
        "$K=4$, RT Beam and RadioMap Beam differ at two new sites and reach",
        "$64.919\\%$ and $63.123\\%$. The layouts identify where the choices",
        "diverge; these aggregate scores do not isolate a single site's effect.",
        "",
        r"\begin{figure*}[t]", r"\centering",
        r"\includegraphics[width=\textwidth]{three_city_site_layouts.pdf}",
        r"\caption{Representative site selections over building-height layouts in Amsterdam West ($K=5$), Barcelona NW ($K=7$), and Berlin East ($K=4$). The purple cross marks the existing site; marker shape and color indicate method membership, and labels identify differing choices. Building density and final coverage are analyzed in the text.}",
        r"\label{fig:three-city-layouts}", r"\end{figure*}", "",
        r"\begin{figure*}[t]", r"\centering",
        r"\includegraphics[width=\textwidth]{three_method_site_sinr_1x4.pdf}",
        r"\caption{Amsterdam West ($K=5$): site-set differences (left) and Sionna-RT SINR at $5\,$m for the complete RT greedy, RT Beam, and RadioMap Beam plans (right; common color scale). All three share four new sites, while both Beam plans replace greedy's \texttt{roof\_20} with \texttt{roof\_13} in the southwest. This moves a selected transmitter toward the lower-left street corridor, where the SINR maps show a changed high-SINR footprint; the resulting coverage and interference patterns also differ elsewhere because each complete plan is re-evaluated with its frequency assignments. The two Beam plans select the same sites but use different frequencies. Four-height RT-audited SINR coverage is 59.602\%, 59.835\%, and 59.811\%, respectively; these small aggregate differences should not be attributed to the single site swap alone.}",
        r"\label{fig:amsterdam-k5-sinr}", r"\end{figure*}", "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=RESULTS / "three_method_comparison/amsterdam_west_k5_close/three_method_comparison.tex")
    args = parser.parse_args()
    write_section(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
