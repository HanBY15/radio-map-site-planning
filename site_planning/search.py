"""Exact and greedy benchmarks using the same coverage evaluator."""

from __future__ import annotations

from itertools import combinations, product
from math import comb

from site_planning.core import Choice, CoverageEvaluator, sector_combinations


def _score(evaluator: CoverageEvaluator, choices: list[Choice]) -> float:
    return evaluator.planning_score(choices)


def exhaustive(evaluator: CoverageEvaluator, existing: list[Choice],
               candidates: list[str], budget: int, max_evaluations: int = 5000) -> list[Choice]:
    """Global optimum for small candidate sets, including the zero-addition plan."""
    available = sorted(set(candidates) - {c.site_id for c in existing})
    combinations_per_site = evaluator.channel_count ** 3
    count = sum(comb(len(available), k) * combinations_per_site ** k
                for k in range(min(budget, len(available)) + 1))
    if count > max_evaluations:
        raise ValueError(f"Exact search requires {count} evaluations; cap is {max_evaluations}")
    best = list(existing)
    best_score = _score(evaluator, best)
    for k in range(1, min(budget, len(available)) + 1):
        for sites in combinations(available, k):
            for channels in product(sector_combinations(evaluator.channel_count), repeat=k):
                plan = list(existing) + [Choice(site, channel)
                                         for site, channel in zip(sites, channels)]
                if not evaluator.valid_plan(plan):
                    continue
                score = _score(evaluator, plan)
                if score > best_score + 1e-12:
                    best, best_score = plan, score
    return best


def greedy_two_stage(evaluator: CoverageEvaluator, existing: list[Choice],
                     candidates: list[str], budget: int) -> list[Choice]:
    """Greedily select a site by its best frequency, then refine frequencies."""
    available = sorted(set(candidates) - {c.site_id for c in existing})
    selected = list(existing)
    for _ in range(min(budget, len(available))):
        baseline = _score(evaluator, selected)
        options = [(_score(evaluator, selected + [Choice(site, channel)]), site, channel)
                   for site in available for channel in sector_combinations(evaluator.channel_count)
                   if evaluator.valid_plan(selected + [Choice(site, channel)])]
        if not options:
            break
        score, site, channel = max(options, key=lambda item: item[0])
        if score <= baseline + 1e-12:
            break
        selected.append(Choice(site, channel))
        available.remove(site)
    for index in range(len(existing), len(selected)):
        choices = [Choice(selected[index].site_id, ch)
                   for ch in sector_combinations(evaluator.channel_count)]
        selected[index] = max(choices, key=lambda c: _score(
            evaluator, selected[:index] + [c] + selected[index + 1:]))
    return selected
