"""Rank legal next sites by frequency-aware coverage on pooled RT RSS maps."""
from __future__ import annotations

import numpy as np

from site_planning.core import CoverageEvaluator, SiteMaps
from site_planning.diagnose_site_frequency import _best_frequencies


def coarse_evaluator(case):
    names = [choice.site_id for choice in case.existing] + case.candidates
    power = np.concatenate((case.existing_power.reshape(len(case.existing), 3,
        *case.candidate_power.shape[2:]).detach().cpu().numpy(),
        case.candidate_power.detach().cpu().numpy()), axis=0)
    maps = {name: SiteMaps(name, np.ascontiguousarray(p), p > 0)
            for name, p in zip(names, power)}
    return CoverageEvaluator(maps, case.valid.detach().cpu().numpy() > 0,
                             case.evaluator.config, case.evaluator.channel_count,
                             case.evaluator.site_info)


def rank_second(case, first, coarse=None):
    """Optimize channels on the coarse grid; no full-resolution pair labels used."""
    coarse = coarse if coarse is not None else coarse_evaluator(case)
    available = case.available([first]).nonzero().flatten().tolist()
    scored = []
    for second in available:
        sites = [case.candidates[first], case.candidates[second]]
        plan = _best_frequencies(coarse, case.existing, sites)
        scored.append((second, coarse.planning_score(plan)))
    return sorted(scored, key=lambda row: (-row[1], row[0]))
