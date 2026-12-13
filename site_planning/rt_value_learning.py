"""Train a site policy on RT-evaluated, completed planning alternatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from site_planning.circle_imitation import (_available, _prepare,
                                            _site_distribution, _teacher,
                                            ImitationCase)
from site_planning.coverage_ppo import CoveragePolicy
from site_planning.diagnose_site_frequency import _best_frequencies


@dataclass
class ValueExample:
    case_index: int
    selected: tuple[int, ...]
    options: tuple[int, ...]
    values: tuple[float, ...]


class RTScorer:
    """Cache identical fixed-site frequency optimizations within one run."""

    def __init__(self):
        self.scores: dict[tuple[int, tuple[str, ...]], float] = {}
        self.full_plans_evaluated = 0

    def score(self, case_index: int, case: ImitationCase, sites: list[str]) -> float:
        key = (case_index, tuple(sites))
        if key not in self.scores:
            if hasattr(case, "prefix_plan"):
                indices = [case.candidates.index(site) for site in sites]
                plan = case.prefix_plan(indices)
            else:
                plan = _best_frequencies(case.evaluator, case.existing, sites)
            self.scores[key] = case.evaluator.planning_score(plan)
            self.full_plans_evaluated += 1
        return self.scores[key]


def _rank(policy: CoveragePolicy, prepared, selected: list[int], legal: torch.Tensor
          ) -> list[int]:
    with torch.no_grad():
        logits = _site_distribution(policy, prepared, selected, legal).logits
    indices = torch.nonzero(legal).flatten().tolist()
    return sorted(indices, key=lambda index: (-float(logits[index]), index))


def _proposal_pool(prepared, selected: list[int], dagger: CoveragePolicy,
                   learner: CoveragePolicy, top_m: int, random_count: int,
                   rng: np.random.Generator) -> list[int]:
    legal = _available(prepared, selected)
    if not legal.any():
        return []
    circle = _teacher(prepared, selected, legal)
    candidates = set(_rank(dagger, prepared, selected, legal)[:top_m])
    candidates.update(_rank(learner, prepared, selected, legal)[:top_m])
    candidates.add(circle)
    remaining = [index for index in torch.nonzero(legal).flatten().tolist()
                 if index not in candidates]
    if random_count and remaining:
        candidates.update(int(i) for i in rng.choice(
            remaining, size=min(random_count, len(remaining)), replace=False))
    return sorted(candidates)


def _circle_finish(prepared, selected: list[int]) -> list[int]:
    result = list(selected)
    while len(result) < prepared.budget:
        legal = _available(prepared, result)
        if not legal.any():
            break
        result.append(_teacher(prepared, result, legal))
    return result


def _action_value(case_index: int, case: ImitationCase, prepared,
                  selected: list[int], action: int, scorer: RTScorer,
                  dagger: CoveragePolicy, learner: CoveragePolicy,
                  completion_top_m: int, rng: np.random.Generator) -> float:
    prefix = [*selected, action]
    if len(prefix) >= prepared.budget:
        completed = prefix
        return scorer.score(case_index, case,
                            [case.candidates[index] for index in completed])
    # The same bounded RT lookahead applies at every budget: branch over the
    # next candidate, complete the remaining sites with the circle policy,
    # then evaluate each complete plan with RT and fixed-site frequencies.
    next_pool = _proposal_pool(prepared, prefix, dagger, learner,
                               completion_top_m, 0, rng)
    if not next_pool:
        completed = _circle_finish(prepared, prefix)
        return scorer.score(case_index, case,
                            [case.candidates[index] for index in completed])
    values = []
    for next_action in next_pool:
        completed = _circle_finish(prepared, [*prefix, next_action])
        values.append(scorer.score(case_index, case,
                                   [case.candidates[index] for index in completed]))
    return max(values)


def collect_examples(cases: list[ImitationCase], prepared: list,
                     dagger: CoveragePolicy, learner: CoveragePolicy,
                     scorer: RTScorer, *, top_m: int, random_count: int,
                     completion_top_m: int, rng: np.random.Generator
                     ) -> list[ValueExample]:
    examples = []
    seen = set()
    for case_index, (case, state) in enumerate(zip(cases, prepared)):
        # Collect states visited by the three distinct policies. Test cases are
        # never passed here; their RT outcomes cannot enter training labels.
        for rollout in ("dagger", "circle", "learner"):
            selected: list[int] = []
            for _ in range(state.budget):
                legal = _available(state, selected)
                if not legal.any():
                    break
                key = (case_index, tuple(selected))
                if key not in seen:
                    options = _proposal_pool(state, selected, dagger, learner,
                                             top_m, random_count, rng)
                    if options:
                        values = tuple(_action_value(
                            case_index, case, state, selected, action, scorer,
                            dagger, learner, completion_top_m, rng)
                            for action in options)
                        examples.append(ValueExample(case_index, tuple(selected),
                                                     tuple(options), values))
                    seen.add(key)
                if rollout == "circle":
                    action = _teacher(state, selected, legal)
                else:
                    action = _rank(dagger if rollout == "dagger" else learner,
                                   state, selected, legal)[0]
                selected.append(action)
    return examples


def train_rt_value_policy(cases: list[ImitationCase], dagger: CoveragePolicy, *,
                          rounds: int = 2, epochs_per_round: int = 50,
                          top_m: int = 4, random_count: int = 2,
                          completion_top_m: int = 3,
                          temperature: float = 0.02, seed: int = 42
                          ) -> tuple[CoveragePolicy, list[dict], RTScorer]:
    if (not cases or rounds < 1 or epochs_per_round < 1 or top_m < 1
            or completion_top_m < 1 or random_count < 0 or temperature <= 0):
        raise ValueError("Invalid RT-value training settings")
    device = next(dagger.parameters()).device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    learner = CoveragePolicy(cases[0].evaluator.channel_count, False).to(device)
    learner.load_state_dict(dagger.state_dict())
    dagger.eval()
    prepared = _prepare(learner, cases, device)
    scorer = RTScorer()
    optimizer = torch.optim.Adam(learner.site_head.parameters(), lr=1e-4)
    accumulated: dict[tuple[int, tuple[int, ...]], ValueExample] = {}
    history = []
    for round_index in range(rounds):
        learner.eval()
        fresh = collect_examples(cases, prepared, dagger, learner, scorer,
                                 top_m=top_m, random_count=random_count,
                                 completion_top_m=completion_top_m, rng=rng)
        for example in fresh:
            key = (example.case_index, example.selected)
            previous = accumulated.get(key)
            if previous is not None:
                combined = dict(zip(previous.options, previous.values))
                for option, value in zip(example.options, example.values):
                    combined[option] = max(combined.get(option, -float("inf")), value)
                example = ValueExample(example.case_index, example.selected,
                                       tuple(sorted(combined)),
                                       tuple(combined[option] for option in sorted(combined)))
            accumulated[key] = example
        examples = list(accumulated.values())
        learner.train()
        last_loss = None
        for _ in range(epochs_per_round):
            rng.shuffle(examples)
            for example in examples:
                state = prepared[example.case_index]
                selected = list(example.selected)
                legal = _available(state, selected)
                logits = _site_distribution(learner, state, selected, legal).logits[
                    list(example.options)]
                values = torch.as_tensor(example.values, device=device,
                                         dtype=logits.dtype)
                targets = F.softmax((values - values.max()) / temperature, dim=0)
                loss = -(targets * F.log_softmax(logits, dim=0)).sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learner.site_head.parameters(), 0.5)
                optimizer.step()
                last_loss = float(loss.detach())
        history.append({"round": round_index + 1,
                        "new_state_examples": len(fresh),
                        "unique_state_examples": len(accumulated),
                        "full_plans_evaluated": scorer.full_plans_evaluated,
                        "last_loss": last_loss})
    learner.eval()
    return learner, history, scorer


def predict_sites(policy: CoveragePolicy, case: ImitationCase,
                  *, top_n: int = 1, scorer: RTScorer | None = None,
                  case_index: int = 0) -> tuple[list[str], list[dict]]:
    """Direct policy, or optional RT re-ranking of the last site only."""
    if top_n < 1:
        raise ValueError("top_n must be positive")
    device = next(policy.parameters()).device
    prepared = _prepare(policy, [case], device)[0]
    selected: list[int] = []
    rerank_details = []
    for step in range(case.budget):
        legal = _available(prepared, selected)
        if not legal.any():
            break
        ranked = _rank(policy, prepared, selected, legal)
        action = ranked[0]
        if step == case.budget - 1 and top_n > 1:
            if scorer is None:
                raise ValueError("RT scorer required for re-ranking")
            proposals = []
            for candidate in ranked[:top_n]:
                sites = [case.candidates[index] for index in [*selected, candidate]]
                score = scorer.score(case_index, case, sites)
                proposals.append({"site_id": case.candidates[candidate],
                                  "model_rank": len(proposals) + 1,
                                  "planning_score": score})
            best = max(proposals, key=lambda row: (row["planning_score"],
                                                    -row["model_rank"]))
            action = case.candidates.index(best["site_id"])
            rerank_details = proposals
        selected.append(action)
    return [case.candidates[index] for index in selected], rerank_details
