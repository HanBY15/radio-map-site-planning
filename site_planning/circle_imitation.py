"""Supervised high-level imitation of circle-greedy site selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical

from site_planning.core import Choice, CoverageEvaluator
from site_planning.coverage_ppo import CoveragePolicy, CoverageProfile, prepare_cases


@dataclass
class ImitationCase:
    evaluator: CoverageEvaluator
    existing: list[Choice]
    candidates: list[str]
    budget: int
    profile: CoverageProfile


def _available(case, selected: list[int], allowed: torch.Tensor | None = None
               ) -> torch.Tensor:
    legal = case.legal.clone()
    if allowed is not None:
        legal &= allowed
    if selected:
        legal[selected] = False
        legal &= ~case.conflicts[selected].any(dim=0)
    return legal


def _teacher(case, selected: list[int], available: torch.Tensor) -> int:
    score = case.profile.dynamic_features(selected)[:, 0]
    return int(score.masked_fill(~available, -1e9).argmax())


def _site_distribution(policy: CoveragePolicy, case, selected: list[int],
                       available: torch.Tensor) -> Categorical:
    """Fixed-K experiment: only legal site actions, no discretionary stop action."""
    distribution = policy.high_distribution(case.features, case.context, selected,
                                             case.budget, case.profile, available,
                                             case.conflicts)
    return Categorical(logits=distribution.logits[:-1])


def _prepare(policy: CoveragePolicy, cases: list[ImitationCase], device: torch.device):
    tuples = [(case.evaluator, case.existing, case.candidates, case.budget)
              for case in cases]
    profiles = [case.profile for case in cases]
    return prepare_cases(policy, tuples, profiles, device)


def train_imitator(cases: list[ImitationCase], *, mode: str, updates: int = 100,
                   episodes_per_update: int = 16, candidate_dropout: float = 0.2,
                   learner_rollout_final: float = 0.8, seed: int = 42,
                   device: str = "cpu") -> tuple[CoveragePolicy, list[dict]]:
    """Train BC or DAgger-style aggregation with greedy labels on visited states."""
    if (mode not in {"bc", "dagger"} or not cases or updates < 1
            or episodes_per_update < 1 or not 0 <= candidate_dropout < 1
            or not 0 <= learner_rollout_final <= 1):
        raise ValueError("Invalid imitation settings")
    channel_counts = {case.evaluator.channel_count for case in cases}
    if len(channel_counts) != 1:
        raise ValueError("All regions must use the same channel count")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA unavailable: {device}")
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    policy = CoveragePolicy(channel_counts.pop(), False).to(target_device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    prepared = _prepare(policy, cases, target_device)
    history: list[dict] = []
    for update in range(updates):
        rollout_fraction = (learner_rollout_final * update / max(1, updates - 1)
                            if mode == "dagger" else 0.0)
        order = rng.permutation(len(prepared)).tolist()
        while len(order) < episodes_per_update:
            order.extend(rng.permutation(len(prepared)).tolist())
        examples = []
        for case_index in order[:episodes_per_update]:
            case = prepared[case_index]
            allowed = torch.as_tensor(rng.random(len(case.candidates)) >= candidate_dropout,
                                      dtype=torch.bool, device=target_device)
            selected: list[int] = []
            for _ in range(case.budget):
                available = _available(case, selected, allowed)
                if not available.any():
                    break
                target = _teacher(case, selected, available)
                examples.append((case_index, tuple(selected), allowed, target))
                if mode == "dagger" and rng.random() < rollout_fraction:
                    with torch.no_grad():
                        choice = int(_site_distribution(policy, case, selected,
                                                        available).logits.argmax())
                else:
                    choice = target
                selected.append(choice)
        if not examples:
            raise ValueError("No legal imitation examples; lower candidate dropout")
        losses = []
        correct = 0
        for case_index, selected, allowed, target in examples:
            case = prepared[case_index]
            available = _available(case, list(selected), allowed)
            distribution = _site_distribution(policy, case, list(selected), available)
            correct += int(distribution.logits.argmax() == target)
            losses.append(-distribution.log_prob(
                case.features.new_tensor(target, dtype=torch.long)))
        optimizer.zero_grad()
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optimizer.step()
        history.append({"loss": float(loss.detach()),
                        "teacher_action_accuracy": correct / len(examples),
                        "examples": len(examples),
                        "learner_rollout_fraction": rollout_fraction})
    return policy, history


def imitate_sites(policy: CoveragePolicy, case: ImitationCase) -> dict:
    """Greedy deterministic inference and teacher agreement on visited states."""
    device = next(policy.parameters()).device
    prepared = _prepare(policy, [case], device)[0]
    selected: list[int] = []
    matches = 0
    with torch.no_grad():
        for _ in range(case.budget):
            available = _available(prepared, selected)
            if not available.any():
                break
            teacher = _teacher(prepared, selected, available)
            choice = int(_site_distribution(policy, prepared, selected,
                                            available).logits.argmax())
            matches += int(choice == teacher)
            selected.append(choice)
    return {"sites": [case.candidates[index] for index in selected],
            "teacher_action_agreement": matches / len(selected) if selected else None,
            "selected_count": len(selected)}
