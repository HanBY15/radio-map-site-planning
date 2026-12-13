"""Circle-prior high-level PPO; RT rewards use only the selected sites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from site_planning.core import Choice, CoverageEvaluator
from site_planning.coverage_ppo import (CoveragePolicy, CoverageProfile,
                                        prepare_cases)
from site_planning.diagnose_site_frequency import _best_frequencies
from site_planning.ppo import _mlp


@dataclass
class ResidualCase:
    evaluator: CoverageEvaluator
    existing: list[Choice]
    candidates: list[str]
    budget: int
    profile: CoverageProfile


@dataclass
class Transition:
    case_index: int
    selected_before: tuple[int, ...]
    action: int
    old_log_prob: float
    advantage: float
    return_value: float


class CircleResidualPolicy(CoveragePolicy):
    def __init__(self, channel_count: int, *, prior_weight: float = 2.0,
                 residual_scale: float = 1.0, top_m: int = 8):
        if prior_weight < 0 or residual_scale < 0 or top_m < 0:
            raise ValueError("Invalid circle-prior policy parameters")
        super().__init__(channel_count, False)
        self.prior_weight = float(prior_weight)
        self.residual_scale = float(residual_scale)
        self.top_m = int(top_m)
        nn.init.zeros_(self.site_head[-1].weight)
        nn.init.zeros_(self.site_head[-1].bias)
        self.state_critic = _mlp(13 + channel_count, 1)

    def available(self, case, selected: list[int]) -> torch.Tensor:
        legal = case.legal.clone()
        if selected:
            legal[selected] = False
            legal &= ~case.conflicts[selected].any(dim=0)
        if self.top_m > 0 and legal.any():
            gains = case.profile.dynamic_features(selected)[:, 0].detach().cpu().numpy()
            indices = torch.nonzero(legal).flatten().tolist()
            ranked = sorted(indices, key=lambda index: (-float(gains[index]), index))
            gate = torch.zeros_like(legal)
            gate[ranked[:self.top_m]] = True
            legal &= gate
        return legal

    def distribution(self, case, selected: list[int]) -> Categorical:
        legal = self.available(case, selected)
        if not legal.any():
            raise ValueError("No legal candidate remains")
        dynamic = case.profile.dynamic_features(selected)
        gains = dynamic[:, 0]
        legal_gains = gains[legal]
        normalized = (gains - legal_gains.mean()) / legal_gains.std(unbiased=False).clamp_min(0.01)
        remain = case.features.new_full((len(case.features), 1),
                                       (case.budget - len(selected)) / max(1, case.budget))
        flags = case.features.new_zeros((len(case.features), 1))
        if selected:
            flags[selected] = 1
        occupancy = case.context[6:].expand(len(case.features), -1)
        baseline = case.context[4:5].expand(len(case.features), -1)
        residual = self.site_head(torch.cat((case.features, dynamic, flags, remain,
                                             baseline, occupancy), dim=1)).flatten()
        logits = self.prior_weight * normalized + self.residual_scale * residual
        return Categorical(logits=logits.masked_fill(~legal, -1e9))

    def value(self, case, selected: list[int]) -> torch.Tensor:
        selected_mean = (case.features[selected].mean(0) if selected else
                         case.features.new_zeros(4))
        dynamic_mean = case.profile.dynamic_features(selected).mean(0)
        state = torch.cat((case.context, selected_mean, dynamic_mean,
                           case.context.new_tensor([len(selected) / max(1, case.budget)])))
        return self.state_critic(state).squeeze()


def prepare_residual_cases(policy: CircleResidualPolicy, cases: list[ResidualCase],
                           device: torch.device):
    return prepare_cases(policy, [(case.evaluator, case.existing,
                                   case.candidates, case.budget) for case in cases],
                         [case.profile for case in cases], device)


def plan_sites(policy: CircleResidualPolicy, case: ResidualCase) -> list[str]:
    device = next(policy.parameters()).device
    prepared = prepare_residual_cases(policy, [case], device)[0]
    selected: list[int] = []
    with torch.no_grad():
        for _ in range(case.budget):
            if not policy.available(prepared, selected).any():
                break
            selected.append(int(policy.distribution(prepared, selected).logits.argmax()))
    return [case.candidates[index] for index in selected]


def _reward_plan(case, selected: list[int], frequency: str) -> list[Choice]:
    sites = [case.candidates[index] for index in selected]
    if frequency == "greedy":
        return _best_frequencies(case.evaluator, case.existing, sites)
    channels = tuple(index % case.evaluator.channel_count for index in range(3))
    return list(case.existing) + [Choice(site, channels) for site in sites]


def train_residual_policy(cases: list[ResidualCase], *, prior_weight: float = 2.0,
                          residual_scale: float = 1.0, top_m: int = 8,
                          initial_site_head: dict[str, torch.Tensor] | None = None,
                          updates: int = 100, episodes_per_update: int = 8,
                          ppo_epochs: int = 4, reward_frequency: str = "greedy",
                          entropy_weight: float = 0.005, gae_lambda: float = 0.95,
                          seed: int = 42, device: str = "cpu"
                          ) -> tuple[CircleResidualPolicy, list[dict]]:
    """PPO with per-addition RT score deltas and a selected-set critic."""
    if (not cases or updates < 0 or episodes_per_update < 1 or ppo_epochs < 1
            or reward_frequency not in {"greedy", "fixed"}
            or entropy_weight < 0 or not 0 <= gae_lambda <= 1):
        raise ValueError("Invalid residual PPO settings")
    channel_counts = {case.evaluator.channel_count for case in cases}
    if len(channel_counts) != 1:
        raise ValueError("All cases must use the same channel count")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA unavailable: {device}")
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    policy = CircleResidualPolicy(channel_counts.pop(), prior_weight=prior_weight,
                                  residual_scale=residual_scale, top_m=top_m).to(target_device)
    if initial_site_head is not None:
        policy.site_head.load_state_dict(initial_site_head)
    optimizer = torch.optim.Adam(list(policy.site_head.parameters())
                                 + list(policy.state_critic.parameters()), lr=3e-4)
    prepared = prepare_residual_cases(policy, cases, target_device)
    history: list[dict] = []
    for _ in range(updates):
        order = rng.permutation(len(prepared)).tolist()
        while len(order) < episodes_per_update:
            order.extend(rng.permutation(len(prepared)).tolist())
        transitions: list[Transition] = []
        rewards_final = []
        for case_index in order[:episodes_per_update]:
            case = prepared[case_index]
            selected: list[int] = []
            reward_list: list[float] = []
            value_list: list[float] = []
            record: list[tuple[tuple[int, ...], int, float]] = []
            previous_score = case.evaluator.planning_score(case.existing)
            for _ in range(case.budget):
                if not policy.available(case, selected).any():
                    break
                with torch.no_grad():
                    distribution = policy.distribution(case, selected)
                    action = int(distribution.sample())
                    old_log_prob = float(distribution.log_prob(
                        case.features.new_tensor(action, dtype=torch.long)))
                    value = float(policy.value(case, selected))
                record.append((tuple(selected), action, old_log_prob))
                value_list.append(value)
                selected.append(action)
                plan = _reward_plan(case, selected, reward_frequency)
                current_score = case.evaluator.planning_score(plan)
                reward_list.append(current_score - previous_score)
                previous_score = current_score
            rewards_final.append(previous_score)
            advantage = 0.0
            for index in reversed(range(len(record))):
                next_value = value_list[index + 1] if index + 1 < len(record) else 0.0
                delta = reward_list[index] + next_value - value_list[index]
                advantage = delta + gae_lambda * advantage
                before, action, old_log_prob = record[index]
                transitions.append(Transition(case_index, before, action, old_log_prob,
                                              advantage, advantage + value_list[index]))
        if not transitions:
            raise ValueError("No legal residual PPO actions")
        advantages = torch.tensor([step.advantage for step in transitions],
                                  dtype=torch.float32, device=target_device)
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        last_loss = 0.0
        for _ in range(ppo_epochs):
            losses = []
            for transition, advantage in zip(transitions, advantages):
                case = prepared[transition.case_index]
                selected = list(transition.selected_before)
                distribution = policy.distribution(case, selected)
                log_prob = distribution.log_prob(case.features.new_tensor(
                    transition.action, dtype=torch.long))
                ratio = torch.exp(log_prob - transition.old_log_prob)
                actor = -torch.minimum(ratio * advantage,
                    ratio.clamp(0.8, 1.2) * advantage)
                value = policy.value(case, selected)
                critic = 0.5 * (value - transition.return_value).square()
                losses.append(actor + critic - entropy_weight * distribution.entropy())
            optimizer.zero_grad()
            loss = torch.stack(losses).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(list(policy.site_head.parameters())
                                     + list(policy.state_critic.parameters()), 0.5)
            optimizer.step()
            last_loss = float(loss.detach())
        history.append({"loss": last_loss,
                        "mean_final_planning_score": float(np.mean(rewards_final)),
                        "transitions": len(transitions)})
    return policy, history
