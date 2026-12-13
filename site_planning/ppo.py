"""Two-stage PPO and PPO/MAPPO parameter policies for small RT planning tasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from site_planning.core import Choice, CoverageEvaluator, sector_combinations


def _mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


@dataclass
class Rollout:
    case_index: int
    sites: list[int]
    channels: list[int]
    high_logp: float
    low_logp: list[float]
    reward: float


class HierarchicalPolicy(nn.Module):
    """Shared high policy; sequential PPO or simultaneous shared-actor MAPPO below."""

    def __init__(self, channel_count: int, multi_agent: bool):
        super().__init__()
        self.channel_count = channel_count
        self.combinations = sector_combinations(channel_count)
        self.multi_agent = multi_agent
        self.site_head = _mlp(7 + channel_count, 1)
        self.stop_head = _mlp(6 + channel_count, 1)
        self.param_head = _mlp(6 + channel_count, len(self.combinations))
        self.critic = _mlp(6 + channel_count, 1)
        self.low_critic = _mlp(11 + channel_count, 1)

    def low_value(self, features: torch.Tensor, context: torch.Tensor,
                  sites: list[int]) -> torch.Tensor:
        selected_mean = features[sites].mean(0) if sites else features.new_zeros(4)
        summary = torch.cat((context, selected_mean,
                             context.new_tensor([len(sites) / max(1, len(features))])))
        return self.low_critic(summary).squeeze()

    def context(self, features: torch.Tensor, existing: list[Choice],
                budget: int, baseline_joint: float) -> torch.Tensor:
        occupancy = features.new_zeros(self.channel_count)
        for choice in existing:
            for channel in choice.channels():
                occupancy[channel] += 1
        occupancy /= max(1, 3 * len(existing))
        return torch.cat((features.mean(0), features.new_tensor([baseline_joint,
                          budget / max(1, len(features))]),
                          occupancy))

    def high_distribution(self, features: torch.Tensor, context: torch.Tensor,
                          selected: list[int], budget: int,
                          legal: torch.Tensor | None = None,
                          conflicts: torch.Tensor | None = None) -> Categorical:
        remain = features.new_full((len(features), 1),
                                   (budget - len(selected)) / max(1, budget))
        flags = features.new_zeros((len(features), 1))
        if selected:
            flags[selected] = 1
        occupancy = context[6:].expand(len(features), -1)
        baseline = context[4:5].expand(len(features), -1)
        logits = self.site_head(torch.cat((features, flags, remain, baseline, occupancy), dim=1)).flatten()
        if selected:
            logits = logits.clone()
            logits[selected] = -1e9
        if legal is not None:
            logits = logits.masked_fill(~legal, -1e9)
        if conflicts is not None and selected:
            logits = logits.masked_fill(conflicts[selected].any(dim=0), -1e9)
        if len(selected) >= budget:
            logits = torch.full_like(logits, -1e9)
        stop = self.stop_head(context).flatten()
        return Categorical(logits=torch.cat((logits, stop)))

    def low_distribution(self, feature: torch.Tensor, context: torch.Tensor,
                         channels_so_far: list[int]) -> Categorical:
        counts = feature.new_zeros(self.channel_count)
        if not self.multi_agent:
            for action in channels_so_far:
                for channel in self.combinations[action]:
                    counts[channel] += 1
            counts /= max(1, 3 * len(channels_so_far))
        logits = self.param_head(torch.cat((feature, context[4:6], counts)))
        return Categorical(logits=logits)

    def log_probs(self, features: torch.Tensor, context: torch.Tensor,
                  sites: list[int], channels: list[int], budget: int,
                  legal: torch.Tensor | None = None,
                  conflicts: torch.Tensor | None = None):
        chosen: list[int] = []
        high_terms = []
        for site in sites:
            dist = self.high_distribution(features, context, chosen, budget, legal, conflicts)
            high_terms.append(dist.log_prob(context.new_tensor(site, dtype=torch.long)))
            chosen.append(site)
        if len(sites) < budget and len(sites) < len(features):
            dist = self.high_distribution(features, context, chosen, budget, legal, conflicts)
            high_terms.append(dist.log_prob(context.new_tensor(len(features), dtype=torch.long)))
        low_terms = []
        previous: list[int] = []
        for site, channel in zip(sites, channels):
            dist = self.low_distribution(features[site], context, previous)
            low_terms.append(dist.log_prob(context.new_tensor(channel, dtype=torch.long)))
            previous.append(channel)
        return torch.stack(high_terms).sum(), low_terms


def candidate_features(evaluator: CoverageEvaluator, candidates: list[str],
                       existing: list[Choice]) -> torch.Tensor:
    if getattr(evaluator.maps, "lazy_maps", False):
        # Geometry-only features keep RT genuinely on demand during PPO training.
        rows = []
        extent = max(evaluator.geometry.shape[1:]) * 5.0
        for site in candidates:
            info = evaluator.site_info[site]
            distance = min((np.hypot(info["x_m"] - evaluator.site_info[c.site_id]["x_m"],
                                      info["y_m"] - evaluator.site_info[c.site_id]["y_m"])
                            for c in existing), default=extent)
            rows.append([info["x_m"] / extent + 0.5, info["y_m"] / extent + 0.5,
                         min(distance / extent, 1.0), float(info["type"] == "rooftop")])
        return torch.tensor(rows, dtype=torch.float32)
    threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
    rows = []
    valid = evaluator.geometry
    initial = (np.maximum.reduce([evaluator.maps[c.site_id].rss_w.max(axis=0)
                                  for c in existing]) if existing else np.zeros(valid.shape))
    for site in candidates:
        strongest = evaluator.maps[site].rss_w.max(axis=0)
        fraction = np.count_nonzero((strongest >= threshold) & valid) / valid.sum()
        newly_reached = np.count_nonzero((strongest >= threshold) & (initial < threshold)
                                         & valid) / valid.sum()
        mean_dbm = 10 * np.log10(np.maximum(strongest[valid], 1e-19)).mean() + 30
        roof = evaluator.site_info.get(site, {}).get("type") == "rooftop"
        rows.append([fraction, newly_reached, np.clip((mean_dbm + 160) / 130, 0, 1),
                     float(roof)])
    return torch.tensor(rows, dtype=torch.float32)


def candidate_legality(evaluator: CoverageEvaluator, existing: list[Choice],
                       candidates: list[str], device: torch.device):
    legal = [evaluator.valid_plan(existing + [Choice(site, (0, 0, 0))])
             for site in candidates]
    conflicts = [[not evaluator.valid_plan([Choice(a, (0, 0, 0)),
                                            Choice(b, (0, 0, 0))]) if a != b else True
                  for b in candidates] for a in candidates]
    return (torch.tensor(legal, dtype=torch.bool, device=device),
            torch.tensor(conflicts, dtype=torch.bool, device=device))


def _sample(policy: HierarchicalPolicy, features: torch.Tensor, context: torch.Tensor,
            budget: int, deterministic: bool, legal: torch.Tensor | None = None,
            conflicts: torch.Tensor | None = None) -> tuple[list[int], list[int]]:
    sites: list[int] = []
    while len(sites) < min(budget, len(features)):
        dist = policy.high_distribution(features, context, sites, budget, legal, conflicts)
        action = int(dist.logits.argmax() if deterministic else dist.sample())
        if action == len(features):
            break
        sites.append(action)
    channels = []
    for site in sites:
        dist = policy.low_distribution(features[site], context, channels)
        channels.append(int(dist.logits.argmax() if deterministic else dist.sample()))
    return sites, channels


def train_policy(evaluator: CoverageEvaluator, existing: list[Choice],
                 candidates: list[str], budget: int, *, multi_agent: bool,
                 updates: int = 100, episodes_per_update: int = 16,
                 ppo_epochs: int = 4, seed: int = 42,
                 device: str = "cpu") -> tuple[HierarchicalPolicy, list[float]]:
    """Train on one region; compare on this same region against exact search."""
    return train_policy_multi([(evaluator, existing, candidates, budget)],
                              multi_agent=multi_agent, updates=updates,
                              episodes_per_update=episodes_per_update,
                              ppo_epochs=ppo_epochs, seed=seed, device=device)


def train_policy_multi(cases: list[tuple[CoverageEvaluator, list[Choice], list[str], int]],
                       *, multi_agent: bool, updates: int = 100,
                       episodes_per_update: int = 16, ppo_epochs: int = 4,
                       seed: int = 42, device: str = "cpu") -> tuple[HierarchicalPolicy, list[float]]:
    """Train one shared policy across regions; sample balanced regional episodes."""
    if (not cases or any(budget < 1 or not candidates for _, _, candidates, budget in cases)
            or updates < 1 or episodes_per_update < 2 or ppo_epochs < 1):
        raise ValueError("Invalid training budget or PPO schedule")
    channels = {evaluator.channel_count for evaluator, _, _, _ in cases}
    if len(channels) != 1:
        raise ValueError("All training regions must use the same channel count")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(f"CUDA requested but unavailable: {device}")
    target_device = torch.device(device)
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    policy = HierarchicalPolicy(channels.pop(), multi_agent).to(target_device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    prepared = []
    for evaluator, existing, candidates, budget in cases:
        evaluator.evaluate(existing)
        base_score = float(evaluator.evaluate(existing)["joint_coverage"])
        features = candidate_features(evaluator, candidates, existing).to(target_device)
        context = policy.context(features, existing, budget, base_score)
        legal, conflicts = candidate_legality(evaluator, existing, candidates, target_device)
        prepared.append((evaluator, existing, candidates, budget, features, context,
                         base_score, legal, conflicts))
    history = []
    for _ in range(updates):
        rollouts: list[Rollout] = []
        # Each update covers every region when the batch is large enough.
        order = rng.permutation(len(prepared)).tolist()
        while len(order) < episodes_per_update:
            order.extend(rng.permutation(len(prepared)).tolist())
        for case_index in order[:episodes_per_update]:
            evaluator, existing, candidates, budget, features, context, base_score, legal, conflicts = prepared[case_index]
            with torch.no_grad():
                sites, channels = _sample(policy, features, context, budget, False, legal, conflicts)
                high_lp, low_lps = policy.log_probs(features, context, sites, channels,
                                                    budget, legal, conflicts)
            plan = existing + [Choice(candidates[i], policy.combinations[ch])
                               for i, ch in zip(sites, channels)]
            reward = evaluator.planning_score(plan) - evaluator.planning_score(existing)
            rollouts.append(Rollout(case_index, sites, channels, high_lp.item(),
                                    [p.item() for p in low_lps], reward))
        history.append(float(np.mean([r.reward for r in rollouts])))
        with torch.no_grad():
            high_values = [policy.critic(prepared[r.case_index][5]).item() for r in rollouts]
            low_values = [policy.low_value(prepared[r.case_index][4],
                                          prepared[r.case_index][5], r.sites).item()
                          for r in rollouts]
        high_advantages = torch.tensor([r.reward - v for r, v in zip(rollouts, high_values)],
                                       device=target_device)
        low_advantages = torch.tensor([r.reward - v for r, v in zip(rollouts, low_values)],
                                      device=target_device)
        if high_advantages.std() > 1e-8:
            high_advantages = (high_advantages - high_advantages.mean()) / (high_advantages.std() + 1e-8)
        if low_advantages.std() > 1e-8:
            low_advantages = (low_advantages - low_advantages.mean()) / (low_advantages.std() + 1e-8)
        for _ in range(ppo_epochs):
            losses = []
            for rollout, high_adv, low_adv in zip(rollouts, high_advantages, low_advantages):
                _, _, _, budget, features, context, _, legal, conflicts = prepared[rollout.case_index]
                high_lp, low_lps = policy.log_probs(features, context, rollout.sites,
                                                    rollout.channels, budget, legal, conflicts)
                high_ratio = torch.exp(high_lp - rollout.high_logp)
                high_loss = -torch.minimum(high_ratio * high_adv,
                    high_ratio.clamp(0.8, 1.2) * high_adv)
                if low_lps:
                    if multi_agent:
                        ratios = [torch.exp(lp - old) for lp, old in zip(low_lps, rollout.low_logp)]
                        low_loss = torch.stack([-torch.minimum(r * low_adv,
                                    r.clamp(0.8, 1.2) * low_adv) for r in ratios]).mean()
                    else:
                        ratio = torch.exp(torch.stack(low_lps).sum() - sum(rollout.low_logp))
                        low_loss = -torch.minimum(ratio * low_adv,
                                    ratio.clamp(0.8, 1.2) * low_adv)
                else:
                    low_loss = context.new_tensor(0.0)
                high_value_loss = (policy.critic(context).squeeze() - rollout.reward).square()
                low_value_loss = (policy.low_value(features, context, rollout.sites)
                                  - rollout.reward).square()
                losses.append(high_loss + low_loss + 0.5 * (high_value_loss + low_value_loss))
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
    return policy, history


def plan_with_policy(policy: HierarchicalPolicy, evaluator: CoverageEvaluator,
                     existing: list[Choice], candidates: list[str], budget: int) -> list[Choice]:
    features = candidate_features(evaluator, candidates, existing).to(next(policy.parameters()).device)
    baseline_joint = float(evaluator.evaluate(existing)["joint_coverage"])
    context = policy.context(features, existing, budget, baseline_joint)
    legal, conflicts = candidate_legality(evaluator, existing, candidates, features.device)
    with torch.no_grad():
        sites, channels = _sample(policy, features, context, budget, True, legal, conflicts)
    return list(existing) + [Choice(candidates[i], policy.combinations[ch])
                             for i, ch in zip(sites, channels)]
