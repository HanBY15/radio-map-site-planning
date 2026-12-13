"""High-level PPO ablation with optional RT-derived candidate coverage features.

Only the two high-level input features change. The lower frequency policy,
reward, optimizer, schedule, and deterministic evaluation follow ppo.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from site_planning.core import Choice, CoverageEvaluator
from site_planning.ppo import (HierarchicalPolicy, Rollout, _mlp, candidate_features,
                               candidate_legality)


@dataclass
class CoverageProfile:
    footprints: torch.Tensor  # [candidate, valid coarse cell], binary RSS coverage
    existing: torch.Tensor  # [valid coarse cell], existing RSS coverage
    weights: torch.Tensor  # number of original valid pixels in each coarse cell

    def dynamic_features(self, selected: list[int]) -> torch.Tensor:
        covered = self.existing
        if selected:
            covered = torch.maximum(covered, self.footprints[selected].amax(dim=0))
        weighted = self.weights / self.weights.sum()
        new = self.footprints @ ((1 - covered) * weighted)
        overlap = self.footprints @ (covered * weighted)
        return torch.stack((new, overlap), dim=1)


def _coarse_footprint(power: np.ndarray, valid: np.ndarray, threshold_w: float,
                      stride: int, min_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Pool the max-sector RSS footprint within each height/xy block."""
    covered = (power.max(axis=0) >= threshold_w) & valid
    height, rows, cols = valid.shape
    pad_rows = (-rows) % stride
    pad_cols = (-cols) % stride
    pad = ((0, 0), (0, pad_rows), (0, pad_cols))
    valid_pad = np.pad(valid, pad)
    covered_pad = np.pad(covered, pad)
    new_rows, new_cols = (rows + pad_rows) // stride, (cols + pad_cols) // stride
    shape = (height, new_rows, stride, new_cols, stride)
    counts = valid_pad.reshape(shape).sum(axis=(2, 4))
    hits = covered_pad.reshape(shape).sum(axis=(2, 4))
    footprint = (counts > 0) & (hits / np.maximum(counts, 1) >= min_fraction)
    return footprint.reshape(-1), counts.reshape(-1)


def build_profile(evaluator: CoverageEvaluator, existing: list[Choice],
                  candidates: list[str], device: torch.device, *, stride: int = 8,
                  min_fraction: float = 0.25) -> CoverageProfile:
    """Use RT RSS only for observation features; never call planning_score here."""
    if stride < 1 or not 0 < min_fraction <= 1:
        raise ValueError("Invalid coarse-coverage pooling parameters")
    threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
    all_sites = [choice.site_id for choice in existing] + candidates
    pooled = [_coarse_footprint(evaluator.maps[site].rss_w, evaluator.geometry,
                                threshold, stride, min_fraction)
              for site in all_sites]
    weights = pooled[0][1]
    if any(not np.array_equal(item[1], weights) for item in pooled[1:]):
        raise ValueError("Candidate maps use inconsistent geometry masks")
    use = weights > 0
    existing_cover = np.logical_or.reduce([item[0][use] for item in pooled[:len(existing)]])
    candidate_cover = np.stack([item[0][use] for item in pooled[len(existing):]])
    return CoverageProfile(torch.as_tensor(candidate_cover, dtype=torch.float32, device=device),
                           torch.as_tensor(existing_cover, dtype=torch.float32, device=device),
                           torch.as_tensor(weights[use], dtype=torch.float32, device=device))


def calibrate_proxy_radii(train_cases: list[tuple], extents_m: dict[str, float]
                          ) -> dict[str, list[float]]:
    """Estimate type/height radii from training-region RT maps only."""
    radii: dict[str, list[list[float]]] = {}
    for region, evaluator, existing, candidates, heights in train_cases:
        cell_area = (extents_m[region] / evaluator.geometry.shape[1]) * (
            extents_m[region] / evaluator.geometry.shape[2])
        threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
        for site in [choice.site_id for choice in existing] + candidates:
            site_type = evaluator.site_info[site]["type"]
            hit = ((evaluator.maps[site].rss_w.max(axis=0) >= threshold)
                   & evaluator.geometry)
            bins = radii.setdefault(site_type, [[] for _ in heights])
            for height_index in range(len(heights)):
                area_m2 = float(hit[height_index].sum()) * cell_area
                bins[height_index].append(float(np.sqrt(area_m2 / np.pi)))
    return {site_type: [float(np.median(values)) for values in bins]
            for site_type, bins in radii.items()}


def build_proxy_profile(evaluator: CoverageEvaluator, existing: list[Choice],
                        candidates: list[str], device: torch.device, *,
                        extent_m: float, radii_m: dict[str, list[float]],
                        mode: str, stride: int = 8) -> CoverageProfile:
    """Create circle or three-sector footprint from site geometry, without candidate RT maps."""
    if mode not in {"circle", "sector_proxy"} or stride < 1 or extent_m <= 0:
        raise ValueError("Invalid proxy mode, stride, or extent")
    valid = evaluator.geometry
    height, rows, cols = valid.shape
    pad_rows, pad_cols = (-rows) % stride, (-cols) % stride
    padded = np.pad(valid, ((0, 0), (0, pad_rows), (0, pad_cols)))
    coarse_rows, coarse_cols = (rows + pad_rows) // stride, (cols + pad_cols) // stride
    weights = padded.reshape(height, coarse_rows, stride, coarse_cols, stride).sum(axis=(2, 4))
    y_index = np.minimum((np.arange(coarse_rows) + 0.5) * stride, rows - 0.5)
    x_index = np.minimum((np.arange(coarse_cols) + 0.5) * stride, cols - 0.5)
    ys = (y_index / rows - 0.5) * extent_m
    xs = (x_index / cols - 0.5) * extent_m
    grid_x, grid_y = np.meshgrid(xs, ys)
    use = weights.reshape(-1) > 0
    footprints = []
    for site in [choice.site_id for choice in existing] + candidates:
        info = evaluator.site_info[site]
        radius_by_height = radii_m.get(info["type"])
        if radius_by_height is None or len(radius_by_height) != height:
            raise ValueError(f"No training-calibrated proxy radius for {site}")
        dx, dy = grid_x - float(info["x_m"]), grid_y - float(info["y_m"])
        distance = np.hypot(dx, dy)
        if mode == "sector_proxy":
            angle = np.mod(np.degrees(np.arctan2(dy, dx)), 120.0)
            offset = np.minimum(angle, 120.0 - angle)
            horizontal_loss_db = np.minimum(12.0 * (offset / 65.0) ** 2, 30.0)
            radius_factor = 10.0 ** (-horizontal_loss_db / 35.0)
        else:
            radius_factor = 1.0
        footprint = np.stack([distance <= radius * radius_factor
                              for radius in radius_by_height])
        footprints.append(footprint.reshape(-1)[use])
    existing_cover = np.logical_or.reduce(footprints[:len(existing)])
    candidate_cover = np.stack(footprints[len(existing):])
    return CoverageProfile(torch.as_tensor(candidate_cover, dtype=torch.float32, device=device),
                           torch.as_tensor(existing_cover, dtype=torch.float32, device=device),
                           torch.as_tensor(weights.reshape(-1)[use], dtype=torch.float32,
                                           device=device))


class CoveragePolicy(HierarchicalPolicy):
    """Same hierarchy as the baseline, with two optional high-level inputs."""

    def __init__(self, channel_count: int, multi_agent: bool):
        super().__init__(channel_count, multi_agent)
        self.site_head = _mlp(9 + channel_count, 1)

    def high_distribution(self, features: torch.Tensor, context: torch.Tensor,
                          selected: list[int], budget: int,
                          profile: CoverageProfile | None,
                          legal: torch.Tensor | None = None,
                          conflicts: torch.Tensor | None = None) -> Categorical:
        dynamic = (profile.dynamic_features(selected) if profile is not None else
                   features.new_zeros((len(features), 2)))
        remain = features.new_full((len(features), 1),
                                   (budget - len(selected)) / max(1, budget))
        flags = features.new_zeros((len(features), 1))
        if selected:
            flags[selected] = 1
        occupancy = context[6:].expand(len(features), -1)
        baseline = context[4:5].expand(len(features), -1)
        logits = self.site_head(torch.cat((features, dynamic, flags, remain,
                                           baseline, occupancy), dim=1)).flatten()
        if selected:
            logits = logits.clone()
            logits[selected] = -1e9
        if legal is not None:
            logits = logits.masked_fill(~legal, -1e9)
        if conflicts is not None and selected:
            logits = logits.masked_fill(conflicts[selected].any(dim=0), -1e9)
        if len(selected) >= budget:
            logits = torch.full_like(logits, -1e9)
        return Categorical(logits=torch.cat((logits, self.stop_head(context).flatten())))

    def log_probs_with_profile(self, features: torch.Tensor, context: torch.Tensor,
                               sites: list[int], channels: list[int], budget: int,
                               profile: CoverageProfile | None,
                               legal: torch.Tensor, conflicts: torch.Tensor):
        selected: list[int] = []
        high_terms = []
        for site in sites:
            dist = self.high_distribution(features, context, selected, budget,
                                          profile, legal, conflicts)
            high_terms.append(dist.log_prob(context.new_tensor(site, dtype=torch.long)))
            selected.append(site)
        if len(sites) < budget and len(sites) < len(features):
            dist = self.high_distribution(features, context, selected, budget,
                                          profile, legal, conflicts)
            high_terms.append(dist.log_prob(context.new_tensor(len(features), dtype=torch.long)))
        low_terms = []
        previous: list[int] = []
        for site, channel in zip(sites, channels):
            dist = self.low_distribution(features[site], context, previous)
            low_terms.append(dist.log_prob(context.new_tensor(channel, dtype=torch.long)))
            previous.append(channel)
        return torch.stack(high_terms).sum(), low_terms


def _sample(policy: CoveragePolicy, features: torch.Tensor, context: torch.Tensor,
            budget: int, profile: CoverageProfile | None, deterministic: bool,
            legal: torch.Tensor, conflicts: torch.Tensor) -> tuple[list[int], list[int]]:
    sites: list[int] = []
    while len(sites) < min(budget, len(features)):
        dist = policy.high_distribution(features, context, sites, budget,
                                        profile, legal, conflicts)
        action = int(dist.logits.argmax() if deterministic else dist.sample())
        if action == len(features):
            break
        sites.append(action)
    channels: list[int] = []
    for site in sites:
        dist = policy.low_distribution(features[site], context, channels)
        channels.append(int(dist.logits.argmax() if deterministic else dist.sample()))
    return sites, channels


@dataclass
class PreparedCase:
    evaluator: CoverageEvaluator
    existing: list[Choice]
    candidates: list[str]
    budget: int
    features: torch.Tensor
    context: torch.Tensor
    profile: CoverageProfile | None
    legal: torch.Tensor
    conflicts: torch.Tensor


def prepare_cases(policy: CoveragePolicy,
                  cases: list[tuple[CoverageEvaluator, list[Choice], list[str], int]],
                  profiles: list[CoverageProfile | None], device: torch.device
                  ) -> list[PreparedCase]:
    prepared = []
    for (evaluator, existing, candidates, budget), profile in zip(cases, profiles):
        baseline = float(evaluator.evaluate(existing)["joint_coverage"])
        features = candidate_features(evaluator, candidates, existing).to(device)
        context = policy.context(features, existing, budget, baseline)
        legal, conflicts = candidate_legality(evaluator, existing, candidates, device)
        prepared.append(PreparedCase(evaluator, existing, candidates, budget,
                                     features, context, profile, legal, conflicts))
    return prepared


def train_coverage_policy(
    cases: list[tuple[CoverageEvaluator, list[Choice], list[str], int]],
    profiles: list[CoverageProfile | None], *, multi_agent: bool,
    updates: int = 100, episodes_per_update: int = 16, ppo_epochs: int = 4,
    seed: int = 42, device: str = "cpu"
) -> tuple[CoveragePolicy, list[float]]:
    """Train a fresh policy with the same PPO schedule and terminal reward."""
    if (not cases or len(cases) != len(profiles) or updates < 1
            or episodes_per_update < 2 or ppo_epochs < 1):
        raise ValueError("Invalid cases or PPO schedule")
    channel_counts = {evaluator.channel_count for evaluator, _, _, _ in cases}
    if len(channel_counts) != 1:
        raise ValueError("All cases must use the same channel count")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA unavailable: {device}")
    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    policy = CoveragePolicy(channel_counts.pop(), multi_agent).to(target_device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    prepared = prepare_cases(policy, cases, profiles, target_device)
    history: list[float] = []
    for _ in range(updates):
        rollouts: list[Rollout] = []
        order = rng.permutation(len(prepared)).tolist()
        while len(order) < episodes_per_update:
            order.extend(rng.permutation(len(prepared)).tolist())
        for case_index in order[:episodes_per_update]:
            case = prepared[case_index]
            with torch.no_grad():
                sites, channels = _sample(policy, case.features, case.context,
                                          case.budget, case.profile, False,
                                          case.legal, case.conflicts)
                high_lp, low_lps = policy.log_probs_with_profile(
                    case.features, case.context, sites, channels, case.budget,
                    case.profile, case.legal, case.conflicts)
            plan = case.existing + [Choice(case.candidates[i], policy.combinations[ch])
                                    for i, ch in zip(sites, channels)]
            reward = (case.evaluator.planning_score(plan)
                      - case.evaluator.planning_score(case.existing))
            rollouts.append(Rollout(case_index, sites, channels, high_lp.item(),
                                    [lp.item() for lp in low_lps], reward))
        history.append(float(np.mean([rollout.reward for rollout in rollouts])))
        with torch.no_grad():
            high_values = [policy.critic(prepared[r.case_index].context).item()
                           for r in rollouts]
            low_values = [policy.low_value(prepared[r.case_index].features,
                                           prepared[r.case_index].context, r.sites).item()
                          for r in rollouts]
        high_advantages = torch.tensor([r.reward - v for r, v in zip(rollouts, high_values)],
                                       device=target_device)
        low_advantages = torch.tensor([r.reward - v for r, v in zip(rollouts, low_values)],
                                      device=target_device)
        if high_advantages.std() > 1e-8:
            high_advantages = ((high_advantages - high_advantages.mean())
                               / (high_advantages.std() + 1e-8))
        if low_advantages.std() > 1e-8:
            low_advantages = ((low_advantages - low_advantages.mean())
                              / (low_advantages.std() + 1e-8))
        for _ in range(ppo_epochs):
            losses = []
            for rollout, high_adv, low_adv in zip(rollouts, high_advantages, low_advantages):
                case = prepared[rollout.case_index]
                high_lp, low_lps = policy.log_probs_with_profile(
                    case.features, case.context, rollout.sites, rollout.channels,
                    case.budget, case.profile, case.legal, case.conflicts)
                high_ratio = torch.exp(high_lp - rollout.high_logp)
                high_loss = -torch.minimum(high_ratio * high_adv,
                    high_ratio.clamp(0.8, 1.2) * high_adv)
                if low_lps:
                    if multi_agent:
                        ratios = [torch.exp(lp - old)
                                  for lp, old in zip(low_lps, rollout.low_logp)]
                        low_loss = torch.stack([-torch.minimum(
                            ratio * low_adv, ratio.clamp(0.8, 1.2) * low_adv)
                            for ratio in ratios]).mean()
                    else:
                        ratio = torch.exp(torch.stack(low_lps).sum()
                                          - sum(rollout.low_logp))
                        low_loss = -torch.minimum(ratio * low_adv,
                                                   ratio.clamp(0.8, 1.2) * low_adv)
                else:
                    low_loss = case.context.new_tensor(0.0)
                high_value_loss = (policy.critic(case.context).squeeze()
                                   - rollout.reward).square()
                low_value_loss = (policy.low_value(case.features, case.context,
                                                   rollout.sites) - rollout.reward).square()
                losses.append(high_loss + low_loss
                              + 0.5 * (high_value_loss + low_value_loss))
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
    return policy, history


def plan_with_coverage_policy(policy: CoveragePolicy, evaluator: CoverageEvaluator,
                              existing: list[Choice], candidates: list[str], budget: int,
                              profile: CoverageProfile | None) -> list[Choice]:
    device = next(policy.parameters()).device
    case = prepare_cases(policy, [(evaluator, existing, candidates, budget)],
                         [profile], device)[0]
    with torch.no_grad():
        sites, channels = _sample(policy, case.features, case.context, budget,
                                  profile, True, case.legal, case.conflicts)
    return list(existing) + [Choice(candidates[i], policy.combinations[ch])
                             for i, ch in zip(sites, channels)]
