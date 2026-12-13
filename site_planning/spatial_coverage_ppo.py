"""Fixed-budget PPO with circle-only observations and cached RT terminal rewards.

The scalar and spatial variants share actions, rewards, frequency optimization,
and PPO settings. No candidate RSS map is accessed to construct observations.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

from site_planning.core import Choice, CoverageEvaluator
from site_planning.coverage_ppo import CoverageProfile, build_proxy_profile
from site_planning.ppo import candidate_legality, _mlp
from site_planning.rt_value_learning import RTScorer


@dataclass
class SpatialCase:
    evaluator: CoverageEvaluator
    existing: list[Choice]
    candidates: list[str]
    budget: int
    profile: CoverageProfile
    features: torch.Tensor
    valid: torch.Tensor
    footprints: torch.Tensor
    initial: torch.Tensor
    building: torch.Tensor
    existing_map: torch.Tensor
    xy: torch.Tensor
    legal: torch.Tensor
    conflicts: torch.Tensor

    def available(self, selected):
        mask = self.legal.clone()
        if selected:
            mask[selected] = False
            mask &= ~self.conflicts[selected].any(0)
        return mask

    def points(self, indices):
        result = self.building.new_zeros(self.building.shape)
        if len(indices):
            xy = self.xy[indices]
            rows, cols = result.shape
            x = (xy[:, 0] * cols).long().clamp(0, cols - 1)
            y = (xy[:, 1] * rows).long().clamp(0, rows - 1)
            result[y, x] = 1
        return result

    def spatial_state(self, selected):
        count = self.initial.clone()
        if selected:
            count = count + self.footprints[selected].sum(0)
        available = self.available(selected).nonzero().flatten()
        rows, cols = self.building.shape
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, rows, device=count.device),
            torch.linspace(-1, 1, cols, device=count.device), indexing="ij")
        return torch.cat((self.building[None], self.valid,
                          count / max(1, self.budget + 1),
                          (count == 0).float() * self.valid,
                          self.existing_map[None], self.points(selected)[None],
                          self.points(available)[None], x[None], y[None]), dim=0)


def build_case(evaluator, existing, candidates, budget, *, extent_m, radii_m,
               building_height, stride=4, device="cpu"):
    if budget < 1 or not candidates:
        raise ValueError("Positive budget and nonempty candidates required")
    device = torch.device(device)
    h, rows, cols = evaluator.geometry.shape
    building_height = np.asarray(building_height, dtype=np.float32)
    if building_height.shape != (rows, cols) or not np.isfinite(building_height).all():
        raise ValueError("Building height raster must match the geometry grid")
    profile = build_proxy_profile(evaluator, existing, candidates, device,
                                  extent_m=extent_m, radii_m=radii_m,
                                  mode="circle", stride=stride)
    valid = torch.as_tensor(evaluator.geometry.copy(), device=device, dtype=torch.float32)
    pad = (0, (-cols) % stride, 0, (-rows) % stride)
    valid = F.avg_pool2d(F.pad(valid[None], pad), stride)[0]
    use = valid.flatten() > 0
    footprints = valid.new_zeros((len(candidates), valid.numel()))
    footprints[:, use] = profile.footprints
    initial = valid.new_zeros(valid.numel())
    initial[use] = profile.existing
    building = torch.as_tensor(building_height, device=device)
    building = F.max_pool2d(F.pad(building[None, None], pad), stride)[0, 0]
    building = building.clamp(0, 200) / 200
    xy = torch.tensor([[evaluator.site_info[s]["x_m"] / extent_m + .5,
                        evaluator.site_info[s]["y_m"] / extent_m + .5]
                       for s in candidates], device=device, dtype=torch.float32)
    if not torch.isfinite(xy).all() or ((xy < 0) | (xy > 1)).any():
        raise ValueError("Candidate outside scene extent")
    features = torch.tensor([
        [*xy[i].tolist(), min(1., min((np.hypot(
            evaluator.site_info[s]["x_m"] - evaluator.site_info[c.site_id]["x_m"],
            evaluator.site_info[s]["y_m"] - evaluator.site_info[c.site_id]["y_m"])
            / extent_m for c in existing), default=1.)),
         float(evaluator.site_info[s]["type"] == "rooftop")]
        for i, s in enumerate(candidates)], device=device, dtype=torch.float32)
    existing_map = torch.zeros_like(building)
    for choice in existing:
        info = evaluator.site_info[choice.site_id]
        x = int(np.clip((info["x_m"] / extent_m + .5) * building.shape[1], 0, building.shape[1]-1))
        y = int(np.clip((info["y_m"] / extent_m + .5) * building.shape[0], 0, building.shape[0]-1))
        existing_map[y, x] = 1
    legal, conflicts = candidate_legality(evaluator, existing, candidates, device)
    return SpatialCase(evaluator, existing, candidates, budget, profile, features,
                       valid, footprints.reshape(len(candidates), *valid.shape),
                       initial.reshape(valid.shape), building, existing_map, xy, legal, conflicts)


class SpatialCoveragePolicy(nn.Module):
    def __init__(self, height_count, variant="spatial", width=32):
        super().__init__()
        if variant not in {"scalar", "spatial"} or width < 1:
            raise ValueError("Invalid architecture")
        self.height_count, self.variant, self.width = height_count, variant, width
        if variant == "spatial":
            self.encoder = nn.Sequential(
                nn.Conv2d(6 + 3 * height_count, width, 3, padding=1), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1), nn.ReLU())
            self.global_head = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                             nn.Linear(width * 16, 64), nn.Tanh())
        self.actor = _mlp(9 + (width + 64 if variant == "spatial" else 0), 1)
        self.value = _mlp(9 + (64 if variant == "spatial" else 0), 1)

    def forward(self, case, selected):
        n = len(case.candidates)
        # Absolute counts scaled by a fixed constant, not K-dependent ratios.
        budget = case.features.new_tensor([case.budget / 10, len(selected) / 10,
                                           (case.budget - len(selected)) / 10])
        scalar = torch.cat((case.features, case.profile.dynamic_features(selected),
                            budget.expand(n, -1)), dim=1)
        critic_input = scalar.mean(0)
        if self.variant == "spatial":
            encoded = self.encoder(case.spatial_state(selected)[None])
            global_features = self.global_head(encoded)[0]
            grid = case.xy.mul(2).sub(1).reshape(1, n, 1, 2)
            local = F.grid_sample(encoded, grid, align_corners=False,
                                  padding_mode="border")[0, :, :, 0].T
            scalar = torch.cat((scalar, local, global_features.expand(n, -1)), dim=1)
            critic_input = torch.cat((critic_input, global_features))
        logits = self.actor(scalar).flatten().masked_fill(~case.available(selected), -torch.inf)
        if not case.available(selected).any():
            raise ValueError("No legal next action")
        return Categorical(logits=logits), self.value(critic_input).squeeze(-1)


@torch.no_grad()
def select_sites(policy, case, deterministic=True):
    selected = []
    while len(selected) < case.budget and case.available(selected).any():
        dist, _ = policy(case, selected)
        selected.append(int(dist.logits.argmax() if deterministic else dist.sample()))
    return selected


def train(cases, *, variant="spatial", width=32, updates=100,
          episodes_per_update=16, ppo_epochs=4, seed=42, learning_rate=3e-4,
          entropy_coef=.01, minibatch_size=32, scorer=None, policy_factory=None,
          reward_mode="terminal", initial_policy=None, on_update=None):
    if (not cases or updates < 1 or episodes_per_update < 2 or ppo_epochs < 1
            or minibatch_size < 1 or learning_rate <= 0 or entropy_coef < 0
            or reward_mode not in {"terminal", "incremental"}):
        raise ValueError("Invalid PPO training settings")
    if len({c.valid.shape[0] for c in cases}) != 1:
        raise ValueError("Height count must be consistent")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = cases[0].features.device
    policy = (initial_policy if initial_policy is not None else
              (policy_factory(cases[0].valid.shape[0], variant, width)
               if policy_factory else SpatialCoveragePolicy(cases[0].valid.shape[0], variant, width))).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    scorer = scorer if scorer is not None else RTScorer()
    baseline = [c.evaluator.planning_score(c.existing) for c in cases]
    history = []
    started = time.perf_counter()
    for update in range(updates):
        transitions, rewards, lengths = [], [], []
        order = []
        while len(order) < episodes_per_update:
            order.extend(rng.permutation(len(cases)).tolist())
        for index in order[:episodes_per_update]:
            case, selected, episode = cases[index], [], []
            with torch.no_grad():
                while len(selected) < case.budget and case.available(selected).any():
                    dist, value = policy(case, selected)
                    action = int(dist.sample())
                    episode.append((index, selected.copy(), action,
                                    float(dist.log_prob(torch.tensor(action, device=device))),
                                    float(value)))
                    selected.append(action)
            if reward_mode == "incremental":
                # Each prefix has its own RT score; undiscounted returns telescope
                # to final score minus the score before that prefix's action.
                prefix_scores = [baseline[index]]
                prefix_scores.extend(scorer.score(index, case,
                    [case.candidates[i] for i in selected[:step]])
                    for step in range(1, len(selected) + 1))
                reward = prefix_scores[-1] - prefix_scores[0]
                transitions.extend([(*t, prefix_scores[-1] - prefix_scores[step])
                                    for step, t in enumerate(episode)])
            else:
                reward = scorer.score(index, case, [case.candidates[i] for i in selected]) - baseline[index]
                transitions.extend([(*t, reward) for t in episode])
            rewards.append(reward)
            lengths.append(len(selected))
        if not transitions:
            raise ValueError("No legal training actions")
        advantages = torch.tensor([t[5] - t[4] for t in transitions], device=device)
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
        for _ in range(ppo_epochs):
            permutation = rng.permutation(len(transitions))
            for start in range(0, len(transitions), minibatch_size):
                batch = permutation[start:start + minibatch_size]
                optimizer.zero_grad()
                for j in batch:
                    index, selected, action, old_lp, _, target = transitions[j]
                    dist, value = policy(cases[index], selected)
                    lp = dist.log_prob(torch.tensor(action, device=device))
                    ratio = (lp - old_lp).exp()
                    objective = torch.minimum(ratio * advantages[j],
                                              ratio.clamp(.8, 1.2) * advantages[j])
                    loss = -objective + .5 * (value - target).square() - entropy_coef * dist.entropy()
                    (loss / len(batch)).backward()
                nn.utils.clip_grad_norm_(policy.parameters(), .5)
                optimizer.step()
        record = {"update": update + 1, "mean_reward": float(np.mean(rewards)),
                  "mean_selected": float(np.mean(lengths)),
                  "unique_plans_cached": scorer.full_plans_evaluated,
                  "elapsed_s": time.perf_counter() - started}
        history.append(record)
        if on_update is not None:
            on_update(policy, record)
        print(f"{variant} update {update+1}/{updates}: reward={record['mean_reward']:.5f} "
              f"sites={record['mean_selected']:.2f} cached={scorer.full_plans_evaluated}", flush=True)
    return policy, history
