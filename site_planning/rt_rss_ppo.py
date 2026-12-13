"""PPO site selection from candidate RT RSS maps, with no circle proxy."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

from site_planning.ppo import candidate_legality, _mlp
from site_planning.diagnose_site_frequency import _best_frequencies


@dataclass
class RSSCase:
    evaluator: object
    existing: list
    candidates: list[str]
    budget: int
    features: torch.Tensor            # [N, 4]: xy, distance, rooftop
    valid: torch.Tensor               # [H, Y, X]
    candidate_power: torch.Tensor     # [N, 3, H, Y, X], W
    existing_power: torch.Tensor      # [3*existing, H, Y, X], W
    candidate_input: torch.Tensor     # [N, 3*H+H, Y, X]
    building: torch.Tensor            # [Y, X]
    legal: torch.Tensor
    conflicts: torch.Tensor
    prefix_cache: dict = field(default_factory=dict)
    state_cache: dict = field(default_factory=dict)

    def available(self, selected):
        mask = self.legal.clone()
        if selected:
            mask[selected] = False
            mask &= ~self.conflicts[selected].any(0)
        return mask

    def state(self, selected):
        power = self.existing_power
        if selected:
            power = torch.cat((power, self.candidate_power[selected].flatten(0, 1)), dim=0)
        strongest = power.amax(0)
        total = power.sum(0)
        threshold = 10 ** ((self.evaluator.config.rss_threshold_dbm - 30) / 10)
        # Potential aggregate interference is only a feature: sector channels
        # are selected by the fixed-site optimizer after the complete site plan.
        return torch.cat((self.valid, _encode(strongest), _encode(total),
                          (strongest >= threshold).float() * self.valid,
                          self.building[None]), dim=0)[None]

    def prefix_plan(self, selected):
        key = tuple(selected)
        if key not in self.prefix_cache:
            self.prefix_cache[key] = (_best_frequencies(
                self.evaluator, self.existing,
                [self.candidates[i] for i in selected]) if selected else list(self.existing))
        return self.prefix_cache[key]

    def joint_state(self, selected):
        """Frequency-aware coarse state, shape [1,8H+2,Y,X] for three channels."""
        key = tuple(selected)
        if key in self.state_cache:
            return self.state_cache[key]
        plan = self.prefix_plan(selected)
        power = (torch.cat((self.existing_power,
                            self.candidate_power[selected].flatten(0, 1)), dim=0)
                 if selected else self.existing_power)
        channels = torch.tensor([ch for choice in plan for ch in choice.channels()],
                                device=power.device)
        strongest, serving = power.max(0)
        totals = torch.stack([power[channels == c].sum(0)
                              for c in range(self.evaluator.channel_count)])
        if self.evaluator.channel_count > 3:
            raise ValueError("Joint RSS policy supports at most three frequencies")
        serving_channel = channels[serving]
        same_frequency = totals.gather(0, serving_channel[None]).squeeze(0)
        interference = same_frequency - strongest
        if not self.evaluator.config.same_site_interference:
            site_index = torch.div(serving, 3, rounding_mode="floor")
            same_site = torch.zeros_like(strongest)
            for index in range(len(plan)):
                sector_mask = ((torch.div(torch.arange(len(channels), device=power.device),
                                          3, rounding_mode="floor") == index))
                subtotal = power[sector_mask]
                local_channels = channels[sector_mask]
                local_total = torch.stack([subtotal[local_channels == c].sum(0)
                                           for c in range(self.evaluator.channel_count)])
                same_site = torch.where(site_index == index,
                                        local_total.gather(0, serving_channel[None]).squeeze(0),
                                        same_site)
            interference = interference - same_site + strongest
        sinr = strongest / (interference.clamp_min(0) + self.evaluator.noise_w)
        sinr_db = 10 * torch.log10(sinr.clamp_min(1e-12))
        sinr_feature = (sinr_db.clamp(-40, 40) + 40) / 80
        threshold = 10 ** ((self.evaluator.config.rss_threshold_dbm - 30) / 10)
        rss_ok = (strongest >= threshold).float() * self.valid
        sinr_ok = (sinr_db >= self.evaluator.config.sinr_threshold_db).float() * self.valid
        order = self.building.new_zeros(self.building.shape)
        for step, site_index in enumerate(selected, start=1):
            x, y = self.features[site_index, :2]
            ix = min(order.shape[1]-1, max(0, int(x * order.shape[1])))
            iy = min(order.shape[0]-1, max(0, int(y * order.shape[0])))
            order[iy, ix] = step / max(1, self.budget)
        channel_features = _encode(totals).flatten(0, 1)
        if self.evaluator.channel_count < 3:
            channel_features = torch.cat((channel_features,
                channel_features.new_zeros((3-self.evaluator.channel_count)*self.valid.shape[0],
                                           *self.valid.shape[1:])), dim=0)
        state = torch.cat((self.valid, _encode(strongest),
                           channel_features, sinr_feature,
                           rss_ok, sinr_ok, self.building[None], order[None]), dim=0)[None]
        self.state_cache[key] = state
        return state

    def marginal_features(self, selected):
        """Cheap candidate-specific RSS gain and overlap on the pooled grid."""
        power = self.existing_power
        if selected:
            power = torch.cat((power, self.candidate_power[selected].flatten(0, 1)), dim=0)
        current = power.amax(0)
        proposed = self.candidate_power.amax(1)
        threshold = 10 ** ((self.evaluator.config.rss_threshold_dbm - 30) / 10)
        valid = self.valid[None]
        norm = valid.sum().clamp_min(1)
        current_ok = current >= threshold
        proposed_ok = proposed >= threshold
        new_ok = proposed_ok & ~current_ok[None]
        overlap = proposed_ok & current_ok[None]
        stronger = proposed > current[None]
        # All quantities are fractions in [0,1], independent of region size.
        return torch.stack((
            (proposed_ok.float() * valid).sum((1, 2, 3)) / norm,
            (new_ok.float() * valid).sum((1, 2, 3)) / norm,
            (overlap.float() * valid).sum((1, 2, 3)) / norm,
            (stronger.float() * valid).sum((1, 2, 3)) / norm,
            ((_encode(torch.maximum(current[None], proposed)) - _encode(current)[None])
             * valid).sum((1, 2, 3)) / norm,
            (proposed_ok.float() * (1 - self.joint_state(selected)[:, 7*self.valid.shape[0]:
                8*self.valid.shape[0]].squeeze(0)) * valid).sum((1, 2, 3)) / norm,
        ), dim=1)


def _encode(power):
    # Zero means no ray; use a fixed floor rather than log(0).
    dbm = 10 * torch.log10(power.clamp_min(1e-19)) + 30
    return ((dbm.clamp(-160, -40) + 160) / 120).float()


def _pool_power(power, stride):
    # Average physical power before log scaling. No-hit cells remain zero.
    rows, cols = power.shape[-2:]
    pad = (0, (-cols) % stride, 0, (-rows) % stride)
    return F.avg_pool2d(F.pad(power, pad), stride)


def build_rss_case(evaluator, existing, candidates, budget, *, extent_m,
                   building_height, stride=8, device="cpu"):
    if budget < 1 or stride < 1 or not candidates:
        raise ValueError("Invalid budget, stride, or candidates")
    device = torch.device(device)
    h, rows, cols = evaluator.geometry.shape
    building_height = np.asarray(building_height, dtype=np.float32)
    if building_height.shape != (rows, cols) or not np.isfinite(building_height).all():
        raise ValueError("Building raster does not match valid grid")
    raw = [torch.as_tensor(evaluator.maps[s].rss_w.copy(), device=device)
           for s in [c.site_id for c in existing] + candidates]
    if any(x.shape != (3, h, rows, cols) or not torch.isfinite(x).all() or (x < 0).any()
           for x in raw):
        raise ValueError("Invalid candidate RT RSS map")
    pooled = _pool_power(torch.stack(raw).flatten(0, 2), stride)
    y, x = pooled.shape[-2:]
    pooled = pooled.reshape(len(raw), 3, h, y, x)
    valid = torch.as_tensor(evaluator.geometry.copy(), dtype=torch.float32, device=device)
    valid = _pool_power(valid, stride)
    pooled = pooled * (valid > 0)[None, None]
    candidate_power = pooled[len(existing):]
    existing_power = pooled[:len(existing)].flatten(0, 1)
    candidate_input = torch.cat((_encode(candidate_power).flatten(1, 2),
                                 valid.expand(len(candidates), -1, -1, -1)), dim=1)
    building = torch.as_tensor(building_height, device=device)
    pad = (0, (-cols) % stride, 0, (-rows) % stride)
    building = F.max_pool2d(F.pad(building[None, None], pad), stride)[0, 0].clamp(0, 200) / 200
    features = []
    for site in candidates:
        info = evaluator.site_info[site]
        distance = min((np.hypot(info["x_m"] - evaluator.site_info[c.site_id]["x_m"],
                                  info["y_m"] - evaluator.site_info[c.site_id]["y_m"])
                        / extent_m for c in existing), default=1.)
        features.append([info["x_m"] / extent_m + .5, info["y_m"] / extent_m + .5,
                         min(distance, 1.), float(info["type"] == "rooftop")])
    features = torch.tensor(features, dtype=torch.float32, device=device)
    legal, conflicts = candidate_legality(evaluator, existing, candidates, device)
    return RSSCase(evaluator, existing, candidates, budget, features, valid,
                   candidate_power, existing_power, candidate_input, building, legal, conflicts)


class RSSPolicy(nn.Module):
    def __init__(self, height_count, variant="rss", width=32):
        super().__init__()
        if variant not in {"binary", "rss", "joint", "joint_gain"} or width < 1:
            raise ValueError("Invalid RT input mode")
        self.height_count, self.variant, self.width = height_count, variant, width
        if variant in {"joint", "joint_gain"}:
            self.joint_encoder = nn.Sequential(
                nn.Conv2d(12 * height_count + 2, width, 3, padding=1), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(width * 16, width), nn.ReLU())
            extra = 6 if variant == "joint_gain" else 0
            self.actor = _mlp(4 + 3 + width + extra, 1)
            self.value = _mlp(4 + 3 + width + extra, 1)
            return
        self.candidate_encoder = nn.Sequential(
            nn.Conv2d(4 * height_count, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(width * 16, width), nn.ReLU())
        self.state_encoder = nn.Sequential(
            nn.Conv2d(4 * height_count + 1, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(width * 16, width), nn.ReLU())
        self.actor = _mlp(4 + 3 + 2 * width, 1)
        self.value = _mlp(4 + 3 + 2 * width, 1)

    def forward(self, case, selected):
        n = len(case.candidates)
        available = case.available(selected)
        if not available.any():
            raise ValueError("No legal next site")
        counts = case.features.new_tensor([case.budget / 10, len(selected) / 10,
                                           (case.budget - len(selected)) / 10])
        if self.variant in {"joint", "joint_gain"}:
            current = case.joint_state(selected)
            joint = torch.cat((case.candidate_input, current.expand(n, -1, -1, -1)), dim=1)
            embedding = self.joint_encoder(joint)
            marginal = case.marginal_features(selected) if self.variant == "joint_gain" else None
            action_parts = [case.features, counts.expand(n, -1), embedding]
            value_parts = [case.features.mean(0), counts, embedding.mean(0)]
            if marginal is not None:
                action_parts.append(marginal)
                value_parts.append(marginal[available].mean(0))
            action = torch.cat(action_parts, dim=1)
            value_input = torch.cat(value_parts)
            logits = self.actor(action).flatten().masked_fill(~available, -torch.inf)
            return Categorical(logits=logits), self.value(value_input).squeeze(-1)
        candidate_input = case.candidate_input
        if self.variant == "binary":
            threshold = 10 ** ((case.evaluator.config.rss_threshold_dbm - 30) / 10)
            cover = (case.candidate_power >= threshold).float().flatten(1, 2)
            candidate_input = torch.cat((cover, case.valid.expand(n, -1, -1, -1)), dim=1)
        candidate_embedding = self.candidate_encoder(candidate_input)
        state_input = case.state(selected)
        if self.variant == "binary":
            h = case.valid.shape[0]
            # State exposes binary coverage and geometry, not continuous power.
            state_input = torch.cat((state_input[:, :h], state_input[:, 3*h:4*h],
                                      state_input[:, 3*h:4*h], state_input[:, 3*h:4*h],
                                      state_input[:, -1:]), dim=1)
        state_embedding = self.state_encoder(state_input)[0]
        action_features = torch.cat((case.features, counts.expand(n, -1),
                                     candidate_embedding, state_embedding.expand(n, -1)), dim=1)
        logits = self.actor(action_features).flatten().masked_fill(~available, -torch.inf)
        value_features = torch.cat((case.features.mean(0), counts,
                                    candidate_embedding.mean(0), state_embedding))
        return Categorical(logits=logits), self.value(value_features).squeeze(-1)
