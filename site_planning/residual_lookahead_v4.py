"""V4 residual lookahead PPO with exact deterministic single-site frequency search."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.validate_spatial_mappo import refine_channels, viable_actions

FREQUENCIES = np.array([(a, b, c) for a in range(3) for b in range(3) for c in range(3)], dtype=np.int64)


def excess_reward_sequence(scores, greedy_score, step_weight=0.1, terminal_scale=100.0):
    """Weak one-step shaping plus terminal advantage over exact greedy."""
    rewards = step_weight * 10.0 * np.diff(scores).astype(np.float64)
    rewards[-1] += terminal_scale * (scores[-1] - greedy_score)
    return rewards


def gae_from_rewards(rewards, values, lam=1.0):
    """GAE with gamma=1; lam=1 gives undiscounted Monte Carlo returns."""
    rewards = values.new_tensor(rewards)
    advantages = torch.empty_like(values)
    running = values.new_zeros(())
    for step in range(len(rewards)-1, -1, -1):
        next_value = values[step+1] if step+1 < len(values) else values.new_zeros(())
        running = rewards[step] + next_value - values[step] + lam*running
        advantages[step] = running
    return advantages


def normalize_actor_advantages(episodes):
    """Center actor gradients within one PPO update; keep critic returns raw."""
    raw = torch.cat([episode[1] for episode in episodes])
    scale = raw.std(unbiased=False)
    normalized = (raw-raw.mean())/scale.clamp_min(1e-6)
    return list(normalized.split([len(episode[1]) for episode in episodes]))


class IncrementalEvaluator:
    """Exact 27-choice evaluation under CoverageEvaluator's strongest-RSS association."""
    def __init__(self, evaluator, existing, candidates):
        self.evaluator, self.existing, self.candidates = evaluator, list(existing), list(candidates)
        self.maps = {s: evaluator.maps[s].rss_w for s in set(candidates) | {c.site_id for c in existing}}
        self.valid = evaluator.geometry
        self.denominator = max(1, int(self.valid.sum()))
        self.rss_threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
        self.sinr_threshold = 10 ** (evaluator.config.sinr_threshold_db / 10)
        self.roof = np.array([evaluator.site_info.get(s, {}).get("type") == "rooftop" for s in candidates])
        self.conflict = np.zeros((len(candidates), len(candidates)), bool)
        for i, a in enumerate(candidates):
            for j, b in enumerate(candidates):
                self.conflict[i, j] = not evaluator.valid_plan([Choice(a, 0), Choice(b, 0)])

    def state(self, plan):
        powers = np.stack([self.maps[c.site_id] for c in plan]).reshape(-1, *self.valid.shape)
        channels = np.array([ch for c in plan for ch in c.channels()])
        serving = powers.argmax(0)
        best = np.take_along_axis(powers, serving[None], 0)[0]
        serving_channel = channels[serving]
        sums = np.stack([powers[channels == f].sum(0, dtype=np.float64) for f in range(3)])
        own_same = None
        if not self.evaluator.config.same_site_interference:
            own_same = np.zeros(self.valid.shape, dtype=np.float64)
            for i, choice in enumerate(plan):
                for f in range(3):
                    mask = (serving // 3 == i) & (serving_channel == f)
                    if mask.any():
                        own_same[mask] = powers[3*i:3*i+3][channels[3*i:3*i+3] == f].sum(0)[mask]
        current_total = np.take_along_axis(sums, serving_channel[None], 0)[0]
        interference = current_total - (best if own_same is None else own_same)
        sinr = best / (np.maximum(interference, 0) + self.evaluator.noise_w)
        rss_ok = best >= self.rss_threshold
        joint = self.valid & rss_ok & (sinr >= self.sinr_threshold)
        return {"best": best, "channel": serving_channel, "sum": sums,
                "own_same": own_same, "rss_ok": rss_ok, "joint": joint,
                "sinr": sinr, "plan": plan}

    def evaluate_site(self, state, site):
        p = self.maps[site]
        candidate_sector = p.argmax(0)
        candidate_best = np.take_along_axis(p, candidate_sector[None], 0)[0]
        new_serves = candidate_best > state["best"]
        signal = np.where(new_serves, candidate_best, state["best"])
        rss_ok = self.valid & (signal >= self.rss_threshold)
        old_joint = state["joint"]
        results = []
        roof_count = sum(self.evaluator.site_info.get(c.site_id, {}).get("type") == "rooftop"
                         for c in state["plan"])
        zz = np.arange(p.shape[1])[:, None, None]
        yy = np.arange(p.shape[2])[None, :, None]
        xx = np.arange(p.shape[3])[None, None, :]
        rss_rate = np.count_nonzero(rss_ok) / self.denominator
        roof_rate = (roof_count + int(self.evaluator.site_info.get(site, {}).get("type") == "rooftop")) / (len(state["plan"]) + 1)
        # Nine options per chunk keep the 4-height, 256x256 temporary tensors bounded.
        for offset in range(0, 27, 9):
            batch = FREQUENCIES[offset:offset+9]
            selected_channel = np.where(new_serves[None], batch[:, candidate_sector],
                                        state["channel"][None])
            total = state["sum"][selected_channel, zz, yy, xx].copy()
            candidate_own = np.zeros_like(total) if not self.evaluator.config.same_site_interference else None
            for sector in range(3):
                contribution = np.where(selected_channel == batch[:, sector, None, None, None],
                                        p[sector], 0)
                total += contribution
                if candidate_own is not None:
                    candidate_own += contribution
            own = signal if candidate_own is None else np.where(new_serves[None], candidate_own,
                                                                 state["own_same"][None])
            interference = total - own
            joint = rss_ok[None] & (signal[None] /
                    (np.maximum(interference, 0) + self.evaluator.noise_w) >= self.sinr_threshold)
            rates = np.count_nonzero(joint, axis=(1,2,3)) / self.denominator
            gains = np.count_nonzero(joint & ~old_joint[None], axis=(1,2,3)) / self.denominator
            losses = np.count_nonzero(old_joint[None] & ~joint, axis=(1,2,3)) / self.denominator
            for rate, gain, loss in zip(rates, gains, losses):
                score = (rate + self.evaluator.config.rss_weight * rss_rate +
                         self.evaluator.config.rooftop_bonus * roof_rate)
                results.append((score, gain, loss, rss_rate))
        best_index = int(np.argmax([x[0] for x in results]))
        score, gained, lost, rss_rate = results[best_index]
        return Choice(site, tuple(int(x) for x in FREQUENCIES[best_index])), np.array(
            [score, gained, lost, rss_rate], dtype=np.float32)

    def all_marginals(self, state, selected, k, top_m=0):
        allowed = viable_actions(self.evaluator, self.existing, self.candidates, selected, k).numpy()
        valid_indices = np.flatnonzero(allowed)
        if top_m and len(valid_indices) > top_m:
            potential = []
            for i in valid_indices:
                best = self.maps[self.candidates[i]].max(0)
                potential.append(np.count_nonzero(self.valid & ~state["rss_ok"] &
                                                  (best >= self.rss_threshold)))
            valid_indices = valid_indices[np.argsort(potential)[-top_m:]]
            allowed[:] = False
            allowed[valid_indices] = True
        choices = [None] * len(self.candidates)
        margins = np.zeros((len(self.candidates), 5), dtype=np.float32)
        current = self.evaluator.planning_score(state["plan"])
        for i in valid_indices:
            choice, values = self.evaluate_site(state, self.candidates[i])
            choices[i] = choice
            margins[i, :4] = values
            margins[i, 4] = values[0] - current
        return allowed, choices, margins


def sample_randomized_problem(template, master, rng, k, p0_min=2, p0_max=6,
                              attempts=64):
    """Randomize legal fixed sites and their channels using existing independent maps."""
    if not 1 <= p0_min <= p0_max or k < 1:
        raise ValueError("Invalid P0 or K setting")
    count = len(master.candidates)
    maximum = min(p0_max, count-k)
    if maximum < p0_min:
        raise ValueError("Insufficient maps for randomized P0 and K")
    for _ in range(attempts):
        existing_count = int(rng.integers(p0_min, maximum+1))
        order = rng.permutation(count)
        chosen = []
        for index in order:
            index = int(index)
            if all(not master.conflict[index, prior] for prior in chosen):
                chosen.append(index)
                if len(chosen) == existing_count+k:
                    break
        if len(chosen) < existing_count+k:
            continue
        existing = [Choice(master.candidates[i], tuple(int(v) for v in
                    rng.integers(0, template.evaluator.channel_count, size=3)))
                    for i in chosen[:existing_count]]
        chosen_set = set(chosen[:existing_count])
        remaining = [i for i in range(count) if i not in chosen_set]
        problem = object.__new__(IncrementalEvaluator)
        problem.evaluator = template.evaluator
        problem.existing = existing
        problem.candidates = [master.candidates[i] for i in remaining]
        problem.maps = master.maps
        problem.valid = master.valid
        problem.denominator = master.denominator
        problem.rss_threshold = master.rss_threshold
        problem.sinr_threshold = master.sinr_threshold
        problem.roof = master.roof[remaining]
        problem.conflict = master.conflict[np.ix_(remaining, remaining)]
        return problem
    raise ValueError(f"Cannot sample legal randomized P0 with K={k}")


class ResidualPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(12, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU())
        self.global_head = nn.Sequential(nn.Linear(64 * 2 + 3, 128), nn.ReLU())
        self.candidate = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 128))
        self.residual = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(384, 128), nn.Tanh(), nn.Linear(128, 1))
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, image, candidate, marginal, valid, progress):
        pooled = F.adaptive_avg_pool2d(image[None], (32, 32))
        conv = self.conv(pooled)
        g = self.global_head(torch.cat((conv.mean((2, 3)).flatten(),
                                        conv.amax((2, 3)).flatten(), progress)))
        c = self.candidate(candidate)
        residual = self.residual(torch.cat((c, g.expand(len(c), -1)), 1)).flatten()
        x = marginal[valid]
        z = (marginal - x.mean()) / x.std(unbiased=False).clamp_min(1e-4)
        logits = self.alpha * z + residual
        logits = logits.masked_fill(~valid, -1e9)
        pooled_candidates = torch.cat((c[valid].mean(0), c[valid].amax(0)))
        value = self.value(torch.cat((g, pooled_candidates))).squeeze()
        return logits, value

    def forward_batch(self, image, candidate, marginal, valid, progress):
        """One CNN/actor call for a lockstep batch of equally sized candidate pools."""
        conv = self.conv(F.adaptive_avg_pool2d(image, (32, 32)))
        g = self.global_head(torch.cat((conv.mean((2, 3)), conv.amax((2, 3)), progress), 1))
        c = self.candidate(candidate)
        residual = self.residual(torch.cat((c, g[:, None].expand(-1, c.shape[1], -1)), 2)).squeeze(-1)
        count = valid.sum(1).clamp_min(1)
        mean = (marginal * valid).sum(1) / count
        std = (((marginal - mean[:, None]).square() * valid).sum(1) / count).sqrt().clamp_min(1e-4)
        logits = (self.alpha * (marginal - mean[:, None]) / std[:, None] + residual).masked_fill(~valid, -1e9)
        cmean = (c * valid[..., None]).sum(1) / count[:, None]
        cmax = c.masked_fill(~valid[..., None], -1e9).amax(1)
        value = self.value(torch.cat((g, cmean, cmax), 1)).squeeze(-1)
        return logits, value


class MarginalOnlyPolicy:
    """No learned actor or critic: logits are standardized exact one-step gains."""

    def forward_batch(self, image, candidate, marginal, valid, progress):
        count = valid.sum(1).clamp_min(1)
        mean = (marginal * valid).sum(1) / count
        std = (((marginal-mean[:, None]).square()*valid).sum(1)/count).sqrt().clamp_min(1e-4)
        logits = ((marginal-mean[:, None])/std[:, None]).masked_fill(~valid, -1e9)
        return logits, marginal.new_zeros(len(marginal))

    def __call__(self, image, candidate, marginal, valid, progress):
        logits, value = self.forward_batch(image[None], candidate[None],
                                           marginal[None], valid[None], progress[None])
        return logits[0], value[0]


class NoResidualPolicy(MarginalOnlyPolicy):
    """Ablate only the actor residual while retaining the learned critic."""

    def __init__(self, learned):
        self.learned = learned

    def forward_batch(self, image, candidate, marginal, valid, progress):
        logits, _ = super().forward_batch(image, candidate, marginal, valid, progress)
        logits = (self.learned.alpha * logits).masked_fill(~valid, -1e9)
        _, value = self.learned.forward_batch(image, candidate, marginal, valid, progress)
        return logits, value


def observation(problem, state, allowed, margins, selected, k, device, exclusion=True):
    valid = problem.valid
    rss = state["rss_ok"] & valid
    joint_gap = valid & ~state["joint"]
    sinr_margin = np.clip(10 * np.log10(np.maximum(state["sinr"], 1e-12)) -
                          problem.evaluator.config.sinr_threshold_db, -10, 20) / 20
    layers = np.stack([joint_gap.astype(np.float32), rss.astype(np.float32),
                       sinr_margin.astype(np.float32)], 0)
    volume = F.adaptive_avg_pool3d(torch.from_numpy(layers)[None],
                                   (4, valid.shape[1], valid.shape[2]))[0]
    image = volume.permute(1, 0, 2, 3).reshape(12, *valid.shape[1:]).to(device)
    opportunity = np.zeros((len(problem.candidates), 10), np.float32)
    best_gain = np.maximum(margins[:, 4], 0)
    gap16 = F.adaptive_avg_pool2d(
        torch.from_numpy(joint_gap.mean(0).astype(np.float32))[None, None], (16, 16)).flatten()
    for i, site in enumerate(problem.candidates):
        if not allowed[i]:
            continue
        opportunity[i, :5] = [margins[i, 4], margins[i, 1], margins[i, 2],
                              margins[i, 3], float(problem.roof[i])]
        blocked = allowed & problem.conflict[i]
        opportunity[i, 5] = np.dot(best_gain, blocked) if exclusion else 0
        opportunity[i, 6] = blocked.sum() / max(1, len(allowed)) if exclusion else 0
        covered = (problem.maps[site].max(0) >= problem.rss_threshold).astype(np.float32)
        cover16 = F.adaptive_avg_pool2d(torch.from_numpy(covered.mean(0))[None,None],(16,16)).flatten()
        opportunity[i, 7] = float(torch.dot(gap16, cover16) / 256)
        opportunity[i, 8] = len(selected) / 7
        opportunity[i, 9] = (k - len(selected)) / 7
    return (image, torch.from_numpy(opportunity).to(device),
            torch.from_numpy(margins[:, 4]).to(device),
            torch.from_numpy(allowed).to(device),
            torch.tensor([len(selected)/7, (k-len(selected))/7, 1/k], device=device))


def rollout(problem, policy, k, device, sample=True, exclusion=True, top_m=0,
            accelerator=None):
    plan = list(problem.existing)
    chosen_indices, records = [], []
    scores = [problem.evaluator.planning_score(plan)]
    for step in range(k):
        state = problem.state(plan)
        if accelerator is None:
            allowed, choices, margins = problem.all_marginals(state, chosen_indices, k, top_m)
        else:
            masks, choices_batch, margins_batch = accelerator.all_marginals_batch(
                [state], [chosen_indices], [k], top_m)
            allowed, choices, margins = masks[0], choices_batch[0], margins_batch[0]
        obs = observation(problem, state, allowed, margins, chosen_indices, k, device, exclusion)
        logits, value = policy(*obs)
        dist = Categorical(logits=logits)
        action = dist.sample() if sample else logits.argmax()
        index = int(action)
        plan.append(choices[index])
        chosen_indices.append(index)
        scores.append(problem.evaluator.planning_score(plan))
        records.append((obs, action, dist.log_prob(action).detach(), value.detach(), dist.entropy().detach()))
    return plan, records, scores


def train(problems, updates, episodes_per_update, ppo_epochs, seed, device,
          k_min=2, k_max=7, top_m=0, exclusion=True, parallel=False,
          pair_chunk=2, frequency_chunk=9, randomize_p0=False,
          p0_min=2, p0_max=6, step_reward_weight=0.1,
          terminal_reward_scale=100.0, gae_lambda=1.0,
          alpha_final=0.1, entropy_coef=0.01):
    if (not 0 <= step_reward_weight <= 1 or terminal_reward_scale <= 0 or
            not 0 <= gae_lambda <= 1 or not 0 <= alpha_final <= 1 or entropy_coef < 0):
        raise ValueError("Invalid reward or exploration settings")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = ResidualPolicy().to(device)
    policy.alpha.requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    masters = ({id(p): IncrementalEvaluator(p.evaluator, [], sorted(p.maps))
                for p in problems} if randomize_p0 else {})
    if randomize_p0:
        eligible = []
        for p in problems:
            budgets = []
            for k in range(k_min, k_max+1):
                try:
                    sample_randomized_problem(p, masters[id(p)], rng, k, p0_min, p0_max)
                    budgets.append(k)
                except ValueError:
                    pass
            eligible.append((p, budgets))
    else:
        eligible = [(p, [k for k in range(k_min, k_max+1)
                          if len(p.candidates) >= k and viable_actions(
                              p.evaluator, p.existing, p.candidates, [], k).any()]) for p in problems]
    eligible = [(p, budgets) for p, budgets in eligible if budgets]
    if not eligible:
        raise ValueError("No feasible training budgets")
    history = []
    excess_history = []
    positive_history = []
    flip_history = []
    greedy_cache = {}
    accelerator = None
    cached_problem_id = None
    if parallel:
        from site_planning.parallel_v4 import ParallelIncrementalEvaluator
    for update in range(updates):
        progress = update/max(1, updates-1)
        with torch.no_grad():
            policy.alpha.fill_(1.0 + progress*(alpha_final-1.0))
        episodes = []
        if randomize_p0:
            template, budgets = eligible[int(rng.integers(len(eligible)))]
            master = masters[id(template)]
            if parallel and id(template) != cached_problem_id:
                accelerator = ParallelIncrementalEvaluator(
                    master, device, pair_chunk, frequency_chunk)
                cached_problem_id = id(template)
            weights = np.asarray(budgets, dtype=float)
            weights /= weights.sum()
            trajectories = []
            for _ in range(episodes_per_update):
                k = int(rng.choice(budgets, p=weights))
                p = sample_randomized_problem(template, master, rng, k, p0_min, p0_max)
                episode_accelerator = (ParallelIncrementalEvaluator(
                    p, device, pair_chunk, frequency_chunk, shared=accelerator)
                    if parallel else None)
                with torch.no_grad():
                    trajectory = rollout(p, policy, k, device, True,
                                         exclusion, top_m, episode_accelerator)
                    key = (id(p.evaluator), tuple((c.site_id, c.channels())
                                                  for c in p.existing), k)
                    if key not in greedy_cache:
                        greedy_cache[key] = p.evaluator.planning_score(
                            greedy_plan(p, k, episode_accelerator))
                    trajectories.append((*trajectory, greedy_cache[key]))
        elif parallel:
            from site_planning.parallel_v4 import vector_rollout
            p, budgets = eligible[int(rng.integers(len(eligible)))]
            if id(p) != cached_problem_id:
                accelerator = ParallelIncrementalEvaluator(
                    p, device, pair_chunk, frequency_chunk)
                cached_problem_id = id(p)
            weights = np.asarray(budgets, dtype=float)
            weights /= weights.sum()
            sampled = rng.choice(budgets, size=episodes_per_update, p=weights).tolist()
            trajectories = vector_rollout(p, accelerator, policy, sampled,
                                          device, exclusion, top_m)
            augmented = []
            for trajectory, k in zip(trajectories, sampled):
                key = (id(p.evaluator), tuple((c.site_id, c.channels())
                                              for c in p.existing), k)
                if key not in greedy_cache:
                    greedy_cache[key] = p.evaluator.planning_score(greedy_plan(p, k, accelerator))
                augmented.append((*trajectory, greedy_cache[key]))
            trajectories = augmented
        else:
            trajectories = []
        for episode_index in range(episodes_per_update):
            if not parallel and not randomize_p0:
                p, budgets = eligible[int(rng.integers(len(eligible)))]
                weights = np.asarray(budgets, dtype=float)
                weights /= weights.sum()
                k = int(rng.choice(budgets, p=weights))
                with torch.no_grad():
                    basic = rollout(p, policy, k, device, True, exclusion, top_m)
                    key = (id(p.evaluator), tuple((c.site_id, c.channels())
                                                  for c in p.existing), k)
                    if key not in greedy_cache:
                        greedy_cache[key] = p.evaluator.planning_score(greedy_plan(p, k))
                    trajectory = (*basic, greedy_cache[key])
            else:
                trajectory = trajectories[episode_index]
            _, records, scores, greedy_score = trajectory
            old_values = torch.stack([item[3] for item in records])
            rewards = excess_reward_sequence(scores, greedy_score,
                                             step_reward_weight, terminal_reward_scale)
            advantages = gae_from_rewards(rewards, old_values, gae_lambda)
            episodes.append((records, advantages, old_values, float(rewards.sum()),
                             float(scores[-1]-greedy_score)))
        actor_advantages = normalize_actor_advantages(episodes)
        for _ in range(ppo_epochs):
            losses = []
            for episode_index, (records, advantages, old_values, _reward, _excess) in enumerate(episodes):
                for index, (obs, action, old_logp, _, _) in enumerate(records):
                    logits, value = policy(*obs)
                    dist = Categorical(logits=logits)
                    ratio = (dist.log_prob(action) - old_logp).exp()
                    adv = actor_advantages[episode_index][index]
                    actor = -torch.minimum(ratio*adv, ratio.clamp(0.8,1.2)*adv)
                    critic = 0.5*(value-(advantages[index]+old_values[index])).square()
                    losses.append(actor+critic-entropy_coef*dist.entropy())
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
        history.append(float(np.mean([e[3] for e in episodes])))
        excess_history.append(float(np.mean([e[4] for e in episodes])))
        positive_history.append(float(np.mean([e[4] > 1e-12 for e in episodes])))
        if (update+1) % max(1, updates//10) == 0:
            with torch.no_grad():
                flips = []
                for records, *_ in episodes:
                    for obs, *_ in records:
                        logits, _ = policy(*obs)
                        greedy_index = obs[2].masked_fill(~obs[3], -float("inf")).argmax()
                        flips.append(bool(logits.argmax() != greedy_index))
            flip_history.append(float(np.mean(flips)))
            print(f"v4 update {update+1}/{updates}: reward={history[-1]:.4f} "
                  f"excess_pp={100*excess_history[-1]:.3f} "
                  f"positive={positive_history[-1]:.2f} "
                  f"best_excess_pp={100*max(e[4] for e in episodes):.3f} "
                  f"flip={flip_history[-1]:.2f} alpha={float(policy.alpha):.3f}",
                  flush=True)
    policy.training_stats = {"excess_last_10_pp":100*float(np.mean(excess_history[-10:])),
                             "positive_last_10":float(np.mean(positive_history[-10:])),
                             "flip_at_last_log":flip_history[-1],
                             "alpha_final":float(policy.alpha)}
    return policy, history


def greedy_plan(problem, k, accelerator=None):
    plan = list(problem.existing)
    selected = []
    for _ in range(k):
        state = problem.state(plan)
        if accelerator is None:
            allowed, choices, margins = problem.all_marginals(state, selected, k)
        else:
            masks, choices_batch, margins_batch = accelerator.all_marginals_batch(
                [state], [selected], [k])
            allowed, choices, margins = masks[0], choices_batch[0], margins_batch[0]
        index = int(np.argmax(np.where(allowed, margins[:, 4], -np.inf)))
        plan.append(choices[index])
        selected.append(index)
    return plan


def beam_plan(problem, policy, k, device, width=3, beta=0.2, exclusion=True, top_m=0,
              accelerator=None):
    beams = [(list(problem.existing), [], 0.0)]
    for step in range(k):
        expanded = []
        states = [problem.state(plan) for plan, _, _ in beams]
        if accelerator is None:
            evaluations = [problem.all_marginals(s, selected, k, top_m)
                           for s, (_, selected, _) in zip(states, beams)]
        else:
            masks, choices_batch, margins_batch = accelerator.all_marginals_batch(
                states, [item[1] for item in beams], [k]*len(beams), top_m)
            evaluations = list(zip(masks, choices_batch, margins_batch))
        obs_batch = [observation(problem, s, allowed, margins, selected, k, device, exclusion)
                     for s, (allowed, _, margins), (_, selected, _) in zip(states, evaluations, beams)]
        with torch.no_grad():
            if accelerator is None:
                logits_batch = torch.stack([policy(*o)[0] for o in obs_batch])
            else:
                logits_batch = policy.forward_batch(*[torch.stack([o[j] for o in obs_batch])
                                                       for j in range(5)])[0]
            logp_batch = torch.log_softmax(logits_batch, 1)
        for beam_index, (plan, selected, priority) in enumerate(beams):
            allowed, choices, _ = evaluations[beam_index]
            logits = logits_batch[beam_index]
            logp = logp_batch[beam_index]
            for index in torch.topk(logits, min(width, int(allowed.sum()))).indices.tolist():
                next_plan = plan + [choices[index]]
                expanded.append((next_plan, selected + [index],
                                 priority + float(logp[index])))
        if step + 1 < k and beta:
            next_states = [problem.state(plan) for plan, _, _ in expanded]
            if accelerator is None:
                next_evaluations = [problem.all_marginals(s, selected, k, top_m)
                                    for s, (_, selected, _) in zip(next_states, expanded)]
            else:
                masks, choices_batch, margins_batch = accelerator.all_marginals_batch(
                    next_states, [item[1] for item in expanded], [k]*len(expanded), top_m)
                next_evaluations = list(zip(masks, choices_batch, margins_batch))
            next_obs = [observation(problem, s, allowed, margins, selected, k, device, exclusion)
                        for s, (allowed, _, margins), (_, selected, _) in zip(next_states, next_evaluations, expanded)]
            with torch.no_grad():
                if accelerator is None:
                    future = [float(policy(*o)[1]) for o in next_obs]
                else:
                    future = policy.forward_batch(*[torch.stack([o[j] for o in next_obs])
                                                     for j in range(5)])[1].tolist()
            expanded = [(plan, selected, priority + beta*value)
                        for (plan, selected, priority), value in zip(expanded, future)]
        expanded.sort(key=lambda item: item[2], reverse=True)
        beams = expanded[:width]
    return max((item[0] for item in beams), key=problem.evaluator.planning_score)


def one_swap(problem, plan, weak_count=2, accelerator=None):
    evaluator = problem.evaluator
    existing_count = len(problem.existing)
    baseline = evaluator.planning_score(plan)
    loss = []
    for index in range(existing_count, len(plan)):
        reduced = plan[:index]+plan[index+1:]
        loss.append((baseline-evaluator.planning_score(reduced), index))
    result = list(plan)
    for _, index in sorted(loss)[:weak_count]:
        base = result[:index]+result[index+1:]
        base_state = problem.state(base)
        best_score, best = evaluator.planning_score(result), result
        legal = [j for j, site in enumerate(problem.candidates)
                 if site not in {choice.site_id for choice in base} and
                 evaluator.valid_plan(base+[Choice(site,0)])]
        alternatives = (accelerator._score_pairs([base_state], [(0,j) for j in legal])
                        if accelerator is not None else
                        [problem.evaluate_site(base_state, problem.candidates[j]) for j in legal])
        for choice, _ in alternatives:
            trial = base[:index]+[choice]+base[index:]
            score = evaluator.planning_score(trial)
            if score > best_score + 1e-12:
                best_score, best = score, trial
        result = best
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--map-source", choices=("npz","sionna"), default="npz")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--top-m", type=int, default=16, help="0 evaluates all legal sites exactly")
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--beam-beta", type=float, default=0.2)
    parser.add_argument("--no-exclusion", action="store_true")
    parser.add_argument("--no-swap", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--parallel", action="store_true", help="lockstep Torch evaluation and sampling")
    parser.add_argument("--pair-chunk", type=int, default=2)
    parser.add_argument("--frequency-chunk", type=int, default=9)
    parser.add_argument("--randomize-p0", action="store_true",
                        help="sample 2-6 legal existing sites and random channels per train episode")
    parser.add_argument("--p0-min", type=int, default=2)
    parser.add_argument("--p0-max", type=int, default=6)
    parser.add_argument("--step-reward-weight", type=float, default=0.1)
    parser.add_argument("--terminal-reward-scale", type=float, default=100.0)
    parser.add_argument("--gae-lambda", type=float, default=1.0)
    parser.add_argument("--alpha-final", type=float, default=0.1)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--checkpoint", type=Path,
                        help="evaluate a trained v4 checkpoint without retraining")
    parser.add_argument("--zero-learning-control", action="store_true",
                        help="evaluate marginal-only Beam plus the same postprocessing")
    parser.add_argument("--output", type=Path, default=Path("outputs/site_planning/residual_lookahead_v4.json"))
    args = parser.parse_args()
    if (not 2<=args.k_min<=args.k_max<=7 or args.updates<1 or args.episodes_per_update<1 or
            args.ppo_epochs<1 or args.beam_width<1 or args.top_m<0 or
            args.pair_chunk<1 or not 1<=args.frequency_chunk<=27 or
            not 1<=args.p0_min<=args.p0_max or
            not 0<=args.step_reward_weight<=1 or args.terminal_reward_scale<=0 or
            not 0<=args.gae_lambda<=1 or not 0<=args.alpha_final<=1 or
            args.entropy_coef<0):
        parser.error("Invalid training or search settings")
    if args.map_source=="sionna" and args.dataset_code is None:
        parser.error("Sionna requires --dataset-code")
    if args.checkpoint is not None and args.randomize_p0:
        parser.error("--randomize-p0 applies to training; omit --checkpoint")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    start = time.perf_counter()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_info = manifest.get("radio_map_split")
    if split_info is not None:
        from site_planning.build_v4_radiomap_manifest import validate_v4_split_manifest
        split_path = Path(split_info["path"])
        split_bytes = split_path.read_bytes()
        if hashlib.sha256(split_bytes).hexdigest() != split_info["sha256"]:
            raise ValueError("Frozen RadioMap split checksum mismatch")
        frozen_split = json.loads(split_bytes)["regions"]
        validate_v4_split_manifest(manifest, frozen_split)
        if split_info.get("evaluation_group") != "val":
            raise ValueError("v4 evaluation must use RadioMap val regions")
    groups = _load_cases(manifest,args.data_root,EvaluationConfig(**settings["evaluation"]),3,
                         map_source=args.map_source,dataset_code=args.dataset_code,
                         rt_samples_per_tx=args.rt_samples_per_tx)
    train_problems = [IncrementalEvaluator(e,x,c) for _,e,x,c,_ in groups["train"]]
    load_seconds = time.perf_counter()-start
    training_start = time.perf_counter()
    checkpoint = None
    if args.checkpoint is None:
        policy, history = train(train_problems,args.updates,args.episodes_per_update,args.ppo_epochs,
                                args.seed,args.device,args.k_min,args.k_max,args.top_m,
                                not args.no_exclusion,args.parallel,args.pair_chunk,args.frequency_chunk,
                                args.randomize_p0,args.p0_min,args.p0_max,
                                args.step_reward_weight,args.terminal_reward_scale,
                                args.gae_lambda,args.alpha_final,args.entropy_coef)
    else:
        checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if checkpoint.get("architecture_version") != 4:
            raise ValueError("Checkpoint is not v4")
        policy = ResidualPolicy().to(args.device)
        policy.load_state_dict(checkpoint["state_dict"])
        policy.eval()
        history = []
        load_seconds = time.perf_counter()-start
    train_seconds = time.perf_counter()-training_start if args.checkpoint is None else 0.0
    evaluation_start = time.perf_counter()
    rows=[]
    if args.parallel:
        from site_planning.parallel_v4 import (ParallelIncrementalEvaluator,
                                               parallel_inference_plans)
    for region,e,x,c,_ in groups["test"]:
        p=IncrementalEvaluator(e,x,c)
        accelerator = (ParallelIncrementalEvaluator(p,args.device,args.pair_chunk,args.frequency_chunk)
                       if args.parallel else None)
        for k in range(args.k_min,args.k_max+1):
            if len(c)<k or not viable_actions(e,x,c,[],k).any():
                rows.append({"region":region,"k":k,"skipped":"No legal K-site set"})
                continue
            if accelerator is not None:
                zero_policy = MarginalOnlyPolicy()
                specs = {"pure":(policy,1,0.0,args.top_m),
                         "beam":(policy,args.beam_width,args.beam_beta,args.top_m),
                         "greedy":(zero_policy,1,0.0,0)}
                if args.zero_learning_control:
                    specs["zero_beam"] = (zero_policy,args.beam_width,0.0,args.top_m)
                    specs["no_residual_beam"] = (NoResidualPolicy(policy),
                                                  args.beam_width,args.beam_beta,args.top_m)
                with torch.no_grad():
                    plans = parallel_inference_plans(p,accelerator,specs,k,args.device,
                                                     not args.no_exclusion)
                pure,beam,greedy = plans["pure"],plans["beam"],plans["greedy"]
            else:
                with torch.no_grad():
                    pure=rollout(p,policy,k,args.device,False,not args.no_exclusion,
                                 args.top_m)[0]
                    beam=beam_plan(p,policy,k,args.device,args.beam_width,args.beam_beta,
                                   not args.no_exclusion,args.top_m)
                greedy=greedy_plan(p,k)
            enhanced=one_swap(p,beam,accelerator=accelerator) if not args.no_swap else beam
            enhanced=refine_channels(e,enhanced,len(x))
            zero_beam = zero_enhanced = no_residual_beam = no_residual_enhanced = None
            if args.zero_learning_control:
                if accelerator is not None:
                    zero_beam = plans["zero_beam"]
                    no_residual_beam = plans["no_residual_beam"]
                else:
                    with torch.no_grad():
                        zero_beam = beam_plan(p, MarginalOnlyPolicy(), k, args.device,
                                              args.beam_width, 0.0, not args.no_exclusion,
                                              args.top_m)
                        no_residual_beam = beam_plan(p, NoResidualPolicy(policy), k,
                                                      args.device,args.beam_width,
                                                      args.beam_beta,not args.no_exclusion,
                                                      args.top_m)
                zero_enhanced = (one_swap(p, zero_beam, accelerator=accelerator)
                                 if not args.no_swap else zero_beam)
                zero_enhanced = refine_channels(e, zero_enhanced, len(x))
                no_residual_enhanced = (one_swap(p, no_residual_beam, accelerator=accelerator)
                                        if not args.no_swap else no_residual_beam)
                no_residual_enhanced = refine_channels(e, no_residual_enhanced, len(x))
            # Exact greedy is a fallback, so the deployed output never scores below it.
            deployed=max((enhanced,greedy),key=e.planning_score)
            def describe(plan):
                return {"score":e.planning_score(plan),"metrics":e.evaluate(plan),
                        "added":[{"site_id":q.site_id,"channel":list(q.channels())} for q in plan[len(x):]],
                        "valid":e.valid_plan(plan)}
            row={"region":region,"k":k,"baseline":e.evaluate(x),
                         "pure":describe(pure),"beam":describe(beam),
                         "enhanced":describe(enhanced),"greedy":describe(greedy),
                         "deployed":describe(deployed),
                         "fallback_to_greedy":deployed is greedy}
            if zero_enhanced is not None:
                row["zero_learning_beam"] = describe(zero_beam)
                row["zero_learning_enhanced"] = describe(zero_enhanced)
                row["no_residual_beam"] = describe(no_residual_beam)
                row["no_residual_enhanced"] = describe(no_residual_enhanced)
                row["learned_minus_zero_joint_pp"] = 100*(
                    row["enhanced"]["metrics"]["joint_coverage"]-
                    row["zero_learning_enhanced"]["metrics"]["joint_coverage"])
                row["learned_minus_no_residual_joint_pp"] = 100*(
                    row["enhanced"]["metrics"]["joint_coverage"]-
                    row["no_residual_enhanced"]["metrics"]["joint_coverage"])
            rows.append(row)
            print(f"{region} K={k} complete",flush=True)
    result={"architecture_version":4,"map_source":args.map_source,
            "evaluation_split": "val" if split_info is not None else "test",
            "radio_map_split_sha256": split_info["sha256"] if split_info else None,
            "heldout_test_regions": split_info.get("heldout_test_regions") if split_info else None,
            "rt_samples_per_tx":args.rt_samples_per_tx if args.map_source=="sionna" else None,
            "seed":args.seed,"updates":args.updates,"top_m":args.top_m,
            "parallel":args.parallel,"pair_chunk":args.pair_chunk,
            "frequency_chunk":args.frequency_chunk,
            "beam_width":args.beam_width,"exclusion":not args.no_exclusion,
            "swap":not args.no_swap,
            "zero_learning_control":args.zero_learning_control,
            "randomize_p0":(args.randomize_p0 if args.checkpoint is None else
                            checkpoint.get("randomize_p0")),
            "p0_range":([args.p0_min,args.p0_max] if args.randomize_p0 and args.checkpoint is None
                        else checkpoint.get("p0_range") if checkpoint else None),
            "checkpoint_loaded":str(args.checkpoint) if args.checkpoint else None,
            "reward_config":({"step_weight":args.step_reward_weight,
                              "terminal_scale":args.terminal_reward_scale,
                              "gae_lambda":args.gae_lambda,"alpha_final":args.alpha_final,
                              "entropy_coef":args.entropy_coef} if checkpoint is None else
                             checkpoint.get("reward_config")),
            "training_stats":(policy.training_stats if checkpoint is None else
                              checkpoint.get("training_stats")),
            "training_reward_last_10":float(np.mean(history[-10:])) if history else None,
            "train_regions":[q["region"] for q in manifest["train"]],
            "test_regions":[q["region"] for q in manifest["test"]],
            "runtime_seconds":{"load":load_seconds,"train":train_seconds,
                               "evaluation":time.perf_counter()-evaluation_start},
            "rows":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if args.checkpoint is None:
        torch.save({"architecture_version":4,"state_dict":policy.state_dict(),"seed":args.seed,
                    "randomize_p0":args.randomize_p0,"p0_range":[args.p0_min,args.p0_max],
                    "reward_config":result["reward_config"],
                    "training_stats":policy.training_stats},
                   args.output.with_suffix(".pt"))
    print(f"Saved {args.output}",flush=True)


if __name__=="__main__":
    main()
