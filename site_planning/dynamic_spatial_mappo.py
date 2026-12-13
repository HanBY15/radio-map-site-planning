"""Budget-conditioned hierarchical PPO with coverage state updated after every new site."""
from __future__ import annotations

import argparse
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
from site_planning.ppo import plan_with_policy, train_policy_multi
from site_planning.validate_spatial_mappo import (
    exact_k_greedy, feasible_budgets, features, refine_channels, sector_overlap,
    viable_actions,
)


def coverage_state(evaluator, plan, candidates, candidate_power):
    """Current RSS/SINR gaps and each candidate's remaining RSS opportunity."""
    shape = evaluator.geometry.shape
    powers = np.stack([evaluator.maps[c.site_id].rss_w for c in plan]).reshape(-1, *shape)
    channels = np.asarray([ch for c in plan for ch in c.channels()])
    serving = powers.argmax(0)
    signal = np.take_along_axis(powers, serving[None], axis=0)[0]
    grouped = np.stack([powers[channels == ch].sum(0, dtype=np.float64) for ch in range(3)])
    interference = np.take_along_axis(grouped, channels[serving][None], axis=0)[0] - signal
    if not evaluator.config.same_site_interference:
        for site_index, choice in enumerate(plan):
            own = powers[site_index * 3:site_index * 3 + 3]
            for sector, channel in enumerate(choice.channels()):
                served_here = serving == site_index * 3 + sector
                own_same = own[np.asarray(choice.channels()) == channel].sum(0)
                interference[served_here] -= (own_same - own[sector])[served_here]
    sinr = signal / (np.maximum(interference, 0) + evaluator.noise_w)
    valid = evaluator.geometry
    rss_gap = valid & (signal < 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10))
    joint_gap = valid & (rss_gap | (sinr < 10 ** (evaluator.config.sinr_threshold_db / 10)))
    pooled = F.adaptive_avg_pool3d(
        torch.from_numpy(joint_gap.astype(np.float32))[None, None], (4, 6, 6)).flatten()
    candidate_features = []
    denominator = max(1, int(valid.sum()))
    for power in candidate_power:
        reached = power & valid
        by_height = [np.count_nonzero(reached[h] & joint_gap[h]) /
                     max(1, int(valid[h].sum())) for h in range(shape[0])]
        height_bins = F.adaptive_avg_pool1d(torch.tensor(by_height)[None, None], 4).flatten().tolist()
        candidate_features.append([
            np.count_nonzero(reached & rss_gap) / denominator,
            np.count_nonzero(reached & joint_gap) / denominator,
            np.count_nonzero(reached & ~joint_gap) / denominator,
            np.count_nonzero(reached) / denominator,
        ] + height_bins)
    return pooled, torch.tensor(candidate_features, dtype=torch.float32)


def prepare_case(evaluator, existing, candidates, device):
    static = features(evaluator, existing, candidates).to(device)
    threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
    candidate_power = [(evaluator.maps[site].rss_w.max(0) >= threshold)
                       for site in candidates]
    overlap = sector_overlap(evaluator, existing, candidates, device)
    return evaluator, existing, candidates, static, candidate_power, overlap


def gae_advantages(scores, values, lam=0.95):
    rewards = values.new_tensor(np.diff(scores) * 10)
    advantages = torch.empty_like(values)
    running = values.new_zeros(())
    for step in range(len(rewards) - 1, -1, -1):
        next_value = values[step + 1] if step + 1 < len(values) else values.new_zeros(())
        running = rewards[step] + next_value - values[step] + lam * running
        advantages[step] = running
    return advantages


class DynamicPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(83, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.high = nn.Sequential(nn.Linear(128 * 3 + 146, 128), nn.Tanh(), nn.Linear(128, 1))
        self.high_value = nn.Sequential(nn.Linear(128 * 2 + 146, 128), nn.Tanh(), nn.Linear(128, 1))
        self.low = nn.Sequential(nn.Linear(128 * 3 + 146 + 3 + 9, 128), nn.Tanh(), nn.Linear(128, 27))
        self.low_value = nn.Sequential(nn.Linear(128 * 3 + 146, 128), nn.Tanh(), nn.Linear(128, 1))

    def rollout(self, case, k, sample=True, forced_sites=None, forced_channels=None,
                frequency_mode="rl"):
        evaluator, existing, candidates, static, candidate_power, overlap = case
        plan = list(existing)
        selected = []
        high_logp, low_logp, high_values, low_values = [], [], [], []
        scores = [evaluator.planning_score(plan)]
        for step in range(k):
            gap, opportunity = coverage_state(evaluator, plan, candidates, candidate_power)
            encoded = self.encoder(torch.cat((static, opportunity.to(static.device)), dim=1))
            global_mean = encoded.mean(0)
            selected_mean = encoded[selected].mean(0) if selected else torch.zeros_like(global_mean)
            context = torch.cat((global_mean, selected_mean, gap.to(static.device),
                                 static.new_tensor([(k - step) / 7, scores[-1]])))
            high_values.append(self.high_value(context).squeeze())
            logits = self.high(torch.cat((encoded, context.expand(len(candidates), -1)), 1)).flatten()
            allowed = viable_actions(evaluator, existing, candidates, selected, k).to(static.device)
            dist = Categorical(logits=logits.masked_fill(~allowed, -1e9))
            action = (torch.tensor(forced_sites[step], device=static.device) if forced_sites is not None else
                      dist.sample() if sample else dist.logits.argmax())
            high_logp.append(dist.log_prob(action))
            site_index = int(action)
            if frequency_mode == "greedy":
                best_score, code = float("-inf"), 0
                for option in range(27):
                    channels = (option // 9, (option // 3) % 3, option % 3)
                    score = evaluator.planning_score(plan + [Choice(candidates[site_index], channels)])
                    if score > best_score:
                        best_score, code = score, option
                low_values.append(static.new_zeros(()))
                low_logp.append(static.new_zeros(()))
            else:
                low_context = torch.cat((encoded[site_index], context))
                low_values.append(self.low_value(low_context).squeeze())
                counts = static.new_zeros(3)
                conflict = static.new_zeros((3, 3))
                for prior_index, prior in enumerate(plan):
                    map_index = (prior_index if prior_index < len(existing) else
                                 len(existing) + selected[prior_index - len(existing)])
                    for sector, channel in enumerate(prior.channels()):
                        counts[channel] += 1
                        conflict[:, channel] += overlap[len(existing) + site_index, map_index, :, sector]
                normalizer = max(1, len(plan) * 3)
                low_input = torch.cat((low_context, counts / normalizer,
                                       conflict.flatten() / normalizer))
                low_dist = Categorical(logits=self.low(low_input))
                channel_action = (torch.tensor(forced_channels[step], device=static.device)
                                  if forced_channels is not None else
                                  low_dist.sample() if sample else low_dist.logits.argmax())
                low_logp.append(low_dist.log_prob(channel_action))
                code = int(channel_action)
            plan.append(Choice(candidates[site_index], (code // 9, (code // 3) % 3, code % 3)))
            selected.append(site_index)
            scores.append(evaluator.planning_score(plan))
        return (plan, torch.stack(high_logp), torch.stack(low_logp),
                torch.stack(high_values), torch.stack(low_values), scores)


def train(cases, updates, seed, k_min, k_max, device, episodes_per_update=12,
          ppo_epochs=2, gae_lambda=0.95, frequency_mode="rl"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = DynamicPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    prepared = [(prepare_case(e, x, c, device), feasible_budgets(e, x, c, k_min, k_max))
                for e, x, c in cases]
    prepared = [item for item in prepared if item[1]]
    if not prepared:
        raise ValueError(f"No training region can place K >= {k_min} legal sites")
    history = []
    for update in range(updates):
        trajectories = []
        for _ in range(episodes_per_update):
            case, budgets = prepared[int(rng.integers(len(prepared)))]
            k = int(rng.choice(budgets))
            with torch.no_grad():
                plan, old_h, old_l, old_hv, old_lv, scores = policy.rollout(
                    case, k, frequency_mode=frequency_mode)
            chosen = [case[2].index(c.site_id) for c in plan[len(case[1]):]]
            channels = [c.channels()[0] * 9 + c.channels()[1] * 3 + c.channels()[2]
                        for c in plan[len(case[1]):]]
            high_adv = gae_advantages(scores, old_hv, gae_lambda)
            low_adv = (gae_advantages(scores, old_lv, gae_lambda)
                       if frequency_mode == "rl" else old_lv)
            trajectories.append((case, k, chosen, channels, old_h, old_l, old_hv, old_lv,
                                 high_adv, low_adv, (scores[-1] - scores[0]) * 10))
        for _ in range(ppo_epochs):
            losses = []
            for case, k, chosen, channels, old_h, old_l, old_hv, old_lv, high_adv, low_adv, _reward in trajectories:
                _, new_h, new_l, high_v, low_v, _ = policy.rollout(
                    case, k, forced_sites=chosen, forced_channels=channels,
                    frequency_mode=frequency_mode)
                high_ratio = (new_h - old_h).exp()
                low_ratio = (new_l - old_l).exp()
                high_loss = -torch.minimum(high_ratio * high_adv,
                                            high_ratio.clamp(0.8, 1.2) * high_adv).mean()
                low_loss = (-torch.minimum(low_ratio * low_adv,
                                            low_ratio.clamp(0.8, 1.2) * low_adv).mean()
                            if frequency_mode == "rl" else high_loss.new_zeros(()))
                value_loss = 0.5 * (high_v - (high_adv + old_hv)).square().mean()
                if frequency_mode == "rl":
                    value_loss = value_loss + 0.5 * (low_v - (low_adv + old_lv)).square().mean()
                losses.append(high_loss + low_loss + value_loss)
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
        history.append(float(np.mean([item[-1] for item in trajectories])))
        if (update + 1) % max(1, updates // 10) == 0:
            print(f"Training update {update + 1}/{updates}: reward={history[-1]:.4f}", flush=True)
    return policy, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compare-current", action="store_true")
    parser.add_argument("--compare-greedy", action="store_true")
    parser.add_argument("--frequency-refine", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--frequency-mode", choices=("rl", "greedy"), default="rl")
    parser.add_argument("--output", type=Path, default=Path("outputs/site_planning/dynamic_spatial_mappo.json"))
    args = parser.parse_args()
    if (not 2 <= args.k_min <= args.k_max <= 7 or args.updates < 1 or
            args.episodes_per_update < 1 or args.ppo_epochs < 1 or
            not 0 <= args.gae_lambda <= 1):
        parser.error("Invalid budget or training schedule")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("--dataset-code required for Sionna RT")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"CUDA unavailable: {args.device}")
    started = time.perf_counter()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if settings["channel_count"] != 3:
        parser.error("This planner requires three channels")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings["evaluation"]), 3,
                         map_source=args.map_source, dataset_code=args.dataset_code,
                         rt_samples_per_tx=args.rt_samples_per_tx)
    train_cases = [(e, x, c) for _, e, x, c, _ in groups["train"]]
    test_cases = [(name, e, x, c) for name, e, x, c, _ in groups["test"]]
    policy, history = train(train_cases, args.updates, args.seed, args.k_min, args.k_max,
                            args.device, args.episodes_per_update, args.ppo_epochs,
                            args.gae_lambda, args.frequency_mode)
    train_seconds = time.perf_counter() - started
    feasible_train = {k for e, x, c in train_cases for k in feasible_budgets(e, x, c, args.k_min, args.k_max)}
    rows = []
    for k in range(args.k_min, args.k_max + 1):
        eligible = [(e, x, c, k) for e, x, c in train_cases if k in feasible_budgets(e, x, c, k, k)]
        old_policy = (train_policy_multi(eligible, multi_agent=True, updates=args.updates,
                                        episodes_per_update=max(2, args.episodes_per_update),
                                        ppo_epochs=args.ppo_epochs, seed=args.seed, device=args.device)[0]
                      if args.compare_current and eligible else None)
        for region, evaluator, existing, candidates in test_cases:
            if k not in feasible_train or k not in feasible_budgets(evaluator, existing, candidates, k, k):
                rows.append({"region": region, "k": k, "skipped": "No legal K-site set in train or test", "methods": {}})
                continue
            case = prepare_case(evaluator, existing, candidates, args.device)
            with torch.no_grad():
                plan = policy.rollout(case, k, sample=False,
                                      frequency_mode=args.frequency_mode)[0]
            plans = {"dynamic": plan}
            if old_policy is not None:
                plans["current_mappo"] = plan_with_policy(old_policy, evaluator, existing, candidates, k)
            if args.compare_greedy:
                plans["exact_k_greedy"] = exact_k_greedy(evaluator, existing, candidates, k)
            row = {"region": region, "k": k, "baseline": evaluator.evaluate(existing), "methods": {}}
            for name, raw_plan in plans.items():
                pre_score = evaluator.planning_score(raw_plan)
                final_plan = (refine_channels(evaluator, raw_plan, len(existing))
                              if args.frequency_refine and name != "exact_k_greedy" else raw_plan)
                row["methods"][name] = {
                    "added": [{"site_id": c.site_id, "channel": list(c.channels())}
                              for c in final_plan[len(existing):]],
                    "added_count": len(final_plan) - len(existing),
                    "valid": evaluator.valid_plan(final_plan),
                    "metrics": evaluator.evaluate(final_plan),
                    "planning_score_before_frequency_refine": pre_score,
                    "planning_score": evaluator.planning_score(final_plan),
                }
            rows.append(row)
    result = {"architecture_version": 3, "kind": "dynamic_spatial_mappo",
              "seed": args.seed, "updates": args.updates, "map_source": args.map_source,
              "gae_lambda": args.gae_lambda,
              "rt_samples_per_tx": args.rt_samples_per_tx if args.map_source == "sionna" else None,
              "frequency_refinement": args.frequency_refine,
              "frequency_mode": args.frequency_mode,
              "train_regions": [x["region"] for x in manifest["train"]],
              "test_regions": [x["region"] for x in manifest["test"]],
              "training_reward_last_10": float(np.mean(history[-10:])),
              "parameters": sum(p.numel() for p in policy.parameters()),
              "runtime_seconds": {"train_including_rt_warmup": train_seconds,
                                  "evaluation": time.perf_counter() - started - train_seconds},
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    torch.save({"architecture_version": 3, "state_dict": policy.state_dict(),
                "train_regions": result["train_regions"], "seed": args.seed,
                "frequency_mode": args.frequency_mode}, args.output.with_suffix(".pt"))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
