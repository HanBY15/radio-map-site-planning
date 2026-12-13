"""Spatial hierarchical MAPPO pilot on synthetic or existing NPZ radio maps."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, SiteMaps
from site_planning.compare_regions import _load_cases
from site_planning.ppo import plan_with_policy, train_policy_multi


def exact_k_greedy(evaluator, existing, candidates, k):
    plan = list(existing)
    for _ in range(k):
        best = None
        for site in candidates:
            if site in {choice.site_id for choice in plan}:
                continue
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        trial = plan + [Choice(site, (a, b, c))]
                        if evaluator.valid_plan(trial):
                            score = evaluator.planning_score(trial)
                            if best is None or score > best[0]:
                                best = (score, trial)
        if best is None:
            raise ValueError(f"Cannot place {k} legal sites")
        plan = best[1]
    return plan


def refine_channels(evaluator, plan, existing_count, passes=2):
    """Coordinate search over all 27 sector-channel tuples per added site."""
    result = list(plan)
    current = evaluator.planning_score(result)
    for _ in range(passes):
        improved = False
        for index in range(existing_count, len(result)):
            best_choice, best_score = result[index], current
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        if (a, b, c) == result[index].channels():
                            continue
                        trial = list(result)
                        trial[index] = Choice(result[index].site_id, (a, b, c))
                        score = evaluator.planning_score(trial)
                        if score > best_score + 1e-12:
                            best_choice, best_score = trial[index], score
            if best_choice != result[index]:
                result[index] = best_choice
                current = best_score
                improved = True
        if not improved:
            break
    return result


def make_case(seed: int, count: int = 12):
    rng = np.random.default_rng(seed)
    size = 12
    yy, xx = np.mgrid[:size, :size]
    positions = [(1, 1)] + [(int(x), int(y)) for x, y in
                            rng.uniform(0, size - 1, (count, 2))]
    maps, info = {}, {}
    for i, (x, y) in enumerate(positions):
        name = f"site_{i}"
        sectors = []
        for sector in range(3):
            angle = 2 * np.pi * sector / 3
            directional = np.maximum(0.2, 1 + 0.7 *
                                     ((xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)) /
                                     (np.hypot(xx - x, yy - y) + 1))
            distance = (xx - x) ** 2 + (yy - y) ** 2
            shadow = rng.uniform(0.75, 1.0, (size, size))
            sectors.append(5e-13 * directional * shadow / (1 + distance / 3))
        power = np.asarray(sectors, dtype=np.float32)[:, None]
        maps[name] = SiteMaps(name, power, power > 0)
        info[name] = {"x_m": x * 100.0, "y_m": y * 100.0,
                      "type": "rooftop" if i % 2 else "roadside"}
    config = EvaluationConfig(rss_threshold_dbm=-105, sinr_threshold_db=0,
                              min_site_spacing_m=50)
    evaluator = CoverageEvaluator(maps, np.ones((1, size, size), bool), config, 3, info)
    existing = [Choice("site_0", (0, 1, 2))]
    candidates = [f"site_{i}" for i in range(1, count + 1)]
    return evaluator, existing, candidates


def features(evaluator, existing, candidates):
    threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
    baseline = np.maximum.reduce([evaluator.maps[c.site_id].rss_w.max(0) for c in existing])
    deficit = torch.as_tensor((baseline < threshold).mean(0).astype(np.float32))[None, None]
    coords = [(info["x_m"], info["y_m"]) for info in evaluator.site_info.values()]
    scale = max(1.0, max(max(abs(x), abs(y)) for x, y in coords))
    rows = []
    for site in candidates:
        power = evaluator.maps[site].rss_w.max(0)
        signal = torch.as_tensor(np.clip(np.log10(np.maximum(power / threshold, 1e-8)), -2, 2).mean(0),
                                 dtype=torch.float32)[None, None]
        image = torch.cat((signal, deficit), 1)
        pooled = F.adaptive_avg_pool2d(image, (6, 6)).flatten()
        meta = evaluator.site_info[site]
        rows.append(torch.cat((pooled, torch.tensor([
            meta["x_m"] / scale, meta["y_m"] / scale,
            float(meta["type"] == "rooftop")]))))
    return torch.stack(rows)


@lru_cache(maxsize=16)
def _sector_overlap(evaluator, existing, candidates):
    """Coarse spatial overlap for each ordered pair of sites and sectors."""
    threshold = 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
    site_ids = [choice.site_id for choice in existing] + list(candidates)
    rows = []
    for site_id in site_ids:
        power = evaluator.maps[site_id].rss_w
        covered = (power >= threshold).mean(axis=1).astype(np.float32)
        pooled = F.adaptive_avg_pool2d(torch.from_numpy(covered), (6, 6)).flatten(1)
        rows.append(F.normalize(pooled, p=2, dim=1))
    flat = torch.stack(rows).reshape(-1, 36)
    count = len(site_ids)
    return (flat @ flat.T).reshape(count, 3, count, 3).permute(0, 2, 1, 3).contiguous()


def sector_overlap(evaluator, existing, candidates, device):
    return _sector_overlap(evaluator, tuple(existing), tuple(candidates)).to(device)


@lru_cache(maxsize=20000)
def _viable_actions_cached(evaluator, existing, candidates, selected, k):
    """Mask actions that cannot be extended to exactly K legal sites."""
    remaining = [i for i, site in enumerate(candidates)
                 if i not in selected and evaluator.valid_plan(
                     list(existing) + [Choice(candidates[j], 0) for j in selected] + [Choice(site, 0)])]

    def extend(pool, needed):
        if needed == 0:
            return True
        if len(pool) < needed:
            return False
        for offset, index in enumerate(pool):
            next_pool = [other for other in pool[offset + 1:]
                         if evaluator.valid_plan([Choice(candidates[index], 0),
                                                  Choice(candidates[other], 0)])]
            if extend(next_pool, needed - 1):
                return True
        return False

    allowed = torch.zeros(len(candidates), dtype=torch.bool)
    for index in remaining:
        pool = [other for other in remaining if other != index and
                evaluator.valid_plan([Choice(candidates[index], 0), Choice(candidates[other], 0)])]
        allowed[index] = extend(pool, k - len(selected) - 1)
    return allowed


def viable_actions(evaluator, existing, candidates, selected, k):
    return _viable_actions_cached(evaluator, tuple(existing), tuple(candidates),
                                  tuple(selected), k)


class SpatialPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(75, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.high = nn.Sequential(nn.Linear(128 * 3 + 2, 128), nn.Tanh(), nn.Linear(128, 1))
        self.low = nn.Sequential(nn.Linear(128 * 3 + 3 + 3 + 9, 128), nn.Tanh(), nn.Linear(128, 27))
        self.high_value = nn.Sequential(nn.Linear(128 * 2 + 2, 128), nn.Tanh(), nn.Linear(128, 1))
        self.low_value = nn.Sequential(nn.Linear(128 * 2 + 2, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward_episode(self, raw, evaluator, existing, candidates, k, sample=True,
                        forced_sites=None, forced_channels=None):
        encoded = self.encoder(raw)
        global_mean = encoded.mean(0)
        selected, high_logps = [], []
        for step in range(k):
            picked_mean = (encoded[selected].mean(0) if selected else torch.zeros_like(global_mean))
            state = torch.cat((global_mean, picked_mean,
                               raw.new_tensor([k / 7, step / 7])))
            inp = torch.cat((encoded, state.expand(len(candidates), -1)), -1)
            logits = self.high(inp).flatten()
            allowed = viable_actions(evaluator, existing, candidates, selected, k).to(logits.device)
            if not allowed.any():
                raise ValueError(f"Fewer than {k} mutually legal candidates")
            dist = Categorical(logits=logits.masked_fill(~allowed, -1e9))
            action = (torch.tensor(forced_sites[step], device=logits.device) if forced_sites is not None else
                      dist.sample() if sample else logits.masked_fill(~allowed, -1e9).argmax())
            selected.append(int(action))
            high_logps.append(dist.log_prob(action))
        picked_mean = encoded[selected].mean(0)
        value_state = torch.cat((global_mean, picked_mean, raw.new_tensor([k / 7, 1.])))
        high_value = self.high_value(value_state).squeeze()
        low_value = self.low_value(value_state).squeeze()
        low_logps, choices = [], []
        overlap = sector_overlap(evaluator, existing, candidates, raw.device)
        prior_choices = list(existing)
        prior_indices = list(range(len(existing)))
        for slot, index in enumerate(selected):
            channel_counts = raw.new_zeros(3)
            conflict = raw.new_zeros((3, 3))
            current_index = len(existing) + index
            for prior_index, prior_choice in zip(prior_indices, prior_choices):
                for prior_sector, channel in enumerate(prior_choice.channels()):
                    channel_counts[channel] += 1
                    conflict[:, channel] += overlap[current_index, prior_index, :, prior_sector]
            normalizer = max(1, len(prior_choices) * 3)
            local = torch.cat((encoded[index], global_mean, picked_mean,
                               raw.new_tensor([k / 7, len(selected) / 7, slot / 7]),
                               channel_counts / normalizer, conflict.flatten() / normalizer))
            dist = Categorical(logits=self.low(local))
            action = (torch.tensor(forced_channels[slot], device=dist.logits.device) if forced_channels is not None else
                      dist.sample() if sample else dist.logits.argmax())
            a = int(action)
            choices.append(Choice(candidates[index], (a // 9, (a // 3) % 3, a % 3)))
            prior_choices.append(choices[-1])
            prior_indices.append(current_index)
            low_logps.append(dist.log_prob(action))
        return existing + choices, torch.stack(high_logps), torch.stack(low_logps), high_value, low_value


def feasible_budgets(evaluator, existing, candidates, k_min, k_max):
    return [k for k in range(k_min, k_max + 1)
            if len(candidates) >= k and viable_actions(
                evaluator, existing, candidates, [], k).any().item()]


def train(cases, updates, seed, k_min=2, k_max=7, device="cpu", eval_workers=1):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = SpatialPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    prepared = [(e, x, c, feasible_budgets(e, x, c, k_min, k_max)) for e, x, c in cases]
    prepared = [case for case in prepared if case[3]]
    if not prepared:
        raise ValueError(f"No training region can place K >= {k_min} legal new sites")
    prepared = [(e, x, c, feasible, features(e, x, c).to(device), e.planning_score(x))
                for e, x, c, feasible in prepared]
    print(f"Loaded maps and spatial features for {len(prepared)} training regions", flush=True)
    pool = ThreadPoolExecutor(max_workers=eval_workers) if eval_workers > 1 else None
    history = []
    for update in range(updates):
        records = []
        for _ in range(12):
            evaluator, existing, candidates, feasible, raw, baseline_score = prepared[int(rng.integers(len(prepared)))]
            k = int(rng.choice(feasible))
            with torch.no_grad():
                plan, high_lp, low_lp, high_v, low_v = policy.forward_episode(
                    raw, evaluator, existing, candidates, k)
            chosen = [candidates.index(c.site_id) for c in plan[len(existing):]]
            channels = [c.channels()[0] * 9 + c.channels()[1] * 3 + c.channels()[2]
                        for c in plan[len(existing):]]
            records.append((evaluator, existing, candidates, k, raw, chosen, channels,
                            high_lp, low_lp, float(high_v), float(low_v), plan, baseline_score))
        if pool is None:
            scores = [record[0].planning_score(record[-2]) for record in records]
        else:
            scores = list(pool.map(lambda record: record[0].planning_score(record[-2]), records))
        records = [record[:-2] + ((score - record[-1]) * 10,)
                   for record, score in zip(records, scores)]
        for _epoch in range(2):
            losses = []
            for evaluator, existing, candidates, k, raw, chosen, channels, old_h, old_l, old_hv, old_lv, reward in records:
                _, high_lp, low_lp, high_v, low_v = policy.forward_episode(
                    raw, evaluator, existing, candidates, k,
                    forced_sites=chosen, forced_channels=channels)
                high_ratio = (high_lp - old_h).exp()
                low_ratio = (low_lp - old_l).exp()
                high_adv, low_adv = reward - old_hv, reward - old_lv
                high_loss = -torch.minimum(high_ratio * high_adv,
                                            high_ratio.clamp(0.8, 1.2) * high_adv).mean()
                low_loss = -torch.minimum(low_ratio * low_adv,
                                           low_ratio.clamp(0.8, 1.2) * low_adv).mean()
                critic = 0.5 * ((high_v - reward) ** 2 + (low_v - reward) ** 2)
                losses.append(high_loss + low_loss + critic)
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
        history.append(float(np.mean([x[-1] for x in records])))
        if (update + 1) % max(1, updates // 10) == 0:
            print(f"Training update {update + 1}/{updates}", flush=True)
    if pool is not None:
        pool.shutdown()
    return policy, history


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, help="Train/test region manifest, as in compare_regions")
    parser.add_argument("--data-root", type=Path, help="Directory containing region/rss/*.npz")
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--dataset-code", type=Path,
                        help="three_sector_dataset source, required for --map-source sionna")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--compare-current", action="store_true")
    parser.add_argument("--compare-greedy", action="store_true")
    parser.add_argument("--frequency-refine", action=argparse.BooleanOptionalAction,
                        default=True, help="Jointly reassign sector channels after site selection")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-workers", type=int, default=1,
                        help="CPU threads for independent plan scoring (try 2-4)")
    parser.add_argument("--output", type=Path, default=Path("outputs/site_planning/spatial_pilot.json"))
    args = parser.parse_args()
    if not 2 <= args.k_min <= args.k_max <= 7:
        parser.error("Require 2 <= --k-min <= --k-max <= 7")
    if bool(args.manifest) != bool(args.data_root):
        parser.error("--manifest and --data-root must be used together")
    if args.map_source == "sionna" and (not args.manifest or args.dataset_code is None):
        parser.error("--map-source sionna requires --manifest and --dataset-code")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"CUDA unavailable: {args.device}")
    if args.eval_workers < 1:
        parser.error("--eval-workers must be positive")
    if args.manifest:
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        if settings["channel_count"] != 3:
            parser.error("This pilot requires exactly 3 channels")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]), 3,
                             map_source=args.map_source, dataset_code=args.dataset_code,
                             rt_samples_per_tx=args.rt_samples_per_tx)
        train_cases = [(e, x, c) for _, e, x, c, _ in groups["train"]]
        test_cases = [(name, e, x, c) for name, e, x, c, _ in groups["test"]]
        kind = "rt_map_pilot" if args.map_source == "sionna" else "npz_rt_map_pilot"
    else:
        train_cases = [make_case(args.seed + i) for i in range(2)]
        test_cases = [("synthetic_test", *make_case(args.seed + 100))]
        kind = "synthetic_feasibility_only"
    load_seconds = time.perf_counter() - started
    feasibility = {name: feasible_budgets(e, x, c, args.k_min, args.k_max)
                   for name, e, x, c in test_cases}
    train_feasibility = [feasible_budgets(e, x, c, args.k_min, args.k_max)
                         for e, x, c in train_cases]
    available_train_k = set(k for feasible in train_feasibility for k in feasible)
    policy, history = train(train_cases, args.updates, args.seed,
                            args.k_min, args.k_max, args.device, args.eval_workers)
    train_seconds = time.perf_counter() - started - load_seconds
    rows = []
    for k in range(args.k_min, args.k_max + 1):
        old_policy = None
        eligible_train = [case for case, feasible in zip(train_cases, train_feasibility)
                          if k in feasible]
        if args.compare_current and eligible_train and any(k in feasibility[name] for name, *_ in test_cases):
            old_policy, _ = train_policy_multi([(e, x, c, k) for e, x, c in eligible_train],
                                                multi_agent=True, updates=args.updates,
                                                episodes_per_update=12, ppo_epochs=1,
                                                seed=args.seed, device=args.device)
        for region, evaluator, existing, candidates in test_cases:
            if k not in feasibility[region] or k not in available_train_k:
                reason = (f"Only {len(candidates)} candidates or no legal K-site set"
                          if k not in feasibility[region] else
                          "No training region has a legal K-site set")
                rows.append({"region": region, "k": k, "skipped": reason, "methods": {}})
                print(f"SKIP {region} K={k}: {reason}", flush=True)
                continue
            raw = features(evaluator, existing, candidates).to(args.device)
            with torch.no_grad():
                ours = policy.forward_episode(raw, evaluator, existing, candidates, k, False)[0]
            plans = {"spatial": ours}
            if old_policy is not None:
                plans["current_mappo"] = plan_with_policy(old_policy, evaluator, existing, candidates, k)
            if args.compare_greedy:
                plans["exact_k_greedy"] = exact_k_greedy(evaluator, existing, candidates, k)
            unrefined = {name: evaluator.planning_score(plan) for name, plan in plans.items()}
            if args.frequency_refine:
                for name in ("spatial", "current_mappo"):
                    if name in plans:
                        plans[name] = refine_channels(evaluator, plans[name], len(existing))
            row = {"region": region, "k": k,
                   "baseline_joint_coverage": evaluator.evaluate(existing)["joint_coverage"],
                   "methods": {}}
            for name, plan in plans.items():
                row["methods"][name] = {
                    "added_count": len(plan) - len(existing),
                    "added": [{"site_id": c.site_id, "channel": list(c.channels())}
                              for c in plan[len(existing):]],
                    "valid": evaluator.valid_plan(plan),
                    "metrics": evaluator.evaluate(plan),
                    "planning_score": evaluator.planning_score(plan),
                    "planning_score_before_frequency_refine": unrefined[name]}
            rows.append(row)
    result = {"kind": kind, "seed": args.seed,
              "frequency_refinement": args.frequency_refine,
              "runtime_seconds": {"load": load_seconds, "train_including_rt_warmup": train_seconds,
                                  "evaluation": time.perf_counter() - started - load_seconds - train_seconds},
              "train_feasible_budgets": train_feasibility,
              "test_feasible_budgets": feasibility,
              "updates": args.updates, "parameters": sum(p.numel() for p in policy.parameters()),
              "training_reward_last_10": float(np.mean(history[-10:])), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    torch.save({"state_dict": policy.state_dict(), "seed": args.seed,
                "architecture_version": 2,
                "frequency_refinement": args.frequency_refine,
                "train_regions": [x["region"] for x in manifest["train"]] if args.manifest else
                ["synthetic_0", "synthetic_1"]}, args.output.with_suffix(".pt"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
