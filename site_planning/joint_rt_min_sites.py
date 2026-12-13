"""Train shared MAPPO to reach a joint-coverage target with few new sites.

Both policies use the same P0, target, candidate pool, maximum budget and
one-step frequency refinement. Existing fixed-K experiments remain separate.
"""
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

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.joint_rt_mappo import (
    PERMUTATIONS, SharedAgentMAPPO, _candidate_features, _case, _local_features,
    _obs, _returns, _sample, expand_train_manifest, prepare_frozen_train_scenes,
    randomize_training_case,
)
from site_planning.validate_spatial_mappo import viable_actions


def target_for(evaluator, existing, gain_pp, absolute):
    initial = evaluator.evaluate(existing)["joint_coverage"]
    target = absolute if absolute is not None else initial + gain_pp / 100
    return initial, target


def _rank(evaluator, plan):
    metrics = evaluator.evaluate(plan)
    return metrics["joint_coverage"], evaluator.planning_score(plan)


def refine_frequencies(evaluator, plan, existing_count, passes):
    """Common deterministic one-site-at-a-time frequency improvement."""
    plan = list(plan)
    for _ in range(passes):
        changed = False
        for pos in range(existing_count, len(plan)):
            best, best_rank = plan[pos], _rank(evaluator, plan)
            for channels in PERMUTATIONS:
                trial = list(plan)
                trial[pos] = Choice(plan[pos].site_id, channels)
                rank = _rank(evaluator, trial)
                if rank > best_rank:
                    best, best_rank = trial[pos], rank
            changed |= best != plan[pos]
            plan[pos] = best
        if not changed:
            break
    return plan


def greedy_min_sites(case, k_max, target, frequency_passes):
    _, evaluator, existing, candidates, _ = case
    plan = list(existing)
    selected = []
    if evaluator.evaluate(plan)["joint_coverage"] + 1e-12 >= target:
        return plan
    for _ in range(k_max):
        mask = viable_actions(evaluator, existing, candidates, selected,
                              len(selected) + 1).numpy()
        best = None
        for index in np.flatnonzero(mask):
            for channels in PERMUTATIONS:
                trial = plan + [Choice(candidates[index], channels)]
                rank = _rank(evaluator, trial)
                if best is None or rank > best[0]:
                    best = rank, int(index), trial[-1]
        if best is None:
            break
        selected.append(best[1])
        plan.append(best[2])
        plan = refine_frequencies(evaluator, plan, len(existing), frequency_passes)
        if evaluator.evaluate(plan)["joint_coverage"] + 1e-12 >= target:
            break
    return plan


def rollout_min_sites(case, policy, k_max, target, frequency_passes,
                      device, sample):
    _, evaluator, existing, candidates, bank = case
    features = _candidate_features(evaluator, candidates).to(device)
    plan = list(existing)
    agents, azimuths, freq_codes, selected, records = [], [], [], [], []
    old_joint = evaluator.evaluate(plan)["joint_coverage"]
    if old_joint + 1e-12 >= target:
        return plan, records
    for _ in range(k_max):
        obs = _obs(evaluator, plan, agents, azimuths, freq_codes, candidates,
                   features, selected, k_max, bank.bins, 0, 1, 0, device,
                   required_sites=len(selected) + 1)
        # The last global feature carries the remaining target gap for both
        # actor and critic; different P0 layouts can have different targets.
        obs[1][-1] = target - old_joint
        if not bool(obs[4].any()):
            break
        with torch.no_grad():
            site_logits, _, _, value = policy(*obs[:4])
        site_action, site_logp = _sample(site_logits, sample, obs[4])
        site = candidates[site_action]
        rf_local = _local_features(evaluator, agents + [site], azimuths + [0],
                                   freq_codes + [0], candidates,
                                   (k_max, bank.bins), 0, 1, existing).to(device)
        with torch.no_grad():
            _, az_logits, freq_logits, _ = policy(obs[0], obs[1], obs[2], rf_local)
        az, az_logp = _sample(az_logits[-1], sample)
        freq, freq_logp = _sample(freq_logits[-1], sample)
        selected.append(site_action)
        agents.append(site)
        azimuths.append(az)
        freq_codes.append(freq)
        plan.append(Choice(bank.variant(site, az), PERMUTATIONS[freq]))
        plan = refine_frequencies(evaluator, plan, len(existing), frequency_passes)
        freq_codes = [PERMUTATIONS.index(c.channels()) for c in plan[len(existing):]]
        joint = evaluator.evaluate(plan)["joint_coverage"]
        reached = joint + 1e-12 >= target
        # The clipped potential telescopes to the same value for every
        # successful plan from this P0; only the number of new sites differs.
        reward = -1.0 + 10.0 * (min(joint, target) - min(old_joint, target))
        if reached:
            reward += k_max + 2.0
        records.append({"obs": obs, "rf_local": rf_local,
                        "site_action": site_action, "rf_actions": [(az, freq)],
                        "old_logp": (site_logp + az_logp + freq_logp).detach(),
                        "old_value": value.detach(), "reward": reward})
        old_joint = joint
        if reached:
            break
    if records and old_joint + 1e-12 < target:
        shortfall_pp = 100.0 * max(0.0, target - old_joint)
        records[-1]["reward"] -= k_max + 2.0 + shortfall_pp
    return plan, records


def replay_min_sites(policy, record):
    obs = record["obs"]
    site_logits, _, _, value = policy(*obs[:4])
    site_dist = Categorical(logits=site_logits.masked_fill(~obs[4], -1e9))
    site_action = torch.tensor(record["site_action"], device=value.device)
    logp, entropy = site_dist.log_prob(site_action), site_dist.entropy()
    _, az_logits, freq_logits, _ = policy(obs[0], obs[1], obs[2], record["rf_local"])
    az, freq = record["rf_actions"][0]
    for logits, action in ((az_logits[-1], az), (freq_logits[-1], freq)):
        dist = Categorical(logits=logits)
        logp += dist.log_prob(torch.tensor(action, device=value.device))
        entropy += dist.entropy()
    return logp, value, entropy


def outcome(case, plan, target, k_max):
    _, evaluator, existing, _, _ = case
    coverage = evaluator.evaluate(plan)["joint_coverage"]
    success = coverage + 1e-12 >= target
    count = len(plan) - len(existing)
    return {"success": success, "new_sites": count, "joint_coverage": coverage,
            "shortfall_pp": 100 * max(0.0, target - coverage),
            "penalized_sites": count if success else k_max + 1}


def compare(case, policy, k_max, gain_pp, absolute, passes, device, cache):
    region, evaluator, existing, _, _ = case
    initial, target = target_for(evaluator, existing, gain_pp, absolute)
    key = (region, tuple((c.site_id, c.channels()) for c in existing), target,
           k_max, passes)
    if key not in cache:
        cache[key] = greedy_min_sites(case, k_max, target, passes)
    with torch.no_grad():
        learned, _ = rollout_min_sites(case, policy, k_max, target, passes,
                                       device, False)
    policy_result = outcome(case, learned, target, k_max)
    greedy_result = outcome(case, cache[key], target, k_max)
    policy_result["added"] = [{"site_id": c.site_id, "channels": list(c.channels())}
                              for c in learned[len(existing):]]
    greedy_result["added"] = [{"site_id": c.site_id, "channels": list(c.channels())}
                              for c in cache[key][len(existing):]]
    return {"region": region, "p0_count": len(existing), "initial_coverage": initial,
            "target_coverage": target, "policy": policy_result,
            "greedy": greedy_result,
            "sites_saved_vs_greedy": (greedy_result["new_sites"] - policy_result["new_sites"]
                                      if policy_result["success"] and greedy_result["success"]
                                      else None),
            "penalized_sites_gap": (greedy_result["penalized_sites"]
                                    - policy_result["penalized_sites"])}


def summarize(rows):
    both = [r for r in rows if r["policy"]["success"] and r["greedy"]["success"]]
    return {"cases": len(rows), "policy_success": sum(r["policy"]["success"] for r in rows),
            "greedy_success": sum(r["greedy"]["success"] for r in rows),
            "both_success": len(both),
            "policy_mean_sites_if_success": float(np.mean([
                r["policy"]["new_sites"] for r in rows if r["policy"]["success"]]))
                if any(r["policy"]["success"] for r in rows) else None,
            "greedy_mean_sites_if_success": float(np.mean([
                r["greedy"]["new_sites"] for r in rows if r["greedy"]["success"]]))
                if any(r["greedy"]["success"] for r in rows) else None,
            "mean_sites_saved_when_both_succeed": float(np.mean([
                r["sites_saved_vs_greedy"] for r in both])) if both else None,
            "policy_fewer_sites": sum(r["sites_saved_vs_greedy"] > 0 for r in both),
            "ties": sum(r["sites_saved_vs_greedy"] == 0 for r in both),
            "greedy_fewer_sites": sum(r["sites_saved_vs_greedy"] < 0 for r in both),
            "mean_penalized_sites_gap": float(np.mean([
                r["penalized_sites_gap"] for r in rows]))}


def train(cases, monitor_cases, args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    policy = SharedAgentMAPPO(1).to(args.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    history, monitor_history, greedy_cache = [], [], {}
    best_key, best_state, best_update = None, None, None
    for update in range(args.updates):
        episodes = []
        for _ in range(args.episodes_per_update):
            case = cases[int(rng.integers(len(cases)))]
            if not args.fixed_p0:
                try:
                    case = randomize_training_case(case, rng, args.k_max,
                                                   args.p0_min, args.p0_max)
                except ValueError:
                    continue
            if not case[3]:
                continue
            _, target = target_for(case[1], case[2], args.target_gain_pp,
                                   args.target_joint)
            _, records = rollout_min_sites(case, policy, args.k_max, target,
                                           args.frequency_passes, args.device, True)
            if records:
                advantage, returns = _returns(records, 1.0, 1.0)
                episodes.append((records, advantage, returns))
        if not episodes:
            raise ValueError("No nontrivial feasible training episodes")
        policy.value_norm.update(torch.cat([ep[2] for ep in episodes]))
        adv = torch.cat([ep[1] for ep in episodes])
        adv_mean, adv_std = adv.mean(), adv.std(unbiased=False).clamp_min(1e-6)
        ent_coef = .02 + (.001 - .02) * update / max(1, args.updates - 1)
        for _ in range(args.ppo_epochs):
            losses = []
            for records, advantages, returns in episodes:
                for record, advantage, target in zip(records, advantages, returns):
                    logp, value, entropy = replay_min_sites(policy, record)
                    ratio = (logp - record["old_logp"]).exp()
                    normalized = (advantage - adv_mean) / adv_std
                    actor = -torch.minimum(ratio * normalized,
                                           ratio.clamp(.8, 1.2) * normalized)
                    critic = .5 * (policy.value_norm.normalize(value)
                                   - policy.value_norm.normalize(target)).square()
                    losses.append(actor + critic - ent_coef * entropy)
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
        reward = float(np.mean([sum(r["reward"] for r in ep[0]) for ep in episodes]))
        history.append(reward)
        if monitor_cases and ((update + 1) % args.monitor_every == 0
                              or update + 1 == args.updates):
            rows = [compare(case, policy, args.k_max, args.target_gain_pp,
                            args.target_joint, args.frequency_passes,
                            args.device, greedy_cache) for case in monitor_cases]
            summary = summarize(rows)
            monitor_history.append({"update": update + 1, "summary": summary,
                                    "cases": rows})
            key = (summary["policy_success"],
                   -float(np.mean([r["policy"]["penalized_sites"] for r in rows])),
                   float(np.mean([r["policy"]["joint_coverage"] for r in rows])))
            if best_key is None or key > best_key:
                best_key, best_update = key, update + 1
                best_state = {name: value.detach().cpu().clone()
                              for name, value in policy.state_dict().items()}
            print(f"min-sites update {update + 1}/{args.updates}: reward={reward:.3f} "
                  f"success={summary['policy_success']}/{summary['cases']} "
                  f"greedy={summary['greedy_success']}/{summary['cases']} "
                  f"saved={summary['mean_penalized_sites_gap']:+.2f}", flush=True)
        elif (update + 1) % max(1, args.updates // 10) == 0:
            print(f"min-sites update {update + 1}/{args.updates}: reward={reward:.3f} "
                  f"episodes={len(episodes)}", flush=True)
    if args.select_best_monitor and best_state is not None:
        policy.load_state_dict(best_state)
    return policy, history, monitor_history, best_update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("evaluation_sinr20.json"))
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--target-gain-pp", type=float, default=10.,
                         help="Target joint coverage relative to this episode's P0")
    targets.add_argument("--target-joint", type=float,
                         help="Absolute target joint coverage as a fraction in (0,1]")
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument("--frequency-passes", type=int, default=2)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--ppo-epochs", type=int, default=5)
    parser.add_argument("--fixed-p0", action="store_true")
    parser.add_argument("--p0-min", type=int, default=8)
    parser.add_argument("--p0-max", type=int, default=12)
    parser.add_argument("--eval-p0-counts", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--eval-p0-seeds", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=2027)
    parser.add_argument("--no-expand-train", action="store_true")
    parser.add_argument("--prepare-train-scenes", action="store_true")
    parser.add_argument("--monitor-every", type=int, default=5)
    parser.add_argument("--monitor-max-cases", type=int, default=3)
    parser.add_argument("--select-best-monitor", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/joint_rt_min_sites.json"))
    args = parser.parse_args()
    if not (1 <= args.k_max <= 7 and args.frequency_passes >= 0
            and args.updates > 0 and args.episodes_per_update > 0
            and args.ppo_epochs > 0 and args.monitor_every > 0
            and args.monitor_max_cases >= 0 and 1 <= args.p0_min <= args.p0_max
            and args.eval_p0_seeds > 0 and all(x > 0 for x in args.eval_p0_counts)
            and args.target_gain_pp > 0
            and (args.target_joint is None or 0 < args.target_joint <= 1)):
        parser.error("Invalid min-sites configuration")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("Sionna requires --dataset-code")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    started = time.perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split = manifest.get("radio_map_split")
    frozen = None
    if split:
        from site_planning.build_v4_radiomap_manifest import validate_v4_split_manifest
        split_path = Path(split["path"])
        if not split_path.is_file():
            split_path = args.manifest.parent / split_path.name
        raw = split_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != split["sha256"]:
            raise ValueError("RadioMap split checksum mismatch")
        frozen = json.loads(raw)["regions"]
        validate_v4_split_manifest(manifest, frozen)
        if split.get("evaluation_group") != "val":
            raise ValueError("Evaluation must use RadioMap val regions")
        if not args.no_expand_train:
            if args.map_source == "sionna" and args.prepare_train_scenes:
                prepare_frozen_train_scenes(frozen, args.data_root, args.dataset_code)
            manifest = expand_train_manifest(manifest, frozen, args.data_root,
                                             args.map_source)
            validate_v4_split_manifest(manifest, frozen)
    settings = json.loads(args.config.read_text(encoding="utf-8"))["evaluation"]
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings), 3,
                         map_source=args.map_source, dataset_code=args.dataset_code,
                         rt_config=args.rt_config,
                         rt_samples_per_tx=args.rt_samples_per_tx)
    cases = {group: [_case(region, evaluator, existing, candidates,
                           args.data_root,
                           args.dataset_code if args.map_source == "sionna" else None,
                           args.rt_samples_per_tx, 1, args.rt_config)
                     for region, evaluator, existing, candidates, _ in groups[group]]
             for group in ("train", "test")}
    eval_cases = []
    eval_rng = np.random.default_rng(args.eval_seed)
    for case in cases["test"]:
        for count in args.eval_p0_counts:
            for draw in range(args.eval_p0_seeds):
                try:
                    fixed = randomize_training_case(case, eval_rng, args.k_max,
                                                    count, count)
                except ValueError:
                    continue
                eval_cases.append((fixed, draw))
    if not eval_cases or not cases["train"]:
        raise ValueError("No train or validation cases")
    monitor_cases = [case for case, _ in eval_cases]
    if args.monitor_max_cases:
        monitor_cases = monitor_cases[:args.monitor_max_cases]
    else:
        monitor_cases = []
    load_seconds = time.perf_counter() - started
    train_started = time.perf_counter()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=args.device,
                           weights_only=True)
        if (saved.get("architecture_version") != "joint_rt_min_sites_v1"
                or saved.get("evaluation_config") != settings
                or saved.get("k_max") != args.k_max
                or saved.get("frequency_passes") != args.frequency_passes
                or saved.get("train_regions") != [x["region"] for x in manifest["train"]]
                or saved.get("radio_map_split_sha256") !=
                (split["sha256"] if split else None)
                or saved.get("target_gain_pp") != args.target_gain_pp
                or saved.get("target_joint") != args.target_joint):
            raise ValueError("Checkpoint objective, data split or evaluation differs")
        policy = SharedAgentMAPPO(1).to(args.device)
        policy.load_state_dict(saved["state_dict"])
        history, monitor_history, best_update = [], [], saved.get("best_update")
    else:
        policy, history, monitor_history, best_update = train(
            cases["train"], monitor_cases, args)
    train_seconds = 0. if args.checkpoint else time.perf_counter() - train_started
    policy.eval()
    greedy_cache = {}
    rows = []
    eval_started = time.perf_counter()
    for case, draw in eval_cases:
        row = compare(case, policy, args.k_max, args.target_gain_pp,
                      args.target_joint, args.frequency_passes,
                      args.device, greedy_cache)
        row["p0_draw"] = draw
        rows.append(row)
        print(f"{row['region']} P0={row['p0_count']} draw={draw} "
              f"target={100 * row['target_coverage']:.2f}% "
              f"MAPPO={row['policy']['new_sites']}/"
              f"{'hit' if row['policy']['success'] else 'miss'} "
              f"greedy={row['greedy']['new_sites']}/"
              f"{'hit' if row['greedy']['success'] else 'miss'}", flush=True)
    result = {"architecture_version": "joint_rt_min_sites_v1",
              "objective": "minimum_new_sites_to_joint_coverage_target",
              "target_gain_pp": args.target_gain_pp if args.target_joint is None else None,
              "target_joint": args.target_joint, "k_max": args.k_max,
              "frequency_passes": args.frequency_passes,
              "evaluation_config": settings, "map_source": args.map_source,
              "train_regions": [x["region"] for x in manifest["train"]],
              "evaluation_regions": [x["region"] for x in manifest["test"]],
              "radio_map_split_sha256": split["sha256"] if split else None,
              "evaluation_split": "val" if split else "test",
              "eval_p0_counts": args.eval_p0_counts,
              "eval_p0_seeds": args.eval_p0_seeds, "eval_seed": args.eval_seed,
              "seed": args.seed, "training_reward_history": history,
              "monitor_history": monitor_history, "selected_update": best_update,
              "summary": summarize(rows), "rows": rows,
              "runtime_seconds": {"load": load_seconds, "train": train_seconds,
                                  "evaluation": time.perf_counter() - eval_started}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    if not args.checkpoint:
        torch.save({"architecture_version": "joint_rt_min_sites_v1",
                    "evaluation_config": settings,
                    "k_max": args.k_max,
                    "frequency_passes": args.frequency_passes,
                    "train_regions": result["train_regions"],
                    "radio_map_split_sha256": result["radio_map_split_sha256"],
                    "target_gain_pp": args.target_gain_pp,
                    "target_joint": args.target_joint,
                    "best_update": best_update,
                    "state_dict": policy.state_dict()},
                   args.output.with_suffix(".pt"))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
