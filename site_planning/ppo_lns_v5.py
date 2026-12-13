"""PPO site screening and destroy/repair on a zero-learning v4 search baseline.

The two policies are independent: a cheap Top-M recommender for construction,
and a destroy policy for large-neighbourhood search on a completed plan.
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
from site_planning.residual_lookahead_v4 import (
    IncrementalEvaluator, MarginalOnlyPolicy, beam_plan, greedy_plan, one_swap,
    sample_randomized_problem,
)
from site_planning.validate_spatial_mappo import refine_channels, viable_actions


def _score(problem, plan):
    return float(problem.evaluator.planning_score(plan))


def _site_xy(problem):
    coords = np.asarray([[problem.evaluator.site_info[s].get("x_m", 0),
                          problem.evaluator.site_info[s].get("y_m", 0)]
                         for s in problem.candidates], np.float32)
    low, high = coords.min(0), coords.max(0)
    return (coords-low)/(high-low+1e-6)


def cheap_features(problem, state, selected, k):
    """No 27-channel evaluation; one cached candidate power map per site."""
    valid = problem.valid
    gap = valid & ~state["joint"]
    power_gap = valid & ~state["rss_ok"]
    xy = _site_xy(problem)
    n = len(problem.candidates)
    features = np.zeros((n, 11), np.float32)
    already = [c.site_id for c in state["plan"]]
    plan_xy = np.asarray([[problem.evaluator.site_info[s].get("x_m", 0),
                           problem.evaluator.site_info[s].get("y_m", 0)]
                          for s in already], np.float32)
    scale = max(1., float(np.ptp(np.asarray(
        [[x.get("x_m", 0), x.get("y_m", 0)]
         for x in problem.evaluator.site_info.values()], np.float32), axis=0).max()))
    for i, site in enumerate(problem.candidates):
        power = problem.maps[site].max(0)
        above = power >= problem.rss_threshold
        coord = np.asarray([problem.evaluator.site_info[site].get("x_m", 0),
                            problem.evaluator.site_info[site].get("y_m", 0)], np.float32)
        nearest = np.linalg.norm(plan_xy-coord, axis=1).min()/scale
        features[i] = [float(np.count_nonzero(above & gap))/problem.denominator,
                       float(np.count_nonzero(above & power_gap))/problem.denominator,
                       float(np.count_nonzero(above & valid))/problem.denominator,
                       float(np.count_nonzero((power > state["best"]) & valid))/problem.denominator,
                       float(np.mean(np.clip(np.log10(np.maximum(power[valid] /
                           problem.rss_threshold, 1e-12)), -6, 3)))/6,
                       float(problem.roof[i]), xy[i, 0], xy[i, 1],
                       nearest, len(selected)/7, (k-len(selected))/7]
    context = np.asarray([gap.sum()/problem.denominator,
                          power_gap.sum()/problem.denominator,
                          _score(problem, state["plan"]),
                          len(selected)/7, (k-len(selected))/7], np.float32)
    return features, context


class SetPolicy(nn.Module):
    """Shared per-candidate actor and permutation-invariant global critic."""
    def __init__(self, feature_dim, context_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU())
        self.actor = nn.Sequential(nn.Linear(64+context_dim, 64), nn.Tanh(),
                                   nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(128+context_dim, 64), nn.Tanh(),
                                    nn.Linear(64, 1))

    def forward(self, features, context, mask):
        encoded = self.encoder(features)
        shared = context.expand(len(features), -1)
        logits = self.actor(torch.cat((encoded, shared), 1)).flatten()
        logits = logits.masked_fill(~mask, -1e9)
        active = encoded[mask]
        value = self.critic(torch.cat((active.mean(0), active.amax(0), context))).squeeze()
        return logits, value


class DestroyPolicy(SetPolicy):
    """Choose the second destroyed site conditioned on the first one."""
    def __init__(self):
        super().__init__(7, 4)
        self.pair = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))

    def conditional_logits(self, obs, chosen):
        logits, value = self(*obs)
        if chosen:
            encoded = self.encoder(obs[0])
            selected = encoded[chosen].mean(0).expand(len(encoded), -1)
            logits = logits + self.pair(torch.cat((encoded, selected), 1)).flatten()
        return logits, value


def screen_observation(problem, state, selected, k, device):
    allowed = viable_actions(problem.evaluator, problem.existing,
                             problem.candidates, selected, k).numpy()
    features, context = cheap_features(problem, state, selected, k)
    return (torch.as_tensor(features, device=device),
            torch.as_tensor(context, device=device),
            torch.as_tensor(allowed, device=device))


def shortlist(policy, obs, top_m, sample=False):
    logits, value = policy(*obs)
    count = min(top_m, int(obs[2].sum()))
    mask = obs[2].clone()
    picks, logps, entropies = [], [], []
    for _ in range(count):
        dist = Categorical(logits=logits.masked_fill(~mask, -1e9))
        action = dist.sample() if sample else logits.masked_fill(~mask, -1e9).argmax()
        picks.append(int(action))
        logps.append(dist.log_prob(action))
        entropies.append(dist.entropy())
        mask[action] = False
    return picks, torch.stack(logps).sum(), torch.stack(entropies).mean(), value


def _shortlist_logp(policy, obs, picks):
    logits, value = policy(*obs)
    mask = obs[2].clone()
    logps, entropies = [], []
    for index in picks:
        dist = Categorical(logits=logits.masked_fill(~mask, -1e9))
        action = torch.tensor(index, device=logits.device)
        logps.append(dist.log_prob(action))
        entropies.append(dist.entropy())
        mask[index] = False
    return torch.stack(logps).sum(), torch.stack(entropies).mean(), value


def screened_marginals(problem, state, selected, k, ranker, top_m, device,
                       accelerator=None, sample=False):
    obs = screen_observation(problem, state, selected, k, device)
    with torch.no_grad():
        indices = shortlist(ranker, obs, top_m, sample)[0]
    if len(indices) == int(obs[2].sum()):
        if accelerator is not None:
            masks, choices, margins = accelerator.all_marginals_batch(
                [state], [selected], [k], 0)
            return masks[0], choices[0], margins[0]
        return problem.all_marginals(state, selected, k, 0)
    allowed = np.zeros(len(problem.candidates), bool)
    allowed[indices] = True
    choices = [None]*len(problem.candidates)
    margins = np.zeros((len(problem.candidates), 5), np.float32)
    results = (accelerator._score_pairs([state], [(0, i) for i in indices])
               if accelerator is not None else
               [problem.evaluate_site(state, problem.candidates[i]) for i in indices])
    current = _score(problem, state["plan"])
    for i, (choice, values) in zip(indices, results):
        choices[i] = choice
        margins[i, :4] = values
        margins[i, 4] = values[0]-current
    return allowed, choices, margins


def screened_beam(problem, ranker, k, top_m, width, device, accelerator=None):
    """Zero-learning marginal Beam; ranker only decides who receives exact evaluation."""
    beams = [(list(problem.existing), [], 0.)]
    for _ in range(k):
        expanded = []
        for plan, selected, priority in beams:
            state = problem.state(plan)
            result = screened_marginals(problem, state, selected, k, ranker,
                                        top_m, device, accelerator)
            allowed, choices, margins = result
            logits = MarginalOnlyPolicy()(
                torch.zeros(12, 1, 1, device=device),
                torch.zeros(len(allowed), 10, device=device),
                torch.as_tensor(margins[:, 4], device=device),
                torch.as_tensor(allowed, device=device),
                torch.zeros(3, device=device))[0]
            logp = torch.log_softmax(logits, 0)
            for index in torch.topk(logits, min(width, int(allowed.sum()))).indices.tolist():
                expanded.append((plan+[choices[index]], selected+[index],
                                 priority+float(logp[index])))
        beams = sorted(expanded, key=lambda x: x[2], reverse=True)[:width]
    return max((x[0] for x in beams), key=lambda p: _score(problem, p))


def destroy_observation(problem, plan, device, turn, turns):
    fixed = len(problem.existing)
    current = _score(problem, plan)
    xy = _site_xy(problem)
    lookup = {s: i for i, s in enumerate(problem.candidates)}
    features = []
    for pos in range(fixed, len(plan)):
        site = plan[pos].site_id
        index = lookup[site]
        without = plan[:pos]+plan[pos+1:]
        loss = current-_score(problem, without)
        coverage = problem.maps[site].max(0) >= problem.rss_threshold
        overlaps = [float(np.count_nonzero(coverage &
                    (problem.maps[c.site_id].max(0) >= problem.rss_threshold))) /
                    problem.denominator for j, c in enumerate(plan)
                    if j != pos]
        features.append([loss, float(problem.roof[index]), xy[index, 0], xy[index, 1],
                         float(np.mean(overlaps)) if overlaps else 0.,
                         float(np.count_nonzero(coverage & problem.valid))/problem.denominator,
                         pos/max(1, len(plan)-1)])
    context = [current, len(features)/7, turn/max(1, turns),
               float(np.mean([f[0] for f in features]))]
    return (torch.tensor(features, dtype=torch.float32, device=device),
            torch.tensor(context, dtype=torch.float32, device=device),
            torch.ones(len(features), dtype=torch.bool, device=device))


def destroy_actions(policy, obs, count, sample=False):
    mask = obs[2].clone()
    indices, logps, entropies = [], [], []
    for _ in range(min(count, len(mask))):
        logits, value = policy.conditional_logits(obs, indices)
        dist = Categorical(logits=logits.masked_fill(~mask, -1e9))
        action = dist.sample() if sample else logits.masked_fill(~mask, -1e9).argmax()
        indices.append(int(action))
        logps.append(dist.log_prob(action))
        entropies.append(dist.entropy())
        mask[action] = False
    return indices, torch.stack(logps).sum(), torch.stack(entropies).mean(), value


def repair(problem, plan, removed, accelerator=None, forbid_removed=True):
    """Greedy exact 27-way refill of a one- or two-site destroyed solution."""
    fixed = len(problem.existing)
    forbidden = {plan[fixed+i].site_id for i in removed} if forbid_removed else set()
    result = [choice for i, choice in enumerate(plan)
              if i < fixed or i-fixed not in removed]
    budget = len(removed)
    # Use the retained sites as fixed for feasibility checks, but preserve the
    # original P0 for final scoring and coordinate refinement.
    for step in range(budget):
        remaining = budget-step
        legal = [i for i, s in enumerate(problem.candidates)
                 if s not in forbidden and s not in {c.site_id for c in result}
                 and problem.evaluator.valid_plan(result+[Choice(s, 0)])]
        if not legal:
            return None
        if remaining > 1:
            legal = [i for i in legal if any(
                j != i and problem.candidates[j] not in forbidden and
                problem.candidates[j] not in {c.site_id for c in result} and
                problem.evaluator.valid_plan(result+[Choice(problem.candidates[i], 0),
                                                     Choice(problem.candidates[j], 0)])
                for j in range(len(problem.candidates)))]
        if not legal:
            return None
        state = problem.state(result)
        scores = (accelerator._score_pairs([state], [(0, i) for i in legal])
                  if accelerator is not None else
                  [problem.evaluate_site(state, problem.candidates[i]) for i in legal])
        best = max(zip(legal, scores), key=lambda pair: float(pair[1][1][0]))
        result.append(best[1][0])
    return result if problem.evaluator.valid_plan(result) else None


def lns_search(problem, start, policy, turns=4, destroy_count=2,
               accelerator=None, sample=False, refine=True):
    """Strict-improvement LNS, retaining the historical best after every step."""
    current = list(start)
    trace = []
    for turn in range(turns):
        obs = destroy_observation(problem, current,
                                  next(policy.parameters()).device, turn, turns)
        with torch.no_grad():
            removed, logp, entropy, value = destroy_actions(
                policy, obs, destroy_count, sample)
        proposal = repair(problem, current, removed, accelerator)
        if proposal is not None and refine:
            proposal = refine_channels(problem.evaluator, proposal, len(problem.existing))
        old_score = _score(problem, current)
        proposed_score = _score(problem, proposal) if proposal is not None else old_score-0.05
        accepted = proposal is not None and proposed_score > old_score+1e-12
        trace.append({"obs": obs, "actions": removed, "logp": logp,
                      "entropy": entropy, "value": value,
                      "reward": float(np.clip(100*(proposed_score-old_score), -5, 5)),
                      "accepted": accepted})
        if accepted:
            current = proposal
    return current, trace


def _joint_logp(policy, obs, actions):
    mask = obs[2].clone()
    terms, entropies = [], []
    chosen = []
    for index in actions:
        if hasattr(policy, "conditional_logits"):
            logits, value = policy.conditional_logits(obs, chosen)
        else:
            logits, value = policy(*obs)
        dist = Categorical(logits=logits.masked_fill(~mask, -1e9))
        terms.append(dist.log_prob(torch.tensor(index, device=logits.device)))
        entropies.append(dist.entropy())
        mask[index] = False
        chosen.append(index)
    return torch.stack(terms).sum(), torch.stack(entropies).mean(), value


def _ppo_update(policy, optimizer, records, epochs, entropy_coef):
    if not records:
        return
    rewards = torch.tensor([r["reward"] for r in records], device=next(policy.parameters()).device)
    values = torch.stack([r["value"] for r in records])
    advantages = rewards-values
    norm = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-6)
    target = rewards
    for _ in range(epochs):
        losses = []
        for record, adv, ret in zip(records, norm, target):
            logp, entropy, value = _joint_logp(policy, record["obs"], record["actions"])
            ratio = (logp-record["logp"]).exp()
            actor = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv)
            losses.append(actor+0.5*(value-ret).square()-entropy_coef*entropy)
        optimizer.zero_grad()
        torch.stack(losses).mean().backward()
        nn.utils.clip_grad_norm_(policy.parameters(), .5)
        optimizer.step()


def train_screen(problems, updates, episodes_per_update, epochs, top_m,
                 seed, device, k_min=2, k_max=7, entropy_coef=.01,
                 randomize_p0=False, p0_min=2, p0_max=6, accelerator_factory=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = SetPolicy(11, 5).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    masters = {id(p): IncrementalEvaluator(p.evaluator, [], sorted(p.maps))
               for p in problems} if randomize_p0 else {}
    history = []
    for update in range(updates):
        records = []
        for _ in range(episodes_per_update):
            template = problems[int(rng.integers(len(problems)))]
            k = int(rng.integers(k_min, k_max+1))
            try:
                p = (sample_randomized_problem(template, masters[id(template)], rng, k,
                                               p0_min, p0_max) if randomize_p0 else template)
            except ValueError:
                continue
            if len(p.candidates) < k or not viable_actions(
                    p.evaluator, p.existing, p.candidates, [], k).any():
                continue
            accelerator = accelerator_factory(p) if accelerator_factory else None
            plan = list(p.existing)
            selected = []
            for _ in range(k):
                state = p.state(plan)
                obs = screen_observation(p, state, selected, k, device)
                if top_m < int(obs[2].sum()):
                    with torch.no_grad():
                        indices, logp, entropy, value = shortlist(policy, obs, top_m, True)
                    if accelerator is None:
                        allowed, choices, margins = p.all_marginals(state, selected, k, 0)
                    else:
                        masks, choices_batch, margins_batch = accelerator.all_marginals_batch(
                            [state], [selected], [k], 0)
                        allowed, choices, margins = masks[0], choices_batch[0], margins_batch[0]
                    oracle = float(margins[allowed, 4].max())
                    selected_best = float(margins[indices, 4].max())
                    records.append({"obs": obs, "actions": indices, "logp": logp,
                                    "entropy": entropy, "value": value,
                                    "reward": float((oracle-selected_best < 1e-8) -
                                                    100*(oracle-selected_best))})
                else:
                    if accelerator is None:
                        allowed, choices, margins = p.all_marginals(state, selected, k, 0)
                    else:
                        masks, choices_batch, margins_batch = accelerator.all_marginals_batch(
                            [state], [selected], [k], 0)
                        allowed, choices, margins = masks[0], choices_batch[0], margins_batch[0]
                index = int(np.argmax(np.where(allowed, margins[:, 4], -np.inf)))
                plan.append(choices[index])
                selected.append(index)
        _ppo_update(policy, optimizer, records, epochs, entropy_coef)
        mean = float(np.mean([r["reward"] for r in records])) if records else 0.
        history.append(mean)
        if (update+1) % max(1, updates//10) == 0:
            print(f"screen update {update+1}/{updates}: reward={mean:.4f} "
                  f"samples={len(records)}", flush=True)
    return policy, history


def train_lns(problems, updates, episodes_per_update, epochs, turns, destroy_count,
              seed, device, k_min=2, k_max=7, entropy_coef=.01,
              randomize_p0=False, p0_min=2, p0_max=6, accelerator_factory=None,
              beam_width=3, top_m=16):
    torch.manual_seed(seed+1)
    rng = np.random.default_rng(seed+1)
    policy = DestroyPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    masters = {id(p): IncrementalEvaluator(p.evaluator, [], sorted(p.maps))
               for p in problems} if randomize_p0 else {}
    base_cache = {}
    history = []
    for update in range(updates):
        records = []
        accepted = 0
        for _ in range(episodes_per_update):
            template = problems[int(rng.integers(len(problems)))]
            k = int(rng.integers(max(k_min, destroy_count), k_max+1))
            try:
                p = (sample_randomized_problem(template, masters[id(template)], rng, k,
                                               p0_min, p0_max) if randomize_p0 else template)
            except ValueError:
                continue
            if len(p.candidates) < k or not viable_actions(
                    p.evaluator, p.existing, p.candidates, [], k).any():
                continue
            accelerator = accelerator_factory(p) if accelerator_factory else None
            key = (id(p.evaluator), tuple((c.site_id, c.channels()) for c in p.existing), k)
            if key not in base_cache:
                baseline = beam_plan(p, MarginalOnlyPolicy(), k, device,
                                     width=beam_width, beta=0, top_m=top_m,
                                     accelerator=accelerator)
                baseline = one_swap(p, baseline, accelerator=accelerator)
                base_cache[key] = refine_channels(p.evaluator, baseline, len(p.existing))
            _, trace = lns_search(p, base_cache[key], policy, turns,
                                  destroy_count, accelerator, sample=True)
            records.extend(trace)
            accepted += sum(int(x["accepted"]) for x in trace)
        _ppo_update(policy, optimizer, records, epochs, entropy_coef)
        mean = float(np.mean([r["reward"] for r in records])) if records else 0.
        history.append(mean)
        if (update+1) % max(1, updates//10) == 0:
            print(f"lns update {update+1}/{updates}: proposal_reward={mean:.4f} "
                  f"accepted={accepted}/{len(records)}", flush=True)
    return policy, history


def _describe(problem, plan):
    return {"score": _score(problem, plan), "metrics": problem.evaluator.evaluate(plan),
            "added": [{"site_id": c.site_id, "channel": list(c.channels())}
                      for c in plan[len(problem.existing):]],
            "valid": problem.evaluator.valid_plan(plan)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--screen-updates", type=int)
    parser.add_argument("--lns-updates", type=int)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--lns-turns", type=int, default=4)
    parser.add_argument("--destroy-count", type=int, default=2)
    parser.add_argument("--randomize-p0", action="store_true")
    parser.add_argument("--p0-min", type=int, default=2)
    parser.add_argument("--p0-max", type=int, default=6)
    parser.add_argument("--entropy-coef", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--pair-chunk", type=int, default=8)
    parser.add_argument("--frequency-chunk", type=int, default=27)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/ppo_lns_v5.json"))
    args = parser.parse_args()
    if (not 2 <= args.k_min <= args.k_max <= 7 or not 1 <= args.destroy_count <= args.k_min
            or args.top_m < 1 or args.beam_width < 1 or args.lns_turns < 1
            or args.updates < 1 or args.episodes_per_update < 1 or args.ppo_epochs < 1
            or args.pair_chunk < 1 or not 1 <= args.frequency_chunk <= 27):
        parser.error("Invalid search or training settings")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("Sionna requires --dataset-code")
    t0 = time.perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split = manifest.get("radio_map_split")
    if split is not None:
        from site_planning.build_v4_radiomap_manifest import validate_v4_split_manifest
        raw = Path(split["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != split["sha256"]:
            raise ValueError("Frozen RadioMap split checksum mismatch")
        validate_v4_split_manifest(manifest, json.loads(raw)["regions"])
        if split.get("evaluation_group") != "val":
            raise ValueError("v5 evaluation must use RadioMap val regions")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings["evaluation"]), 3,
                         map_source=args.map_source, dataset_code=args.dataset_code,
                         rt_samples_per_tx=args.rt_samples_per_tx)
    train_problems = [IncrementalEvaluator(e, x, c) for _, e, x, c, _ in groups["train"]]
    load_seconds = time.perf_counter()-t0
    from site_planning.parallel_v4 import ParallelIncrementalEvaluator
    if args.parallel:
        accelerator_cache = {}
        shared_cache = {}

        def factory(p):
            key = id(p)
            cached = accelerator_cache.get(key)
            if cached is not None and cached.problem is p:
                return cached
            if args.randomize_p0 and p not in train_problems:
                evaluator_key = id(p.evaluator)
                if evaluator_key not in shared_cache:
                    master = IncrementalEvaluator(p.evaluator, [], sorted(p.maps))
                    shared_cache[evaluator_key] = ParallelIncrementalEvaluator(
                        master, args.device, args.pair_chunk, args.frequency_chunk)
                return ParallelIncrementalEvaluator(
                    p, args.device, args.pair_chunk, args.frequency_chunk,
                    shared=shared_cache[evaluator_key])
            accelerator = ParallelIncrementalEvaluator(
                p, args.device, args.pair_chunk, args.frequency_chunk)
            accelerator_cache[key] = accelerator
            return accelerator
    else:
        factory = None
    t1 = time.perf_counter()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if saved.get("architecture_version") != 5:
            raise ValueError("Checkpoint is not v5")
        if saved.get("train_regions") != [x["region"] for x in manifest["train"]]:
            raise ValueError("Checkpoint train regions differ from the current manifest")
        if saved.get("radio_map_split_sha256") != (split["sha256"] if split else None):
            raise ValueError("Checkpoint RadioMap split differs from the current manifest")
        ranker, destroyer = SetPolicy(11, 5).to(args.device), DestroyPolicy().to(args.device)
        ranker.load_state_dict(saved["ranker"])
        destroyer.load_state_dict(saved["destroyer"])
        ranker.eval(); destroyer.eval()
        screen_history, lns_history = [], []
    else:
        if not train_problems:
            raise ValueError("No train regions")
        screen_updates = args.screen_updates or args.updates
        lns_updates = args.lns_updates or args.updates
        ranker, screen_history = train_screen(
            train_problems, screen_updates, args.episodes_per_update, args.ppo_epochs,
            args.top_m, args.seed, args.device, args.k_min, args.k_max,
            args.entropy_coef, args.randomize_p0, args.p0_min, args.p0_max, factory)
        destroyer, lns_history = train_lns(
            train_problems, lns_updates, args.episodes_per_update, args.ppo_epochs,
            args.lns_turns, args.destroy_count, args.seed, args.device,
            args.k_min, args.k_max, args.entropy_coef, args.randomize_p0,
            args.p0_min, args.p0_max, factory, args.beam_width, args.top_m)
    train_seconds = time.perf_counter()-t1 if not args.checkpoint else 0.
    rows = []
    t2 = time.perf_counter()
    for region, evaluator, existing, candidates, _ in groups["test"]:
        p = IncrementalEvaluator(evaluator, existing, candidates)
        accelerator = factory(p) if factory else None
        for k in range(args.k_min, args.k_max+1):
            if len(candidates) < k or not viable_actions(
                    evaluator, existing, candidates, [], k).any():
                rows.append({"region": region, "k": k, "skipped": "No legal K-site set"})
                continue
            greedy = greedy_plan(p, k, accelerator)
            base = beam_plan(p, MarginalOnlyPolicy(), k, args.device,
                             width=args.beam_width, beta=0, top_m=args.top_m,
                             accelerator=accelerator)
            base = refine_channels(evaluator, one_swap(p, base, accelerator=accelerator),
                                   len(existing))
            screened = screened_beam(p, ranker, k, args.top_m,
                                     args.beam_width, args.device, accelerator)
            screened = refine_channels(evaluator,
                                       one_swap(p, screened, accelerator=accelerator), len(existing))
            lns_base, base_trace = lns_search(p, base, destroyer, args.lns_turns,
                                              args.destroy_count, accelerator)
            lns_screened, screened_trace = lns_search(
                p, screened, destroyer, args.lns_turns, args.destroy_count, accelerator)
            deployed = max((greedy, base, screened, lns_base, lns_screened),
                           key=lambda plan: _score(p, plan))
            rows.append({"region": region, "k": k, "greedy": _describe(p, greedy),
                         "zero_learning": _describe(p, base),
                         "ppo_screen": _describe(p, screened),
                         "ppo_lns": _describe(p, lns_base),
                         "ppo_screen_lns": _describe(p, lns_screened),
                         "deployed": _describe(p, deployed),
                         "lns_accepts": sum(x["accepted"] for x in base_trace),
                         "combined_accepts": sum(x["accepted"] for x in screened_trace)})
            print(f"{region} K={k} complete", flush=True)
    result = {"architecture_version": 5, "map_source": args.map_source,
              "evaluation_split": "val" if split else "test",
              "radio_map_split_sha256": split["sha256"] if split else None,
              "train_regions": [x["region"] for x in manifest["train"]],
              "test_regions": [x["region"] for x in manifest["test"]],
              "seed": args.seed, "screen_updates": len(screen_history),
              "lns_updates": len(lns_history), "top_m": args.top_m,
              "beam_width": args.beam_width, "lns_turns": args.lns_turns,
              "destroy_count": args.destroy_count, "parallel": args.parallel,
              "pair_chunk": args.pair_chunk, "frequency_chunk": args.frequency_chunk,
              "randomize_p0": args.randomize_p0,
              "screen_reward_last_10": float(np.mean(screen_history[-10:])) if screen_history else None,
              "lns_reward_last_10": float(np.mean(lns_history[-10:])) if lns_history else None,
              "runtime_seconds": {"load": load_seconds, "train": train_seconds,
                                  "evaluation": time.perf_counter()-t2}, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if not args.checkpoint:
        torch.save({"architecture_version": 5, "ranker": ranker.state_dict(),
                    "destroyer": destroyer.state_dict(), "seed": args.seed,
                    "train_regions": result["train_regions"],
                    "radio_map_split_sha256": result["radio_map_split_sha256"]},
                   args.output.with_suffix(".pt"))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
