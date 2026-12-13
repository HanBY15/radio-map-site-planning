"""K=2 RT ranking data, supervised RSS policy, and optional PPO fine tuning."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from site_planning.rt_rss_ppo import RSSPolicy
from site_planning.rt_value_learning import RTScorer
from site_planning.spatial_coverage_ppo import select_sites, train


def _save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def build_ranking_data(cases, greedy_first, model_first, cache_path: Path,
                       *, extra_top_single=1):
    """Score all legal first sites, then all legal seconds for selected prefixes."""
    if any(case.budget != 2 for case in cases):
        raise ValueError("Ranking diagnostic currently supports K=2")
    scorer = RTScorer()
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(saved["regions"]) > len(cases):
            raise ValueError("Ranking cache has extra regions")
        for row, case in zip(saved["regions"], cases):
            if (row["candidates"] != case.candidates or row["existing"] !=
                    [(choice.site_id, list(choice.channels())) for choice in case.existing]):
                raise ValueError("Ranking cache does not match current sites")
        for case_index, row in enumerate(saved["regions"]):
            for site, score in row["single_scores"].items():
                scorer.scores[(case_index, (site,))] = score
            for first, options in row["second_scores"].items():
                for second, score in options.items():
                    scorer.scores[(case_index, (first, second))] = score
        scorer.full_plans_evaluated = len(scorer.scores)
    else:
        saved = {"version": 1, "method": "ordered fixed-site greedy frequency and RT planning_score",
                 "regions": []}
    for case_index in range(len(saved["regions"]), len(cases)):
        case, greedy, model = cases[case_index], greedy_first[case_index], model_first[case_index]
        singles = {case.candidates[i]: scorer.score(case_index, case, [case.candidates[i]])
                   for i in case.available([]).nonzero().flatten().tolist()}
        top = sorted(singles, key=lambda site: (-singles[site], site))[:extra_top_single]
        prefixes = list(dict.fromkeys([greedy, model, *top]))
        completions = {}
        for first in prefixes:
            if first not in singles:
                raise ValueError(f"Illegal first site: {first}")
            first_index = case.candidates.index(first)
            completions[first] = {case.candidates[j]: scorer.score(
                case_index, case, [first, case.candidates[j]])
                for j in case.available([first_index]).nonzero().flatten().tolist()}
        row = {"candidates": case.candidates,
               "existing": [(choice.site_id, list(choice.channels())) for choice in case.existing],
               "single_scores": singles, "second_scores": completions,
               "greedy_first": greedy, "model_first": model,
               "first_best_completion": {first: max(scores.values())
                                         for first, scores in completions.items()},
               "rt_plans_evaluated_so_far": scorer.full_plans_evaluated}
        saved["regions"].append(row)
        _save(cache_path, saved)
        print(f"Ranking data {case_index+1}/{len(cases)}: "
              f"first={len(singles)} prefixes={len(prefixes)} "
              f"RT plans={scorer.full_plans_evaluated}", flush=True)
    return saved


def _ranking_loss(policy, case, selected, scores, temperature):
    dist, _ = policy(case, selected)
    indices = torch.tensor([case.candidates.index(site) for site in scores],
                           dtype=torch.long, device=case.features.device)
    logits = dist.logits[indices]
    values = torch.tensor(list(scores.values()), dtype=logits.dtype, device=logits.device)
    targets = F.softmax((values - values.max()) / temperature, dim=0)
    return -(targets * F.log_softmax(logits, dim=0)).sum(), int(indices[logits.argmax()])


def fit_supervised(cases, ranking, *, width=16, seed=42, epochs=100,
                   temperature=.02, learning_rate=3e-4):
    if epochs < 1 or temperature <= 0 or learning_rate <= 0:
        raise ValueError("Invalid supervised settings")
    torch.manual_seed(seed)
    policy = RSSPolicy(cases[0].valid.shape[0], "joint", width).to(cases[0].features.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    examples = []
    for case_index, (case, row) in enumerate(zip(cases, ranking["regions"])):
        first_targets = dict(row["single_scores"])
        first_targets.update(row["first_best_completion"])
        examples.append((case_index, [], first_targets))
        for first, scores in row["second_scores"].items():
            examples.append((case_index, [case.candidates.index(first)], scores))
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        losses = [_ranking_loss(policy, cases[index], selected, scores, temperature)[0]
                  for index, selected, scores in examples]
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
        optimizer.step()
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            record = {"epoch": epoch+1, "loss": float(loss.detach()),
                      "direct_sites": [[case.candidates[i] for i in select_sites(policy, case)]
                                       for case in cases]}
            history.append(record)
            print(f"Supervised {epoch+1}/{epochs}: loss={record['loss']:.4f}", flush=True)
    return policy, history


def train_score(policy, cases, scorer):
    policy.eval()
    sites = [[case.candidates[i] for i in select_sites(policy, case)] for case in cases]
    values = [scorer.score(index, case, names) for index, (case, names) in enumerate(zip(cases, sites))]
    return float(np.mean(values)), sites


def fine_tune(cases, supervised, *, updates=20, eval_every=5, seed=42,
              output_dir: Path, episodes_per_update=16, ppo_epochs=4):
    scorer = RTScorer()
    best_score, initial_sites = train_score(supervised, cases, scorer)
    best = {"update": 0, "train_score": best_score, "sites": initial_sites}
    checkpoints = [dict(best)]
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": copy.deepcopy(supervised.state_dict()), "update": 0,
                "train_score": best_score}, output_dir / "best.pt")

    def callback(policy, record):
        if record["update"] % eval_every and record["update"] != updates:
            return
        score, sites = train_score(policy, cases, scorer)
        entry = {"update": record["update"], "train_score": score, "sites": sites}
        checkpoints.append(entry)
        if score > best["train_score"]:
            best.update(entry)
            torch.save({"state_dict": copy.deepcopy(policy.state_dict()),
                        "update": record["update"], "train_score": score},
                       output_dir / "best.pt")
        print(f"PPO checkpoint {record['update']}/{updates}: "
              f"train_score={score:.5f}, best={best['train_score']:.5f}", flush=True)

    tuned, history = train(cases, variant="joint", width=supervised.width,
                           updates=updates, episodes_per_update=episodes_per_update,
                           ppo_epochs=ppo_epochs, seed=seed, scorer=scorer,
                           policy_factory=RSSPolicy, reward_mode="incremental",
                           initial_policy=copy.deepcopy(supervised), on_update=callback)
    torch.save({"state_dict": tuned.state_dict(), "update": updates}, output_dir / "last.pt")
    selected = RSSPolicy(cases[0].valid.shape[0], "joint", supervised.width).to(cases[0].features.device)
    selected.load_state_dict(torch.load(output_dir / "best.pt", map_location=cases[0].features.device,
                                        weights_only=True)["state_dict"])
    return selected, best, checkpoints, history
