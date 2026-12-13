"""Ordered K=2 score surrogate with three-member ensembles and RT audit labels."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from site_planning.core import CoverageEvaluator
from site_planning.diagnose_site_frequency import _best_frequencies
from site_planning.compare_coverage_features import _save


def legal_pairs(case):
    if case.budget != 2:
        raise ValueError("Combination scorer supports complete K=2 plans only")
    return [(i, j) for i in case.available([]).nonzero().flatten().tolist()
            for j in case.available([i]).nonzero().flatten().tolist()]


def split_pairs(pairs, validation_groups, seed):
    """Keep both orderings of a site pair in the same split."""
    groups = sorted({tuple(sorted(pair)) for pair in pairs})
    if len(groups) < 2:
        raise ValueError("At least two feasible unordered pairs are required")
    rng = np.random.default_rng(seed)
    count = min(validation_groups, max(1, len(groups)//4))
    heldout = {groups[i] for i in rng.permutation(len(groups))[:count]}
    return ([p for p in pairs if tuple(sorted(p)) not in heldout],
            [p for p in pairs if tuple(sorted(p)) in heldout])


def fingerprint(case):
    """Labels depend on raw RSS, geometry, existing network and exact evaluator."""
    digest = hashlib.sha256()
    metadata = {"version": 1, "budget": case.budget, "candidates": case.candidates,
                "existing": [asdict(c) for c in case.existing],
                "evaluation": asdict(case.evaluator.config),
                "channel_count": case.evaluator.channel_count,
                "site_info": case.evaluator.site_info,
                "target": "absolute planning_score after ordered greedy frequency + one refinement"}
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    digest.update(inspect.getsource(_best_frequencies).encode())
    digest.update(inspect.getsource(CoverageEvaluator).encode())
    digest.update(np.ascontiguousarray(case.evaluator.geometry).tobytes())
    for site in [c.site_id for c in case.existing] + case.candidates:
        power = np.ascontiguousarray(case.evaluator.maps[site].rss_w)
        digest.update(str((power.dtype, power.shape)).encode())
        digest.update(power.tobytes())
    return digest.hexdigest(), metadata


class LabelStore:
    def __init__(self, path: Path, case):
        self.path, self.case = path, case
        signature, metadata = fingerprint(case)
        self.data = {"fingerprint": signature, "metadata": metadata, "labels": {}}
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["fingerprint"] != signature:
                raise ValueError(f"RT label cache is stale: {path}; use a new output directory")
            self.data = old
        self.new_evaluations = 0

    def key(self, pair):
        if len(pair) != 2:
            raise ValueError("Labels must describe complete two-site plans")
        return ",".join(map(str, pair))

    def evaluate(self, pair):
        i, j = map(int, pair)
        if not self.case.available([])[i] or not self.case.available([i])[j]:
            raise ValueError("Illegal site pair")
        key = self.key(pair)
        if key not in self.data["labels"]:
            plan = self.case.prefix_plan([i, j])
            self.data["labels"][key] = {
                "sites": [self.case.candidates[i], self.case.candidates[j]],
                "score": self.case.evaluator.planning_score(plan),
                "metrics": self.case.evaluator.evaluate(plan),
                "added": [asdict(c) for c in plan[len(self.case.existing):]]}
            self.new_evaluations += 1
            _save(self.path, self.data)  # Commit each expensive label, including interrupted rounds.
        return self.data["labels"][key]


class CombinationScoreNet(nn.Module):
    def __init__(self, heights, width=16):
        super().__init__()
        self.heights, self.width = heights, width
        self.encoder = nn.Sequential(
            nn.Conv2d(12 * heights + 1, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(width * 16, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(72, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, case, pairs):
        indices = torch.as_tensor(pairs, device=case.features.device, dtype=torch.long)
        first, second = indices[:, 0], indices[:, 1]
        maps = torch.cat((case.candidate_input[first], case.candidate_input[second],
                          case.state([]).expand(len(indices), -1, -1, -1)), dim=1)
        features = torch.cat((self.encoder(maps), case.features[first], case.features[second]), dim=1)
        maximum = 1 + case.evaluator.config.rss_weight + case.evaluator.config.rooftop_bonus
        return self.head(features).flatten().sigmoid() * maximum


def train_ensemble(cases, pools, stores, *, epochs=100, width=16, batch_size=32, seed=42):
    if min(epochs, width, batch_size) < 1 or any(not p for p in pools):
        raise ValueError("Invalid training settings or empty training pool")
    models, histories = [], []
    for member in range(3):
        torch.manual_seed(seed + member)
        rng = np.random.default_rng(seed + member)
        model = CombinationScoreNet(cases[0].valid.shape[0], width).to(cases[0].features.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        # Bootstrap complete unordered pairs: reverse orders remain grouped.
        bootstrap = []
        for pool in pools:
            groups = sorted({tuple(sorted(pair)) for pair in pool})
            drawn = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
            bootstrap.append([p for group in drawn for p in pool if tuple(sorted(p)) == group])
        history = []
        for epoch in range(epochs):
            errors = []
            for case, pool, store in zip(cases, bootstrap, stores):
                order = rng.permutation(len(pool))
                for start in range(0, len(pool), batch_size):
                    pairs = [pool[i] for i in order[start:start+batch_size]]
                    target = case.features.new_tensor([store.data["labels"][store.key(p)]["score"] for p in pairs])
                    prediction = model(case, pairs)
                    regression = (prediction-target).square().mean()
                    # Same-region ranking discourages swapping genuinely different plans.
                    delta = target[:, None] - target[None, :]
                    use = delta.abs() > .005
                    ranking = (torch.nn.functional.softplus(
                        -(prediction[:, None]-prediction[None, :])*delta.sign()/.02)[use].mean()
                               if use.any() else prediction.sum()*0)
                    loss = regression + .001 * ranking
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    errors.append(float(regression.detach()))
            history.append(float(np.mean(errors)))
            if (epoch+1) % 20 == 0 or epoch+1 == epochs:
                print(f"Scorer {member+1}/3 epoch {epoch+1}/{epochs} mse={history[-1]:.6f}", flush=True)
        models.append(model.eval())
        histories.append(history)
    return models, histories


@torch.no_grad()
def predict(models, case, pairs, batch_size=64):
    if not pairs:
        return np.empty(0), np.empty(0)
    members = []
    for model in models:
        model.eval()
        members.append(torch.cat([model(case, pairs[start:start+batch_size])
                                  for start in range(0, len(pairs), batch_size)]).cpu().numpy())
    return np.mean(members, axis=0), np.std(members, axis=0)


def acquire(pairs, mean, std, *, top=10, uncertain=5, random=5, penalty=1., seed=42):
    """Disjoint quotas over previously unlabelled eligible pairs."""
    chosen, reasons = [], []
    for order, count, reason in ((np.argsort(-(mean-penalty*std)), top, "conservative_top"),
                                  (np.argsort(-std), uncertain, "disagreement"),
                                  (np.random.default_rng(seed).permutation(len(pairs)), random, "random")):
        available = [int(i) for i in order if int(i) not in chosen][:count]
        chosen.extend(available)
        reasons.extend([reason]*len(available))
    return [(pairs[i], float(mean[i]), float(std[i]), reason) for i, reason in zip(chosen, reasons)]


def audit(models, case, pairs, store, tolerance=.02):
    mean, std = predict(models, case, pairs)
    labels = [store.evaluate(pair) for pair in pairs]
    actual = np.array([row["score"] for row in labels])
    errors = mean - actual
    top = int(np.argmax(mean))
    return {"count": len(pairs), "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "overestimate_p95": float(np.quantile(np.maximum(errors, 0), .95)),
            "top1_regret_within_audit_pool": float(actual.max()-actual[top]),
            "empirical_overestimate_check_passed": bool(np.quantile(np.maximum(errors, 0), .95) <= tolerance),
            "note": "Empirical check only; ensemble disagreement is not a calibrated confidence interval",
            "predictions": [{"pair": list(p), "predicted": float(m), "std": float(s),
                             "actual": label} for p, m, s, label in zip(pairs, mean, std, labels)]}
