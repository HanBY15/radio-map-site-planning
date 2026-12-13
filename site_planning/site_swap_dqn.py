"""Double DQN for replacing sites in a fixed-size planning solution."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import copy

import numpy as np
import torch
from torch import nn

from site_planning.core import Choice
from site_planning.diagnose_site_frequency import _best_frequencies


@dataclass
class SwapCase:
    evaluator: object
    existing: list[Choice]
    candidates: list[str]
    initial: list[str]
    profile: object


class SwapQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 96), nn.ReLU(),
                                 nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 1))

    def forward(self, actions):
        return self.net(actions).squeeze(-1)


class PlanScores:
    def __init__(self):
        self.cache = {}
        self.evaluations = 0

    def score(self, case: SwapCase, sites: list[str]) -> float:
        key = (id(case.evaluator), tuple((c.site_id, c.channels())
                                           for c in case.existing), tuple(sites))
        if key not in self.cache:
            plan = _best_frequencies(case.evaluator, case.existing, sites)
            self.cache[key] = case.evaluator.planning_score(plan)
            self.evaluations += 1
        return self.cache[key]


def actions(case: SwapCase, sites: list[str], remaining: int, maximum: int):
    """Return legal replacement actions and features; stop is always last."""
    if len(sites) != len(case.initial):
        raise ValueError("Site budget changed")
    info = case.evaluator.site_info
    extent = max(case.evaluator.geometry.shape[1:]) * 5.0
    index = {site: i for i, site in enumerate(case.candidates)}
    chosen = set(sites)
    pairs, rows = [], []
    for remove_at, removed in enumerate(sites):
        keep = sites[:remove_at] + sites[remove_at + 1:]
        keep_indices = [index[site] for site in keep]
        marginal = case.profile.dynamic_features(keep_indices)[:, 0].detach().cpu().numpy()
        for added in case.candidates:
            if added in chosen:
                continue
            proposal = keep + [added]
            if not case.evaluator.valid_plan(case.existing +
                [Choice(site, (0, 1, 2)) for site in proposal]):
                continue
            a, b = info[removed], info[added]
            selected_xy = np.asarray([[info[s]["x_m"], info[s]["y_m"]]
                                      for s in sites], dtype=np.float32)
            center = selected_xy.mean(axis=0)
            distance = min((np.hypot(b["x_m"] - info[s]["x_m"],
                                      b["y_m"] - info[s]["y_m"])
                            for s in keep), default=extent)
            rows.append([a["x_m"]/extent, a["y_m"]/extent,
                         b["x_m"]/extent, b["y_m"]/extent,
                         (b["x_m"]-a["x_m"])/extent,
                         (b["y_m"]-a["y_m"])/extent,
                         float(a["type"] == "rooftop"),
                         float(b["type"] == "rooftop"),
                         float(marginal[index[added]]),
                         float(distance/extent),
                         float(np.hypot(*(center - [b["x_m"], b["y_m"]]))/extent),
                         remaining/max(1, maximum)])
            pairs.append((remove_at, added))
    selected_xy = np.asarray([[info[s]["x_m"], info[s]["y_m"]]
                              for s in sites], dtype=np.float32)
    center = selected_xy.mean(axis=0)
    selected_footprints = case.profile.footprints[[index[s] for s in sites]]
    covered = torch.maximum(case.profile.existing,
                            selected_footprints.amax(dim=0))
    coverage = float((covered * case.profile.weights).sum()
                     / case.profile.weights.sum())
    rows.append([float(center[0]/extent), float(center[1]/extent),
                 0.0, 0.0, 0.0, 0.0, -1.0,
                 float(np.mean([info[s]["type"] == "rooftop" for s in sites])),
                 coverage, 0.0, 0.0, remaining/max(1, maximum)])
    pairs.append(None)
    return pairs, torch.tensor(rows, dtype=torch.float32)


def apply(sites: list[str], action):
    if action is None:
        return list(sites)
    index, added = action
    result = list(sites)
    result[index] = added
    return result


def plan(q: SwapQ, case: SwapCase, maximum: int, device: str = "cpu"):
    sites = list(case.initial)
    history = []
    with torch.no_grad():
        for step in range(maximum):
            options, features = actions(case, sites, maximum-step, maximum)
            choice = int(q(features.to(device)).argmax())
            action = options[choice]
            if action is None:
                break
            new = apply(sites, action)
            history.append({"removed": sites[action[0]], "added": action[1]})
            sites = new
    return sites, history


def reference_plan(case: SwapCase, maximum: int, *, mode: str,
                   proposal_limit: int, seed: int):
    """Random swap or bounded RT greedy swap from the same initial plan."""
    if mode not in {"random", "greedy"} or proposal_limit < 1:
        raise ValueError("Invalid replacement reference")
    rng = np.random.default_rng(seed)
    scores = PlanScores()
    sites = list(case.initial)
    current = scores.score(case, sites) if mode == "greedy" else None
    for step in range(maximum):
        options, _ = actions(case, sites, maximum-step, maximum)
        candidates = options[:-1]
        if not candidates:
            break
        if mode == "random":
            chosen = candidates[int(rng.integers(len(candidates)))]
        else:
            subset = rng.choice(len(candidates),
                                size=min(proposal_limit, len(candidates)), replace=False)
            scored = [(scores.score(case, apply(sites, candidates[int(index)])),
                       candidates[int(index)]) for index in subset]
            best_score, chosen = max(scored, key=lambda row: row[0])
            if best_score <= current + 1e-12:
                break
            current = best_score
        sites = apply(sites, chosen)
    return sites, scores.evaluations


def train(cases: list[SwapCase], maximum: int, *, episodes: int = 100,
          batch_size: int = 32, replay_capacity: int = 5000,
          target_interval: int = 100, seed: int = 42, device: str = "cpu"):
    if not cases or maximum < 1 or episodes < 1 or batch_size < 1:
        raise ValueError("Invalid swap training settings")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    online, target = SwapQ().to(device), SwapQ().to(device)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=3e-4)
    memory = deque(maxlen=replay_capacity)
    scores = PlanScores()
    updates = 0
    for episode in range(episodes):
        case = cases[episode % len(cases)]
        sites = list(case.initial)
        current = scores.score(case, sites)
        epsilon = max(0.05, 0.5 * (1 - episode/max(1, episodes-1)))
        for step in range(maximum):
            options, features = actions(case, sites, maximum-step, maximum)
            if rng.random() < epsilon:
                # Explore actual replacements; the stop action is learned from
                # its zero return and remains available to the greedy policy.
                chosen = int(rng.integers(max(1, len(options)-1)))
            else:
                with torch.no_grad():
                    chosen = int(online(features.to(device)).argmax())
            action = options[chosen]
            next_sites = apply(sites, action)
            terminal = action is None or step + 1 == maximum
            next_score = current if action is None else scores.score(case, next_sites)
            next_features = (None if terminal else actions(
                case, next_sites, maximum-step-1, maximum)[1])
            memory.append((features[chosen], next_score-current,
                           next_features, terminal))
            sites, current = next_sites, next_score
            if len(memory) >= 2:
                indices = rng.choice(len(memory),
                                     size=min(batch_size, len(memory)), replace=False)
                samples = [memory[int(i)] for i in indices]
                predicted = online(torch.stack([item[0] for item in samples]).to(device))
                with torch.no_grad():
                    bootstrap = []
                    for _, reward, nxt, done in samples:
                        if done:
                            bootstrap.append(float(reward))
                        else:
                            pick = int(online(nxt.to(device)).argmax())
                            bootstrap.append(float(reward) + float(target(nxt.to(device))[pick]))
                    desired = torch.tensor(bootstrap, dtype=predicted.dtype, device=device)
                loss = nn.functional.smooth_l1_loss(predicted, desired)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 1.0)
                optimizer.step()
                updates += 1
                if updates % target_interval == 0:
                    target.load_state_dict(online.state_dict())
            if terminal:
                break
    return online.eval(), {"episodes": episodes, "updates": updates,
                           "evaluated_plans": scores.evaluations,
                           "cached_plans": len(scores.cache)}
