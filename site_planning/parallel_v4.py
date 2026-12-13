"""Chunked Torch evaluation and lockstep episode sampling for v4."""
from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Categorical

from site_planning.core import Choice
from site_planning.validate_spatial_mappo import viable_actions
from site_planning.residual_lookahead_v4 import FREQUENCIES, observation


class ParallelIncrementalEvaluator:
    """Torch accelerator around an IncrementalEvaluator; scores retain its objective."""

    def __init__(self, problem, device, pair_chunk=2, frequency_chunk=9,
                 dtype=torch.float64, shared=None):
        self.problem = problem
        self.device = torch.device(device)
        self.dtype = dtype
        self.pair_chunk = pair_chunk
        self.frequency_chunk = frequency_chunk
        if shared is None:
            self.maps = torch.stack([torch.as_tensor(problem.maps[s], device=device, dtype=dtype)
                                     for s in problem.candidates])
            self.map_best = self.maps.max(1).values
            self.map_indices = torch.arange(len(problem.candidates), device=device)
        else:
            self.maps = shared.maps
            self.map_best = shared.map_best
            lookup = {site: i for i, site in enumerate(shared.problem.candidates)}
            self.map_indices = torch.as_tensor([lookup[s] for s in problem.candidates], device=device)
        self.valid = torch.as_tensor(problem.valid, device=device)
        self.frequencies = torch.as_tensor(FREQUENCIES, device=device)

    def _score_pairs(self, states, pairs):
        """Return best Choice and [score, gain, loss, RSS] for (environment, candidate)."""
        p = self.problem
        answers = []
        for start in range(0, len(pairs), self.pair_chunk):
            batch = pairs[start:start+self.pair_chunk]
            env_ids = [i for i, _ in batch]
            site_ids = [j for _, j in batch]
            powers = self.maps[self.map_indices[site_ids]]
            state_batch = [states[i] for i in env_ids]
            best = torch.stack([torch.as_tensor(s['best'], device=self.device, dtype=self.dtype) for s in state_batch])
            old_channel = torch.stack([torch.as_tensor(s['channel'], device=self.device, dtype=torch.long) for s in state_batch])
            freq_sum = torch.stack([torch.as_tensor(s['sum'], device=self.device, dtype=self.dtype) for s in state_batch])
            old_joint = torch.stack([torch.as_tensor(s['joint'], device=self.device) for s in state_batch])
            own_same = None
            if not p.evaluator.config.same_site_interference:
                own_same = torch.stack([torch.as_tensor(s['own_same'], device=self.device, dtype=self.dtype) for s in state_batch])
            candidate_best, sector = powers.max(1)
            new_serves = candidate_best > best
            signal = torch.where(new_serves, candidate_best, best)
            rss_ok = self.valid[None] & (signal >= p.rss_threshold)
            rss_rate = rss_ok.flatten(1).sum(1).to(self.dtype) / p.denominator
            roof_rate = torch.as_tensor([(sum(p.evaluator.site_info.get(c.site_id, {}).get('type') == 'rooftop'
                                             for c in s['plan']) + int(p.roof[j])) / (len(s['plan'])+1)
                                         for s, j in zip(state_batch, site_ids)], device=self.device, dtype=self.dtype)
            best_scores = torch.full((len(batch),), -float('inf'), device=self.device, dtype=self.dtype)
            best_freq = torch.zeros(len(batch), device=self.device, dtype=torch.long)
            best_gain = torch.zeros_like(best_scores)
            best_loss = torch.zeros_like(best_scores)
            for offset in range(0, 27, self.frequency_chunk):
                freqs = self.frequencies[offset:offset+self.frequency_chunk]
                channels = torch.where(new_serves[:, None],
                                       freqs[:, sector].permute(1, 0, 2, 3, 4),
                                       old_channel[:, None])
                total = freq_sum[:, None].expand(-1, len(freqs), -1, -1, -1, -1).gather(
                    2, channels[:, :, None]).squeeze(2).clone()
                candidate_own = torch.zeros_like(total) if own_same is not None else None
                for q in range(3):
                    contribution = torch.where(channels == freqs[None, :, q, None, None, None],
                                               powers[:, None, q], 0)
                    total += contribution
                    if candidate_own is not None:
                        candidate_own += contribution
                own = signal[:, None] if candidate_own is None else torch.where(
                    new_serves[:, None], candidate_own, own_same[:, None])
                joint = rss_ok[:, None] & (signal[:, None] /
                    ((total-own).clamp_min(0) + p.evaluator.noise_w) >= p.sinr_threshold)
                rate = joint.flatten(2).sum(2).to(self.dtype) / p.denominator
                gain = (joint & ~old_joint[:, None]).flatten(2).sum(2).to(self.dtype) / p.denominator
                loss = (~joint & old_joint[:, None]).flatten(2).sum(2).to(self.dtype) / p.denominator
                score = rate + p.evaluator.config.rss_weight*rss_rate[:, None] + p.evaluator.config.rooftop_bonus*roof_rate[:, None]
                val, idx = score.max(1)
                better = val > best_scores
                best_scores = torch.where(better, val, best_scores)
                best_freq = torch.where(better, idx+offset, best_freq)
                best_gain = torch.where(better, gain.gather(1, idx[:, None]).squeeze(1), best_gain)
                best_loss = torch.where(better, loss.gather(1, idx[:, None]).squeeze(1), best_loss)
            values = torch.stack((best_scores, best_gain, best_loss, rss_rate), 1).cpu().numpy()
            for n, (_, j) in enumerate(batch):
                choice = Choice(p.candidates[j], tuple(int(x) for x in FREQUENCIES[int(best_freq[n])]))
                answers.append((choice, values[n].astype(np.float32)))
        return answers

    def all_marginals_batch(self, states, selected, budgets, top_m=0):
        p = self.problem
        allowed_list, choices_list, margins_list, pairs = [], [], [], []
        for e, (state, indices, k) in enumerate(zip(states, selected, budgets)):
            allowed = viable_actions(p.evaluator, p.existing, p.candidates, indices, k).numpy()
            valid_indices = np.flatnonzero(allowed)
            limit = top_m[e] if isinstance(top_m, (list, tuple)) else top_m
            if limit and len(valid_indices) > limit:
                gap = torch.as_tensor(p.valid & ~state['rss_ok'], device=self.device)
                potential = ((self.map_best[self.map_indices[valid_indices]] >= p.rss_threshold) & gap).flatten(1).sum(1)
                valid_indices = valid_indices[torch.topk(potential, limit).indices.cpu().numpy()]
                allowed[:] = False
                allowed[valid_indices] = True
            allowed_list.append(allowed)
            choices_list.append([None]*len(p.candidates))
            margins_list.append(np.zeros((len(p.candidates), 5), np.float32))
            pairs.extend((e, int(j)) for j in valid_indices)
        results = self._score_pairs(states, pairs)
        current = [p.evaluator.planning_score(s['plan']) for s in states]
        for (e, j), (choice, values) in zip(pairs, results):
            choices_list[e][j] = choice
            margins_list[e][j, :4] = values
            margins_list[e][j, 4] = values[0]-current[e]
        return allowed_list, choices_list, margins_list


def vector_rollout(problem, accelerator, policy, budgets, device, exclusion=True, top_m=0):
    """Sample same-region episodes with one policy forward at each time step."""
    count = len(budgets)
    plans = [list(problem.existing) for _ in budgets]
    selected = [[] for _ in budgets]
    records = [[] for _ in budgets]
    scores = [[problem.evaluator.planning_score(plan)] for plan in plans]
    for step in range(max(budgets)):
        active = [i for i, k in enumerate(budgets) if step < k]
        states = [problem.state(plans[i]) for i in active]
        masks, choices, margins = accelerator.all_marginals_batch(
            states, [selected[i] for i in active], [budgets[i] for i in active], top_m)
        obs = [observation(problem, s, m, g, selected[i], budgets[i], device, exclusion)
               for i, s, m, g in zip(active, states, masks, margins)]
        stacked = [torch.stack([o[j] for o in obs]) for j in range(5)]
        with torch.no_grad():
            logits, values = policy.forward_batch(*stacked)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            logp = dist.log_prob(actions)
            entropy = dist.entropy()
        for n, i in enumerate(active):
            index = int(actions[n])
            plans[i].append(choices[n][index])
            selected[i].append(index)
            scores[i].append(problem.evaluator.planning_score(plans[i]))
            records[i].append((obs[n], actions[n], logp[n], values[n], entropy[n]))
    return list(zip(plans, records, scores))


def parallel_inference_plans(problem, accelerator, specs, k, device,
                             exclusion=True):
    """Advance learned, ablated, zero-learning and greedy paths in shared batches.

    specs maps method name to (policy, beam_width, critic_beta, top_m). A name
    equal to ``greedy`` uses exact marginal argmax with no initial shortlist.
    """
    beams = {name: [(list(problem.existing), [], 0.0)] for name in specs}

    def evaluate(items):
        states = [problem.state(plan) for _, plan, _, _ in items]
        masks, choices, margins = accelerator.all_marginals_batch(
            states, [selected for _, _, selected, _ in items], [k]*len(items),
            [specs[name][3] for name, _, _, _ in items])
        obs = [observation(problem, state, mask, margin, selected, k, device, exclusion)
               for state, mask, margin, (_, _, selected, _) in
               zip(states, masks, margins, items)]
        return list(zip(masks, choices, margins, obs))

    def policy_outputs(items, evaluated):
        outputs = [None]*len(items)
        groups = {}
        for index, (name, _, _, _) in enumerate(items):
            policy = specs[name][0]
            groups.setdefault(id(policy), (policy, []))[1].append(index)
        for policy, indices in groups.values():
            batch = [torch.stack([evaluated[i][3][j] for i in indices])
                     for j in range(5)]
            logits, values = policy.forward_batch(*batch)
            for row, index in enumerate(indices):
                outputs[index] = (logits[row], values[row])
        return outputs

    for step in range(k):
        items = [(name, *beam) for name, group in beams.items() for beam in group]
        evaluated = evaluate(items)
        with torch.no_grad():
            outputs = policy_outputs(items, evaluated)
        expanded = {name: [] for name in specs}
        for (name, plan, selected, priority), (allowed, choices, margins, _), (logits, _) in zip(
                items, evaluated, outputs):
            policy, width, _, _ = specs[name]
            if name == "greedy":
                indices = [int(np.argmax(np.where(allowed, margins[:, 4], -np.inf)))]
            elif width == 1:
                indices = [int(logits.argmax())]
            else:
                indices = torch.topk(logits, min(width, int(allowed.sum()))).indices.tolist()
            logp = torch.log_softmax(logits, 0)
            for index in indices:
                expanded[name].append((plan+[choices[index]], selected+[index],
                                       priority+float(logp[index])))
        if step+1 < k:
            future_items = [(name, *beam) for name, group in expanded.items()
                            if specs[name][2] for beam in group]
            if future_items:
                future_evaluated = evaluate(future_items)
                with torch.no_grad():
                    future_outputs = policy_outputs(future_items, future_evaluated)
                future_values = {(name, tuple(selected)): float(value)
                                 for (name, _, selected, _), (_, value) in
                                 zip(future_items, future_outputs)}
                for name, group in expanded.items():
                    beta = specs[name][2]
                    if beta:
                        expanded[name] = [(plan, selected,
                                           priority+beta*future_values[(name, tuple(selected))])
                                          for plan, selected, priority in group]
        beams = {name: sorted(group, key=lambda item: item[2], reverse=True)[:specs[name][1]]
                 for name, group in expanded.items()}
    return {name: max((item[0] for item in group),
                      key=problem.evaluator.planning_score)
            for name, group in beams.items()}
