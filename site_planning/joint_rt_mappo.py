"""Shared-agent CTDE MAPPO with Sionna RT base maps and 120-degree sector cycles."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Mapping
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, SiteMaps
from site_planning.validate_spatial_mappo import viable_actions

PERMUTATIONS = tuple(permutations(range(3)))


class RotatedMapBank(Mapping):
    """120-degree tri-sector relabeling of each RT base map."""
    def __init__(self, base, sites, region_dir, dataset_code, samples, bins, rt_config=None):
        self.base = base
        self.sites = list(sites)
        self.region_dir = Path(region_dir)
        self.bins = bins
        if bins not in (1, 3):
            raise ValueError("120-degree rotations require --azimuth-bins 1 or 3")
        self.cache = {}
        self.loaded = 0
        self.ids = {self.variant(s, a): (s, a) for s in sites for a in range(bins)}

    def variant(self, site, angle):
        return site if angle == 0 else f"{site}__rot{angle:02d}"

    def __iter__(self):
        return iter(self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        if key not in self.ids:
            raise KeyError(key)
        if key in self.cache:
            return self.cache[key]
        site, angle = self.ids[key]
        base = self.base[site]
        if angle == 0:
            result = base
        else:
            # 0/120/240-degree sectors have identical patterns and pointings
            # after a 120-degree cyclic rotation. Frequency is assigned later.
            result = SiteMaps(key, np.roll(base.rss_w, -angle, axis=0),
                              np.roll(base.ray_hit, -angle, axis=0))
        self.cache[key] = result
        self.loaded += int(angle != 0)
        return result


class ValueNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(0.))
        self.register_buffer("var", torch.tensor(1.))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, values):
        values = values.detach().flatten()
        if not len(values):
            return
        n = torch.tensor(float(len(values)), device=values.device)
        mean = values.mean()
        var = values.var(unbiased=False)
        delta = mean-self.mean
        total = self.count+n
        self.var.copy_((self.var*self.count+var*n+delta.square()*self.count*n/total)/total)
        self.mean.copy_(self.mean+delta*n/total)
        self.count.copy_(total)

    def normalize(self, x):
        return (x-self.mean)/self.var.clamp_min(1e-6).sqrt()

    def denormalize(self, x):
        return x*self.var.clamp_min(1e-6).sqrt()+self.mean


class SharedAgentMAPPO(nn.Module):
    def __init__(self, azimuth_bins=3):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(7, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(64*16, 128), nn.ReLU())
        self.context = nn.Sequential(nn.Linear(128+4, 128), nn.ReLU())
        self.site_head = nn.Sequential(nn.Linear(128+68, 64), nn.ReLU(), nn.Linear(64, 1))
        self.local = nn.Sequential(nn.Linear(43, 128), nn.ReLU())
        self.az_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(),
                                     nn.Linear(128, azimuth_bins))
        self.freq_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 6))
        self.critic = nn.Sequential(nn.Linear(128+4+43, 128), nn.ReLU(), nn.Linear(128, 1))
        self.value_norm = ValueNorm()

    def forward(self, spatial, global_vector, candidate, local):
        g = self.context(torch.cat((self.spatial(spatial[None])[0], global_vector)))
        site_logits = self.site_head(torch.cat((candidate, g.expand(len(candidate), -1)), 1)).flatten()
        if len(local):
            h = self.local(local)
            pair = torch.cat((h, g.expand(len(local), -1)), 1)
            az_logits, freq_logits = self.az_head(pair), self.freq_head(pair)
        else:
            az_logits = g.new_zeros((0, self.az_head[-1].out_features))
            freq_logits = g.new_zeros((0, 6))
        agent_summary = local.mean(0) if len(local) else g.new_zeros(43)
        value = self.value_norm.denormalize(self.critic(
            torch.cat((g, global_vector, agent_summary))).squeeze())
        return site_logits, az_logits, freq_logits, value


def _physical_state(evaluator, plan, return_joint=False):
    shape = evaluator.geometry.shape
    powers = np.stack([evaluator.maps[c.site_id].rss_w for c in plan]).reshape(-1, *shape)
    channels = np.asarray([ch for c in plan for ch in c.channels()])
    serving = powers.argmax(0)
    signal = np.take_along_axis(powers, serving[None], 0)[0]
    sums = np.stack([powers[channels == ch].sum(0, dtype=np.float64) for ch in range(3)])
    serving_ch = channels[serving]
    total = np.take_along_axis(sums, serving_ch[None], 0)[0]
    interference = total-signal
    if not evaluator.config.same_site_interference:
        for i, choice in enumerate(plan):
            own = powers[3*i:3*i+3]
            for q, ch in enumerate(choice.channels()):
                mask = serving == 3*i+q
                same = own[np.asarray(choice.channels()) == ch].sum(0)
                interference[mask] -= (same-own[q])[mask]
    sinr = signal/(np.maximum(interference, 0)+evaluator.noise_w)
    rss = signal >= 10**((evaluator.config.rss_threshold_dbm-30)/10)
    joint = evaluator.geometry & rss & (sinr >= 10**(evaluator.config.sinr_threshold_db/10))
    channels_map = [np.clip((10*np.log10(np.maximum(sums[i], 1e-19))+160)/100, 0, 1)
                    for i in range(3)]
    channel4 = np.clip((10*np.log10(np.maximum(sinr, 1e-12))+20)/40, 0, 1)
    position = np.zeros(shape, np.float32)
    info = evaluator.site_info
    all_xy = np.asarray([[v["x_m"], v["y_m"]] for v in info.values()], np.float32)
    low, high = all_xy.min(0), all_xy.max(0)
    for choice in plan:
        meta = info[choice.site_id]
        xy = np.asarray([meta["x_m"], meta["y_m"]])
        index = np.clip(np.rint((xy-low)/(high-low+1e-6)*
                                 (np.asarray(shape[1:][::-1])-1)).astype(int), 0,
                        np.asarray(shape[1:][::-1])-1)
        position[:, index[1], index[0]] = 1
    channels_map += [channel4, (~joint & evaluator.geometry).astype(np.float32),
                     evaluator.geometry.astype(np.float32), position]
    image = np.stack([x.mean(0) for x in channels_map]).astype(np.float32)
    image = torch.from_numpy(image)
    return (image, joint) if return_joint else image


def _existing_loss(evaluator, p0_joint, plan):
    """Fraction of valid cells covered by P0 but lost by the current plan."""
    _, joint = _physical_state(evaluator, plan, return_joint=True)
    return float(np.count_nonzero(p0_joint & ~joint) / evaluator.geometry.sum())


def _candidate_features(evaluator, candidates):
    coords = np.asarray([[evaluator.site_info[s]["x_m"], evaluator.site_info[s]["y_m"]]
                         for s in candidates], np.float32)
    low, high = coords.min(0), coords.max(0)
    rows = []
    for site, xy in zip(candidates, coords):
        power = evaluator.maps[site].rss_w.max(0)
        cover = (power >= 10**((evaluator.config.rss_threshold_dbm-30)/10)) & evaluator.geometry
        rows.append([*(xy-low)/(high-low+1e-6),
                     float(evaluator.site_info[site].get("type") == "rooftop"),
                     cover.sum()/max(1, evaluator.geometry.sum())])
    return torch.tensor(rows, dtype=torch.float32)


def _candidate_cover2d(evaluator, site):
    cache = getattr(evaluator, "_joint_candidate_cover2d", None)
    if cache is None:
        cache = {}
        evaluator._joint_candidate_cover2d = cache
    if site not in cache:
        threshold = 10**((evaluator.config.rss_threshold_dbm-30)/10)
        cache[site] = (evaluator.maps[site].rss_w.max(0) >= threshold).mean(0).astype(np.float32)
    return cache[site]


def _local_features(evaluator, agents, azimuths, freq_codes, candidates, budget, turn, turns,
                    existing=()):
    coords = np.asarray([[evaluator.site_info[s]["x_m"], evaluator.site_info[s]["y_m"]]
                         for s in candidates], np.float32)
    low, high = coords.min(0), coords.max(0)
    span = np.maximum(high-low, 1)
    result = []
    for index, site in enumerate(agents):
        own = np.asarray([evaluator.site_info[site]["x_m"], evaluator.site_info[site]["y_m"]])
        freq = np.zeros(9, np.float32)
        for q, channel in enumerate(PERMUTATIONS[freq_codes[index]]):
            freq[3*q+channel] = 1
        neighbors = []
        for j, other in enumerate(agents):
            if j == index:
                continue
            pos = np.asarray([evaluator.site_info[other]["x_m"], evaluator.site_info[other]["y_m"]])
            delta = (pos-own)/span
            radians = 2*np.pi*azimuths[j]/budget[1]
            other_freq = np.zeros(9, np.float32)
            for q, channel in enumerate(PERMUTATIONS[freq_codes[j]]):
                other_freq[3*q+channel] = 1
            neighbors.append((float(np.linalg.norm(delta)),
                              [*delta, np.sin(radians), np.cos(radians),
                               *other_freq]))
        for choice in existing:
            pos = np.asarray([evaluator.site_info[choice.site_id]["x_m"],
                              evaluator.site_info[choice.site_id]["y_m"]])
            delta = (pos-own)/span
            other_freq = np.zeros(9, np.float32)
            for q, channel in enumerate(choice.channels()):
                other_freq[3*q+channel] = 1
            neighbors.append((float(np.linalg.norm(delta)),
                              [*delta, 0., 1., *other_freq]))
        neighbors.sort(key=lambda x: x[0])
        near = [item[1] for item in neighbors[:2]]
        while len(near) < 2:
            near.append([0.]*13)
        radians = 2*np.pi*azimuths[index]/budget[1]
        row = [*((own-low)/span), np.sin(radians), np.cos(radians), *freq,
               1., index/max(1, budget[0]-1), len(agents)/max(1, budget[0]),
               turn/max(1, turns),
               *near[0], *near[1]]
        # 2+2+9+1+3+26 = 43
        result.append(row)
    return torch.tensor(result, dtype=torch.float32)


def _obs(evaluator, plan, agents, azimuths, freq_codes, candidates,
         candidate_features, selected, k, az_bins, turn, turns, phase, device,
         required_sites=None):
    spatial = _physical_state(evaluator, plan).to(device)
    global_vector = torch.tensor([len(agents)/k, (k-len(agents))/k,
                                  float(phase), evaluator.planning_score(plan)],
                                 dtype=torch.float32, device=device)
    existing = plan[:len(plan)-len(agents)]
    local = _local_features(evaluator, agents, azimuths, freq_codes,
                            candidates, (k, az_bins), turn, turns, existing).to(device)
    gap = spatial[4]
    aligned = []
    for site in candidates:
        cover = _candidate_cover2d(evaluator, site)
        overlap = torch.as_tensor(cover, dtype=gap.dtype, device=device)*gap
        aligned.append(F.adaptive_avg_pool2d(overlap[None, None], (8, 8)).flatten())
    candidate_features = torch.cat((candidate_features, torch.stack(aligned)), 1)
    if phase == 0:
        mask = viable_actions(evaluator, plan[:len(plan)-len(agents)],
                              candidates, selected,
                              k if required_sites is None else required_sites).to(device)
    else:
        mask = torch.zeros(len(candidates), dtype=torch.bool, device=device)
    return spatial, global_vector, candidate_features, local, mask


def _sample(logits, sample, mask=None):
    if mask is not None:
        logits = logits.masked_fill(~mask, -1e9)
    dist = Categorical(logits=logits)
    action = dist.sample() if sample else logits.argmax()
    return int(action), dist.log_prob(action)


def _rollout(case, policy, k, turns, device, sample=True,
             step_weight=10., terminal_weight=10., switch_weight=.01,
             existing_loss_weight=0.):
    region, evaluator, existing, candidates, bank = case
    candidate_features = _candidate_features(evaluator, candidates).to(device)
    plan = list(existing)
    agents, azimuths, freq_codes, selected = [], [], [], []
    records = []
    baseline = evaluator.planning_score(plan)
    p0_joint = (_physical_state(evaluator, plan, return_joint=True)[1]
                if existing_loss_weight else None)
    old_loss = 0.
    for step in range(k+turns):
        phase = 0 if step < k else 1
        obs = _obs(evaluator, plan, agents, azimuths, freq_codes, candidates,
                   candidate_features, selected, k, bank.bins,
                   max(0, step-k), turns, phase, device)
        with torch.no_grad():
            site_logits, az_logits, freq_logits, value = policy(*obs[:4])
        old_score = evaluator.planning_score(plan)
        site_action = None
        rf_actions = []
        logp = value.new_zeros(())
        switches = 0
        if phase == 0:
            site_action, lp = _sample(site_logits, sample, obs[4])
            logp += lp
            site = candidates[site_action]
            selected.append(site_action)
            agents.append(site)
            # Site choice is conditioned into the RF observation.
            rf_local = _local_features(evaluator, agents, azimuths+[0], freq_codes+[0],
                                       candidates, (k, bank.bins), 0, turns, existing).to(device)
            with torch.no_grad():
                _, az_logits, freq_logits, _ = policy(obs[0], obs[1], obs[2], rf_local)
            az, lp_az = _sample(az_logits[-1], sample)
            freq, lp_freq = _sample(freq_logits[-1], sample)
            logp += lp_az+lp_freq
            rf_actions = [(az, freq)]
            azimuths.append(az)
            freq_codes.append(freq)
            plan.append(Choice(bank.variant(site, az), PERMUTATIONS[freq]))
        else:
            new_az, new_freq = [], []
            for i in range(k):
                az, lp_az = _sample(az_logits[i], sample)
                freq, lp_freq = _sample(freq_logits[i], sample)
                logp += lp_az+lp_freq
                switches += int(az != azimuths[i] or freq != freq_codes[i])
                new_az.append(az); new_freq.append(freq)
                rf_actions.append((az, freq))
            azimuths, freq_codes = new_az, new_freq
            plan = list(existing)+[Choice(bank.variant(s, a), PERMUTATIONS[f])
                                    for s, a, f in zip(agents, azimuths, freq_codes)]
        score = evaluator.planning_score(plan)
        loss = (_existing_loss(evaluator, p0_joint, plan)
                if p0_joint is not None else 0.)
        reward = (step_weight*((score-existing_loss_weight*loss)
                               -(old_score-existing_loss_weight*old_loss))
                  -switch_weight*switches/max(1, k))
        if step == k+turns-1:
            reward += terminal_weight*(score-existing_loss_weight*loss-baseline)
        old_loss = loss
        records.append({"obs": obs, "rf_local": rf_local if phase == 0 else None,
                        "site_action": site_action, "rf_actions": rf_actions,
                        "old_logp": logp.detach(), "old_value": value.detach(),
                        "reward": reward})
    return plan, records


def _replay(policy, record):
    obs = record["obs"]
    site_logits, az_logits, freq_logits, value = policy(*obs[:4])
    logp = value.new_zeros(())
    if record["site_action"] is not None:
        dist = Categorical(logits=site_logits.masked_fill(~obs[4], -1e9))
        logp += dist.log_prob(torch.tensor(record["site_action"], device=value.device))
        _, az_logits, freq_logits, _ = policy(obs[0], obs[1], obs[2], record["rf_local"])
        az_logits, freq_logits = az_logits[-1:], freq_logits[-1:]
    entropy = value.new_zeros(())
    for i, (az, freq) in enumerate(record["rf_actions"]):
        az_dist = Categorical(logits=az_logits[i])
        freq_dist = Categorical(logits=freq_logits[i])
        logp += az_dist.log_prob(torch.tensor(az, device=value.device))
        logp += freq_dist.log_prob(torch.tensor(freq, device=value.device))
        entropy += az_dist.entropy()+freq_dist.entropy()
    return logp, value, entropy


def _returns(records, gamma, lam):
    rewards = torch.tensor([r["reward"] for r in records], dtype=torch.float32,
                           device=records[0]["old_value"].device)
    values = torch.stack([r["old_value"] for r in records])
    advantages = torch.empty_like(values)
    running = values.new_zeros(())
    for t in range(len(records)-1, -1, -1):
        next_value = values[t+1] if t+1 < len(records) else values.new_zeros(())
        running = rewards[t]+gamma*next_value-values[t]+gamma*lam*running
        advantages[t] = running
    return advantages, advantages+values


def greedy_plan(case, k, refine_steps):
    """Same P0, K, six frequency permutations and refinement budget as MAPPO."""
    _, evaluator, existing, candidates, _ = case
    plan = list(existing)
    selected = []
    for _ in range(k):
        allowed = viable_actions(evaluator, existing, candidates, selected, k).numpy()
        best = None
        for index in np.flatnonzero(allowed):
            for channels in PERMUTATIONS:
                trial = plan+[Choice(candidates[index], channels)]
                score = evaluator.planning_score(trial)
                if best is None or score > best[0]+1e-12:
                    best = score, int(index), trial[-1]
        if best is None:
            raise ValueError("Greedy could not complete a legal K-site plan")
        selected.append(best[1])
        plan.append(best[2])
    # Coordinate descent uses the same number of refinement rounds. It is a
    # clear deterministic comparator, although updates are sequential.
    for _ in range(refine_steps):
        changed = False
        for position in range(len(existing), len(plan)):
            best_choice, best_score = plan[position], evaluator.planning_score(plan)
            for channels in PERMUTATIONS:
                trial = list(plan)
                trial[position] = Choice(plan[position].site_id, channels)
                score = evaluator.planning_score(trial)
                if score > best_score+1e-12:
                    best_choice, best_score = trial[position], score
            changed |= best_choice != plan[position]
            plan[position] = best_choice
        if not changed:
            break
    return plan


def monitor_greedy(policy, cases, budgets, refine_steps, device, baseline_cache, update,
                   existing_loss_weight=0.):
    rows = []
    for case, k in zip(cases, budgets):
        region, evaluator, existing, _, _ = case
        key = (region, k, tuple((c.site_id, c.channels()) for c in existing))
        if key not in baseline_cache:
            baseline_cache[key] = greedy_plan(case, k, refine_steps)
        greedy = baseline_cache[key]
        with torch.no_grad():
            learned, _ = _rollout(case, policy, k, refine_steps, device, False)
        gm = evaluator.evaluate(greedy)
        lm = evaluator.evaluate(learned)
        if existing_loss_weight:
            p0_joint = _physical_state(evaluator, existing, return_joint=True)[1]
            greedy_loss = _existing_loss(evaluator, p0_joint, greedy)
            learned_loss = _existing_loss(evaluator, p0_joint, learned)
        else:
            greedy_loss = learned_loss = 0.
        greedy_protected = evaluator.planning_score(greedy)-existing_loss_weight*greedy_loss
        learned_protected = evaluator.planning_score(learned)-existing_loss_weight*learned_loss
        rows.append({"region": region, "k": k,
                     "existing": [{"site_id": c.site_id,
                                   "channels": list(c.channels())} for c in existing],
                     "policy_joint_coverage": lm["joint_coverage"],
                     "greedy_joint_coverage": gm["joint_coverage"],
                     "gap_to_greedy_pp": 100*(lm["joint_coverage"]-gm["joint_coverage"]),
                     "policy_score": evaluator.planning_score(learned),
                     "greedy_score": evaluator.planning_score(greedy),
                     "gap_to_greedy_score_pp": 100*(evaluator.planning_score(learned)-
                                                     evaluator.planning_score(greedy)),
                     "policy_existing_loss_pp": 100*learned_loss,
                     "greedy_existing_loss_pp": 100*greedy_loss,
                     "gap_to_greedy_protected_score_pp": 100*(learned_protected-greedy_protected)})
    return {"update": update, "cases": rows,
            "mean_gap_to_greedy_pp": float(np.mean([r["gap_to_greedy_pp"] for r in rows])),
            "mean_gap_to_greedy_score_pp": float(np.mean(
                [r["gap_to_greedy_score_pp"] for r in rows])),
            "mean_gap_to_greedy_protected_score_pp": float(np.mean(
                [r["gap_to_greedy_protected_score_pp"] for r in rows])),
            "mean_policy_joint_coverage": float(np.mean([r["policy_joint_coverage"] for r in rows])),
            "mean_greedy_joint_coverage": float(np.mean([r["greedy_joint_coverage"] for r in rows]))}


def randomize_training_case(case, rng, k, p0_min=2, p0_max=6, attempts=64):
    """Draw legal P0 only from this training region's independent site maps."""
    region, evaluator, _, _, bank = case
    sites = list(bank.sites)
    for _ in range(attempts):
        n = int(rng.integers(p0_min, p0_max+1))
        chosen = []
        for index in rng.permutation(len(sites)):
            site = sites[int(index)]
            if evaluator.valid_plan([Choice(s, 0) for s in chosen+[site]]):
                chosen.append(site)
            if len(chosen) == n+k:
                break
        if len(chosen) < n+k:
            continue
        existing = [Choice(s, PERMUTATIONS[int(rng.integers(6))]) for s in chosen[:n]]
        candidates = sorted(set(sites)-set(chosen[:n]))
        if viable_actions(evaluator, existing, candidates, [], k).any():
            return region, evaluator, existing, candidates, bank
    raise ValueError(f"Could not draw legal random P0 for {region}, K={k}")


def expand_train_manifest(manifest, frozen_regions, data_root, map_source="sionna"):
    """Use every prepared region in the frozen train split; never include val/test."""
    expanded = dict(manifest)
    current = {entry["region"]: entry for entry in manifest["train"]}
    forbidden = set(frozen_regions["val"]) | set(frozen_regions["test"])
    rows = []
    for region in frozen_regions["train"]:
        if region in forbidden:
            raise ValueError(f"Frozen split overlaps at {region}")
        directory = data_root/region
        scene = directory/"scene_manifest.json"
        assets = [directory/"buildings.obj", directory/"ground.obj",
                  directory/"building_height_m.npy"]
        if not scene.is_file():
            continue
        if map_source == "sionna" and not all(path.is_file() for path in assets):
            continue
        sites = json.loads(scene.read_text(encoding="utf-8"))["sites"]
        if len(sites) < 9:
            continue
        if map_source == "npz" and len(list((directory/"rss").glob("*.npz"))) < 9:
            continue
        if region in current:
            rows.append(current[region])
        else:
            site = next((s for s in sites if s["type"] == "roadside"), sites[0])
            rows.append({"region": region,
                         "existing": [{"site_id": site["site_id"], "channel": [0, 1, 2]}]})
    if not rows:
        raise ValueError("No prepared regions in the frozen train split")
    expanded["train"] = rows
    return expanded


def prepare_frozen_train_scenes(frozen_regions, data_root, dataset_code):
    """Build assets and expand short candidate lists only in frozen train regions."""
    report = {"prepared": [], "expanded_sites": [], "failed": []}
    script = Path(dataset_code)/"prepare_scene.py"
    for region in frozen_regions["train"]:
        directory = data_root/region
        scene = directory/"scene_manifest.json"
        assets = [directory/"buildings.obj", directory/"ground.obj",
                  directory/"building_height_m.npy"]
        site_count = (len(json.loads(scene.read_text(encoding="utf-8"))["sites"])
                      if scene.is_file() else 0)
        if scene.is_file() and all(path.is_file() for path in assets) and site_count >= 48:
            continue
        if not all((directory/name).is_file() for name in
                   ("metadata.json", "buildings.geojson", "roads.geojson")):
            report["failed"].append({"region": region, "reason": "Missing source geometry"})
            continue
        command = [sys.executable, str(script), str(directory),
                   "--max-sites-per-type", "24", "--min-site-spacing-m", "100",
                   "--distribution-cells", "6"]
        if scene.is_file():
            command.append("--expand-sites")
        try:
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            report["prepared"].append(region)
            new_count = len(json.loads(scene.read_text(encoding="utf-8"))["sites"])
            if new_count > site_count:
                report["expanded_sites"].append({"region": region,
                                                  "before": site_count, "after": new_count})
            print(f"Prepared training scene: {region} sites={site_count}->{new_count}",
                  flush=True)
        except subprocess.CalledProcessError as error:
            report["failed"].append({"region": region, "reason": str(error)})
            print(f"SKIP training scene {region}: {error}", flush=True)
    return report


def train(cases, updates, episodes_per_update, epochs, k_min, k_max, turns,
          device, seed=42, gamma=.99, lam=.95, entropy=.02,
          monitor_cases=None, monitor_budgets=None, monitor_every=1,
          randomize_p0=False, p0_min=2, p0_max=6,
          best_checkpoint_path=None, checkpoint_info=None,
          existing_loss_weight=0., best_monitor_metric="joint"):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    policy = SharedAgentMAPPO(cases[0][-1].bins).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    history = []
    monitor_history = []
    baseline_cache = {}
    best_gap = float("-inf")
    best_update = None
    for update in range(updates):
        episodes = []
        for _ in range(episodes_per_update):
            case = cases[int(rng.integers(len(cases)))]
            k = int(rng.integers(k_min, k_max+1))
            if randomize_p0:
                try:
                    case = randomize_training_case(case, rng, k, p0_min, p0_max)
                except ValueError:
                    continue
            if len(case[3]) < k or not viable_actions(case[1], case[2], case[3], [], k).any():
                continue
            _, records = _rollout(case, policy, k, turns, device, True,
                                  existing_loss_weight=existing_loss_weight)
            adv, ret = _returns(records, gamma, lam)
            episodes.append((records, adv, ret))
        if not episodes:
            raise ValueError("No feasible training episodes")
        all_returns = torch.cat([x[2] for x in episodes])
        policy.value_norm.update(all_returns)
        all_adv = torch.cat([x[1] for x in episodes])
        mean, std = all_adv.mean(), all_adv.std(unbiased=False).clamp_min(1e-6)
        annealed_entropy = entropy*(1-update/max(1, updates-1))+.001*(update/max(1, updates-1))
        for _ in range(epochs):
            losses = []
            for records, advantages, returns in episodes:
                for record, advantage, target in zip(records, advantages, returns):
                    new_lp, value, ent = _replay(policy, record)
                    ratio = (new_lp-record["old_logp"]).exp()
                    a = (advantage-mean)/std
                    actor = -torch.minimum(ratio*a, ratio.clamp(.8, 1.2)*a)
                    critic = .5*(policy.value_norm.normalize(value)-
                                 policy.value_norm.normalize(target)).square()
                    losses.append(actor+critic-annealed_entropy*ent)
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
        avg = float(np.mean([sum(r["reward"] for r in ep[0]) for ep in episodes]))
        history.append(avg)
        monitored = bool(monitor_cases) and (
            (update+1) % monitor_every == 0
            or (best_checkpoint_path is not None and update+1 == updates))
        if monitored:
            snapshot = monitor_greedy(policy, monitor_cases, monitor_budgets,
                                      turns, device, baseline_cache, update+1,
                                      existing_loss_weight)
            monitor_history.append(snapshot)
            gap_key = ("mean_gap_to_greedy_protected_score_pp"
                       if best_monitor_metric == "protected" else "mean_gap_to_greedy_pp")
            gap = snapshot[gap_key]
            if best_checkpoint_path is not None and gap > best_gap + 1e-9:
                best_gap, best_update = gap, update + 1
                torch.save({**checkpoint_info, "state_dict": policy.state_dict(),
                            "best_monitor_update": best_update,
                            "best_monitor_gap_pp": best_gap}, best_checkpoint_path)
            print(f"joint MAPPO update {update+1}/{updates}: reward={avg:.4f} "
                  f"val_joint={100*snapshot['mean_policy_joint_coverage']:.3f}% "
                  f"greedy_joint={100*snapshot['mean_greedy_joint_coverage']:.3f}% "
                  f"joint_gap={snapshot['mean_gap_to_greedy_pp']:+.3f}pp "
                  f"score_gap={snapshot['mean_gap_to_greedy_score_pp']:+.3f}pp "
                  f"protected_gap={snapshot['mean_gap_to_greedy_protected_score_pp']:+.3f}pp "
                  f"cases={len(snapshot['cases'])}", flush=True)
        elif (update+1) % max(1, updates//10) == 0:
            print(f"joint MAPPO update {update+1}/{updates}: reward={avg:.4f} "
                  f"episodes={len(episodes)}", flush=True)
    policy.monitor_history = monitor_history
    policy.best_monitor_update = best_update
    policy.best_monitor_gap_pp = best_gap if best_update is not None else None
    return policy, history


def _case(region, evaluator, existing, candidates, data_root, dataset_code,
          samples, bins, rt_config):
    bank = RotatedMapBank(evaluator.maps, sorted(evaluator.maps),
                          data_root/region, dataset_code, samples, bins, rt_config)
    info = {bank.variant(s, a): dict(evaluator.site_info[s])
            for s in bank.sites for a in range(bins)}
    augmented = CoverageEvaluator(bank, evaluator.geometry, evaluator.config, 3, info)
    return region, augmented, existing, candidates, bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="sionna")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--azimuth-bins", type=int, choices=(1, 3), default=3)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--refine-steps", type=int, default=5)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--ppo-epochs", type=int, default=5)
    parser.add_argument("--fixed-p0", action="store_true",
                        help="Disable random existing-site networks in train episodes")
    parser.add_argument("--p0-min", type=int, default=2)
    parser.add_argument("--p0-max", type=int, default=6)
    parser.add_argument("--eval-p0-counts", type=int, nargs="+", default=None,
                        help="Evaluate fixed random existing networks of these sizes")
    parser.add_argument("--eval-p0-seeds", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=2027)
    parser.add_argument("--no-expand-train", action="store_true",
                        help="Keep manifest train subset instead of all prepared frozen train regions")
    parser.add_argument("--no-prepare-train-scenes", action="store_true",
                        help="Skip building scene assets for missing frozen train regions")
    parser.add_argument("--monitor-every", type=int, default=1,
                        help="Compare to cached greedy after every N updates")
    parser.add_argument("--monitor-max-cases", type=int, default=1,
                        help="Fixed validation (region,K) cases; 0 means all feasible cases")
    parser.add_argument("--monitor-selection", choices=("first", "spread"), default="first")
    parser.add_argument("--select-best-monitor", action="store_true",
                        help="Save and evaluate checkpoint with best mean validation gap to greedy")
    parser.add_argument("--best-monitor-metric", choices=("joint", "protected"),
                        default="joint")
    parser.add_argument("--existing-loss-weight", type=float, default=0.,
                        help="Penalty weight for P0 cells lost in the final network")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/joint_rt_mappo.json"))
    args = parser.parse_args()
    if (not 2 <= args.k_min <= args.k_max <= 7
            or args.refine_steps < 1 or args.updates < 1 or args.episodes_per_update < 1
            or args.monitor_every < 1 or args.monitor_max_cases < 0
            or not 1 <= args.p0_min <= args.p0_max or args.eval_p0_seeds < 1
            or args.existing_loss_weight < 0
            or (args.eval_p0_counts is not None and
                any(n < 1 for n in args.eval_p0_counts))):
        parser.error("Invalid MAPPO configuration")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("Sionna requires --dataset-code")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    start = time.perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split = manifest.get("radio_map_split")
    preparation_report = {"prepared": [], "failed": []}
    if split:
        from site_planning.build_v4_radiomap_manifest import validate_v4_split_manifest
        split_path = Path(split["path"])
        if not split_path.is_file():
            split_path = args.manifest.parent / split_path.name
        raw = split_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != split["sha256"]:
            raise ValueError("RadioMap split checksum mismatch")
        frozen_regions = json.loads(raw)["regions"]
        validate_v4_split_manifest(manifest, frozen_regions)
        if split.get("evaluation_group") != "val":
            raise ValueError("Evaluation must use RadioMap val regions")
        if not args.no_expand_train:
            if args.map_source == "sionna" and not args.no_prepare_train_scenes:
                preparation_report = prepare_frozen_train_scenes(
                    frozen_regions, args.data_root, args.dataset_code)
            manifest = expand_train_manifest(manifest, frozen_regions, args.data_root,
                                             args.map_source)
            validate_v4_split_manifest(manifest, frozen_regions)
        print(f"Training regions: manifest={len(json.loads(args.manifest.read_text(encoding='utf-8'))['train'])} "
              f"frozen={len(frozen_regions['train'])} active={len(manifest['train'])} "
              f"expand={not args.no_expand_train} "
              f"prepare={args.map_source == 'sionna' and not args.no_prepare_train_scenes}",
              flush=True)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings["evaluation"]),
                         3, map_source=args.map_source, dataset_code=args.dataset_code,
                         rt_config=args.rt_config, rt_samples_per_tx=args.rt_samples_per_tx)
    cases = {group: [_case(region, e, x, c, args.data_root,
                           args.dataset_code if args.map_source == "sionna" else None,
                           args.rt_samples_per_tx, args.azimuth_bins, args.rt_config)
                     for region, e, x, c, _ in groups[group]] for group in ("train", "test")}
    eval_cases = []
    if args.eval_p0_counts is None:
        eval_cases = [(case, None, None) for case in cases["test"]]
    else:
        eval_rng = np.random.default_rng(args.eval_seed)
        for case in cases["test"]:
            for count in args.eval_p0_counts:
                for draw in range(args.eval_p0_seeds):
                    fixed_case = randomize_training_case(
                        case, eval_rng, args.k_max, count, count)
                    eval_cases.append((fixed_case, count, draw))
    monitor_pairs = [(case, k) for case, _, _ in eval_cases
                     for k in range(args.k_max, args.k_min-1, -1)
                     if len(case[3]) >= k and viable_actions(
                         case[1], case[2], case[3], [], k).any()]
    if not monitor_pairs:
        raise ValueError("No feasible validation case for greedy monitoring")
    if args.monitor_max_cases:
        if args.monitor_selection == "spread":
            indices = np.linspace(0, len(monitor_pairs)-1,
                                  min(args.monitor_max_cases, len(monitor_pairs)),
                                  dtype=int)
            monitor_pairs = [monitor_pairs[int(i)] for i in indices]
        else:
            monitor_pairs = monitor_pairs[:args.monitor_max_cases]
    load_time = time.perf_counter()-start
    t0 = time.perf_counter()
    best_monitor_update = None
    best_monitor_gap_pp = None
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if saved["architecture_version"] != "joint_rt_mappo_v3" or saved["azimuth_bins"] != args.azimuth_bins:
            raise ValueError("Incompatible checkpoint")
        if (saved.get("train_regions") != [x["region"] for x in manifest["train"]]
                or saved.get("radio_map_split_sha256") != (split["sha256"] if split else None)):
            raise ValueError("Checkpoint training regions or RadioMap split differ")
        if saved.get("evaluation_config", settings["evaluation"]) != settings["evaluation"]:
            raise ValueError("Checkpoint evaluation configuration differs")
        if saved.get("existing_loss_weight", 0.) != args.existing_loss_weight:
            raise ValueError("Checkpoint existing-loss weight differs")
        policy = SharedAgentMAPPO(args.azimuth_bins).to(args.device)
        policy.load_state_dict(saved["state_dict"])
        best_monitor_update = saved.get("best_monitor_update")
        best_monitor_gap_pp = saved.get("best_monitor_gap_pp")
        history = []
        monitor_history = []
    else:
        checkpoint_info = {"architecture_version": "joint_rt_mappo_v3",
                           "azimuth_bins": args.azimuth_bins,
                           "evaluation_config": settings["evaluation"],
                           "existing_loss_weight": args.existing_loss_weight,
                           "train_regions": [x["region"] for x in manifest["train"]],
                           "radio_map_split_sha256": split["sha256"] if split else None}
        if args.select_best_monitor:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        policy, history = train(cases["train"], args.updates, args.episodes_per_update,
                                args.ppo_epochs, args.k_min, args.k_max,
                                args.refine_steps, args.device, args.seed,
                                monitor_cases=[x[0] for x in monitor_pairs],
                                monitor_budgets=[x[1] for x in monitor_pairs],
                                monitor_every=args.monitor_every,
                                randomize_p0=not args.fixed_p0,
                                p0_min=args.p0_min, p0_max=args.p0_max,
                                best_checkpoint_path=(args.output.with_suffix(".best.pt")
                                                      if args.select_best_monitor else None),
                                checkpoint_info=checkpoint_info,
                                existing_loss_weight=args.existing_loss_weight,
                                best_monitor_metric=args.best_monitor_metric)
        monitor_history = policy.monitor_history
        best_monitor_update = policy.best_monitor_update
        best_monitor_gap_pp = policy.best_monitor_gap_pp
        if args.select_best_monitor:
            torch.save({**checkpoint_info, "state_dict": policy.state_dict(),
                        "final_update": args.updates},
                       args.output.with_suffix(".last.pt"))
            best_saved = torch.load(args.output.with_suffix(".best.pt"),
                                    map_location=args.device, weights_only=True)
            policy.load_state_dict(best_saved["state_dict"])
            print(f"Selected best checkpoint update={best_monitor_update} "
                  f"mean_gap={best_monitor_gap_pp:+.3f}pp", flush=True)
    train_time = time.perf_counter()-t0 if not args.checkpoint else 0.
    policy.eval()
    rows = []
    t1 = time.perf_counter()
    for case, p0_count, p0_draw in eval_cases:
        region, evaluator, existing, candidates, bank = case
        p0_joint = (_physical_state(evaluator, existing, return_joint=True)[1]
                    if args.existing_loss_weight else None)
        for k in range(args.k_min, args.k_max+1):
            if len(candidates) < k or not viable_actions(evaluator, existing, candidates, [], k).any():
                rows.append({"region": region, "k": k, "skipped": "No legal K-site set"})
                continue
            with torch.no_grad():
                plan, _ = _rollout(case, policy, k, args.refine_steps, args.device, False)
            row = {"region": region, "k": k, "metrics": evaluator.evaluate(plan),
                         "score": evaluator.planning_score(plan),
                         "added": [{"site_id": bank.ids[c.site_id][0],
                                    "azimuth_deg": 120*bank.ids[c.site_id][1],
                                    "channels": list(c.channels())} for c in plan[len(existing):]],
                         "valid": evaluator.valid_plan(plan)}
            policy_loss = (_existing_loss(evaluator, p0_joint, plan)
                           if p0_joint is not None else 0.)
            row["existing_loss_pp"] = 100*policy_loss
            row["protected_score"] = row["score"]-args.existing_loss_weight*policy_loss
            if p0_count is not None:
                greedy = greedy_plan(case, k, args.refine_steps)
                greedy_metrics = evaluator.evaluate(greedy)
                greedy_loss = (_existing_loss(evaluator, p0_joint, greedy)
                               if p0_joint is not None else 0.)
                row.update({"p0_count": p0_count, "p0_draw": p0_draw,
                            "existing": [{"site_id": c.site_id,
                                          "channels": list(c.channels())} for c in existing],
                            "greedy_metrics": greedy_metrics,
                            "greedy_score": evaluator.planning_score(greedy),
                            "greedy_existing_loss_pp": 100*greedy_loss,
                            "greedy_protected_score": (evaluator.planning_score(greedy)
                                                       -args.existing_loss_weight*greedy_loss),
                            "gap_to_greedy_pp": 100*(row["metrics"]["joint_coverage"] -
                                                     greedy_metrics["joint_coverage"]),
                            "greedy_added": [{"site_id": bank.ids[c.site_id][0],
                                              "azimuth_deg": 120*bank.ids[c.site_id][1],
                                              "channels": list(c.channels())}
                                             for c in greedy[len(existing):]]})
                row["gap_to_greedy_protected_score_pp"] = 100*(
                    row["protected_score"]-row["greedy_protected_score"])
            rows.append(row)
            print(f"{region} P0={p0_count} draw={p0_draw} K={k} "
                  f"joint={100*row['metrics']['joint_coverage']:.3f}% "
                  + (f"greedy={100*row['greedy_metrics']['joint_coverage']:.3f}% "
                     f"gap={row['gap_to_greedy_pp']:+.3f}pp" if p0_count is not None else "complete"),
                  flush=True)
    result = {"architecture_version": "joint_rt_mappo_v3",
              "evaluation_config": settings["evaluation"],
              "reward_config": {"step_weight": 10.0,
                                "terminal_weight": 10.0,
                                "terminal_reference": "initial_network_score",
                                "existing_loss_weight": args.existing_loss_weight,
                                "existing_loss_reference": "P0_joint_mask",
                                "switch_weight": 0.01},
              "map_source": args.map_source, "azimuth_bins": args.azimuth_bins,
              "refine_steps": args.refine_steps, "seed": args.seed,
              "evaluation_split": "val" if split else "test",
              "radio_map_split_sha256": split["sha256"] if split else None,
              "train_regions": [x["region"] for x in manifest["train"]],
              "train_expansion": {"manifest_count": len(json.loads(
                  args.manifest.read_text(encoding="utf-8"))["train"]),
                  "frozen_train_count": len(frozen_regions["train"]) if split else None,
                  "active_count": len(manifest["train"]),
                  "enabled": bool(split and not args.no_expand_train),
                  "scene_preparation_enabled": bool(split and args.map_source == "sionna"
                                                    and not args.no_prepare_train_scenes)},
              "training_scene_preparation": preparation_report,
              "randomize_p0": not args.fixed_p0,
              "p0_range": [args.p0_min, args.p0_max] if not args.fixed_p0 else None,
              "eval_p0_counts": args.eval_p0_counts,
              "eval_p0_seeds": args.eval_p0_seeds if args.eval_p0_counts else None,
              "eval_seed": args.eval_seed if args.eval_p0_counts else None,
              "test_regions": [x["region"] for x in manifest["test"]],
              "training_reward_last_10": float(np.mean(history[-10:])) if history else None,
              "greedy_monitor_config": {"every_updates": args.monitor_every,
                                        "selection": args.monitor_selection,
                                        "cases": [{"region": case[0], "k": k,
                                                   "existing": [c.site_id for c in case[2]]}
                                                  for case, k in monitor_pairs]},
              "greedy_monitor_history": monitor_history,
              "best_monitor_update": best_monitor_update,
              "best_monitor_gap_pp": best_monitor_gap_pp,
              "best_monitor_metric": args.best_monitor_metric,
              "selected_checkpoint": ("best_monitor" if args.select_best_monitor and not args.checkpoint
                                      else "provided" if args.checkpoint else "final_update"),
              "sector_cycles_loaded": {case[0]: case[-1].loaded for group in cases.values() for case in group},
              "runtime_seconds": {"load": load_time, "train": train_time,
                                  "evaluation": time.perf_counter()-t1}, "rows": rows}
    if args.eval_p0_counts is not None:
        compared = [row for row in rows if "greedy_metrics" in row]
        result["comparison_summary"] = {
            "count": len(compared),
            "mean_mappo_joint_coverage": float(np.mean(
                [r["metrics"]["joint_coverage"] for r in compared])),
            "mean_greedy_joint_coverage": float(np.mean(
                [r["greedy_metrics"]["joint_coverage"] for r in compared])),
            "mean_gap_to_greedy_pp": float(np.mean(
                [r["gap_to_greedy_pp"] for r in compared])),
            "mean_gap_to_greedy_protected_score_pp": float(np.mean(
                [r["gap_to_greedy_protected_score_pp"] for r in compared])),
            "mappo_wins": sum(r["gap_to_greedy_pp"] > 1e-8 for r in compared),
            "ties": sum(abs(r["gap_to_greedy_pp"]) <= 1e-8 for r in compared),
            "mappo_losses": sum(r["gap_to_greedy_pp"] < -1e-8 for r in compared),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if not args.checkpoint:
        torch.save({"architecture_version": "joint_rt_mappo_v3", "azimuth_bins": args.azimuth_bins,
                    "evaluation_config": settings["evaluation"],
                    "existing_loss_weight": args.existing_loss_weight,
                    "train_regions": result["train_regions"],
                    "radio_map_split_sha256": result["radio_map_split_sha256"],
                    "best_monitor_update": best_monitor_update,
                    "best_monitor_gap_pp": best_monitor_gap_pp,
                    "state_dict": policy.state_dict()}, args.output.with_suffix(".pt"))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
