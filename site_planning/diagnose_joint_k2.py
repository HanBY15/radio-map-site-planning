"""Audit first-site probabilities and exact best second site for K=2 RSS PPO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from site_planning.combination_scorer import LabelStore
from site_planning.compare_coverage_features import _check_metrics, _choices, _save
from site_planning.compare_regions import _load_cases
from site_planning.core import EvaluationConfig
from site_planning.rt_rss_ppo import RSSPolicy, build_rss_case
from site_planning.dynamic_candidate_zone import coarse_evaluator, rank_second


def inspect_region(case, policies, greedy_first, store, first_limit, region,
                   proxy_cases=None):
    proxy_cases = proxy_cases or {8: case}
    if any(proxy_case.candidates != case.candidates or
           not torch.equal(proxy_case.legal, case.legal) or
           not torch.equal(proxy_case.conflicts, case.conflicts)
           for proxy_case in proxy_cases.values()):
        raise ValueError('Proxy cases must use the same candidates and legal actions')
    first_actions = {}
    audit_first = {greedy_first}
    for name, policy in policies.items():
        with torch.no_grad():
            distribution, _ = policy(case, [])
            probs = distribution.probs.cpu().numpy()
            legal = case.available([]).cpu().numpy()
            ranked = sorted(np.flatnonzero(legal), key=lambda i: (-probs[i], int(i)))
            chosen_first = ranked[0]
            second_distribution, _ = policy(case, [chosen_first])
            chosen_second = int(second_distribution.logits.argmax())
        audit_first.update(int(i) for i in ranked[:first_limit])
        audit_first.add(chosen_first)
        first_actions[name] = {
            'ranked': [{'site_id': case.candidates[i], 'probability': float(probs[i])}
                       for i in ranked],
            'chosen': [case.candidates[chosen_first], case.candidates[chosen_second]],
            'first_index': int(chosen_first), 'second_index': chosen_second,
        }
    first_rows = {}
    proxies = {stride: coarse_evaluator(proxy_case)
               for stride, proxy_case in proxy_cases.items()}
    for number, first in enumerate(sorted(audit_first)):
        legal_seconds = torch.nonzero(case.available([first])).flatten().tolist()
        if not legal_seconds:
            continue
        best_pair = None
        best_label = None
        for second in legal_seconds:
            pair = (first, second)
            label = store.evaluate(pair)
            if best_label is None or label['score'] > best_label['score']:
                best_pair, best_label = pair, label
        first_rows[first] = {'first_site': case.candidates[first],
                             'legal_seconds_evaluated': len(legal_seconds),
                             'best_second': case.candidates[best_pair[1]],
                             'best_score': best_label['score'],
                             'best_metrics': best_label['metrics']}
        first_rows[first]['dynamic_by_stride'] = {}
        for stride, proxy_case in proxy_cases.items():
            started = time.perf_counter()
            ranked_seconds = rank_second(proxy_case, first, proxies[stride])
            elapsed = time.perf_counter() - started
            ranked_indices = [second for second, _ in ranked_seconds]
            top1 = store.evaluate((first, ranked_indices[0]))
            first_rows[first]['dynamic_by_stride'][str(stride)] = {
            'ranking_s': elapsed,
            'ranked': [{'site_id': case.candidates[second], 'coarse_score': float(score)}
                       for second, score in ranked_seconds],
            'direct_site': case.candidates[ranked_indices[0]],
            'direct_score': top1['score'], 'direct_metrics': top1['metrics'],
            'best_second_rank': ranked_indices.index(best_pair[1]) + 1,
            'top_k': {str(k): {
                'oracle_second_in_shortlist': best_pair[1] in ranked_indices[:k],
                'best_site': case.candidates[max(ranked_indices[:k],
                    key=lambda second: store.evaluate((first, second))['score'])],
                'best_score': max(store.evaluate((first, second))['score']
                                  for second in ranked_indices[:k]),
                'best_sinr_coverage': max(
                    (store.evaluate((first, second)) for second in ranked_indices[:k]),
                    key=lambda label: label['score'])['metrics']['sinr_coverage'],
            } for k in (5, 10)},
            }
            print(f'{region}: first {number+1}/{len(audit_first)} '
                  f'{case.candidates[first]} stride={stride} '
                  f'best={best_label["metrics"]["sinr_coverage"]:.4f} '
                  f'proxy_top1={top1["metrics"]["sinr_coverage"]:.4f} '
                  f'best_rank={first_rows[first]["dynamic_by_stride"][str(stride)]["best_second_rank"]} '
                  f'ranking_s={elapsed:.1f} new_labels={store.new_evaluations}', flush=True)
    if not first_rows:
        raise ValueError(f'{region}: no complete legal K=2 plans')
    audit_best = max(row['best_score'] for row in first_rows.values())
    for row in first_actions.values():
        first, second = row['first_index'], row['second_index']
        direct = store.evaluate((first, second))
        first_best = first_rows[first]
        row['direct_score'] = direct['score']
        row['direct_metrics'] = direct['metrics']
        row['best_score_given_first'] = first_best['best_score']
        row['best_second_given_first'] = first_best['best_second']
        row['dynamic_by_stride'] = first_best['dynamic_by_stride']
        row['second_choice_regret'] = first_best['best_score'] - direct['score']
        row['first_choice_regret_within_audited_firsts'] = audit_best - first_best['best_score']
        del row['first_index'], row['second_index']
    resolution_summary = {}
    for stride in proxy_cases:
        rows = [first['dynamic_by_stride'][str(stride)] for first in first_rows.values()]
        resolution_summary[str(stride)] = {
            'audited_first_count': len(rows),
            'top1_mean_sinr_coverage': float(np.mean([r['direct_metrics']['sinr_coverage'] for r in rows])),
            'ranking_total_s': sum(r['ranking_s'] for r in rows),
            'top_k': {str(k): {
                'oracle_hit_count': sum(r['top_k'][str(k)]['oracle_second_in_shortlist'] for r in rows),
                'mean_best_sinr_coverage': float(np.mean([
                    r['top_k'][str(k)]['best_sinr_coverage'] for r in rows]))}
                for k in (5, 10)},
        }
    return {'region': region, 'audited_first_count': len(first_rows),
            'total_legal_first_count': int(case.available([]).sum()),
            'all_first_sites_audited': len(first_rows) == int(case.available([]).sum()),
            'first_site_best': list(first_rows.values()), 'policies': first_actions,
            'resolution_summary': resolution_summary,
            'audit_best_score': audit_best, 'new_rt_labels': store.new_evaluations,
            'note': 'First-choice regret is relative to audited first sites unless all legal first sites were audited.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', type=Path, required=True)
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--dataset-code', type=Path)
    p.add_argument('--rt-config', type=Path)
    p.add_argument('--rt-samples-per-tx', type=int, default=1000000)
    p.add_argument('--output-dir', type=Path, default=Path('outputs/site_planning/joint_k2_diagnostic'))
    p.add_argument('--first-limit', type=int, default=3,
                   help='Top first sites per policy; also include each direct and greedy first')
    p.add_argument('--all-first-sites', action='store_true', help='Exhaustive but much slower')
    p.add_argument('--proxy-strides', nargs='+', type=int, default=[8, 4],
                   help='Compare coarse RSS grid resolutions; 8=32x32, 4=64x64')
    p.add_argument('--device', default='cpu')
    p.add_argument('--torch-threads', type=int, default=4)
    args = p.parse_args()
    if (min(args.first_limit, args.rt_samples_per_tx, args.torch_threads,
            *args.proxy_strides) < 1 or len(set(args.proxy_strides)) != len(args.proxy_strides)):
        p.error('Positive first-limit, RT samples and torch threads required')
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    reference = json.loads((args.reference_dir/'budget_2'/'comparison.json').read_text(encoding='utf-8'))
    comparison = json.loads((args.results_dir/'budget_2'/'comparison.json').read_text(encoding='utf-8'))
    if reference['split'] != comparison['split'] or reference['budget'] != comparison['budget'] or reference['budget'] != 2:
        raise ValueError('Reference and policy comparison mismatch')
    variants = ('joint', 'joint_gain')
    for variant in variants:
        if f'{variant}_seed_42' not in comparison['runs']:
            raise ValueError(f'Missing {variant}_seed_42 in policy comparison')
    if reference['map_source'] == 'sionna' and args.dataset_code is None:
        p.error('--dataset-code is required for Sionna RT')
    config = reference['config']
    manifest = {group: [{'region': r['region'], 'existing': r['existing']}
                        for r in reference['regions'][group]] for group in ('train', 'test')}
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**config['evaluation']),
                         config['channel_count'], 'manifest', reference['map_source'],
                         args.dataset_code, args.rt_config, args.rt_samples_per_tx)
    output = {'settings': {'first_limit': args.first_limit, 'all_first_sites': args.all_first_sites,
                            'proxy_strides': args.proxy_strides,
                            'results_dir': str(args.results_dir)},
              'split': reference['split'], 'regions': {'train': [], 'test': []}}
    for group in ('train', 'test'):
        for index, (region, evaluator, existing, candidates, heights) in enumerate(groups[group]):
            saved = reference['regions'][group][index]
            if region != saved['region'] or candidates != saved['candidates'] or not np.array_equal(heights, saved['receiver_heights_m']):
                raise ValueError(f'{region}: candidate/grid mismatch')
            _check_metrics(evaluator.evaluate(existing), saved['baseline'], region)
            greedy = saved['methods']['greedy_two_stage']
            _check_metrics(evaluator.evaluate(existing + _choices(greedy['added'])), greedy['metrics'], region)
            scene_dir = args.data_root/region
            scene = json.loads((scene_dir/'scene_manifest.json').read_text(encoding='utf-8'))
            checkpoints = {}
            for variant in variants:
                key = f'{variant}_seed_42'
                checkpoint = torch.load(args.results_dir/'budget_2'/f'{key}.pt',
                                        map_location=device, weights_only=True)
                if (checkpoint['variant'] != variant or checkpoint['budget'] != 2 or
                        checkpoint['train_regions'] != reference['split']['train']):
                    raise ValueError(f'{key}: checkpoint metadata mismatch')
                checkpoints[variant] = checkpoint
            strides = {v['stride'] for v in checkpoints.values()}
            if len(strides) != 1:
                raise ValueError('Policy stride mismatch')
            policy_stride = strides.pop()
            case = build_rss_case(evaluator, existing, candidates, 2,
                                  extent_m=scene['extent_m'],
                                  building_height=np.load(scene_dir/'building_height_m.npy'),
                                  stride=policy_stride, device=device)
            policies = {}
            for variant, checkpoint in checkpoints.items():
                if checkpoint['height_count'] != case.valid.shape[0]:
                    raise ValueError('Receiver height mismatch')
                policy = RSSPolicy(case.valid.shape[0], variant, checkpoint['width']).to(device)
                policy.load_state_dict(checkpoint['state_dict'])
                policies[variant] = policy.eval()
            greedy_first = candidates.index(greedy['added'][0]['site_id'])
            store = LabelStore(args.output_dir/'labels'/f'{region}.json', case)
            proxy_cases = {stride: (case if stride == policy_stride else
                build_rss_case(evaluator, existing, candidates, 2,
                               extent_m=scene['extent_m'],
                               building_height=np.load(scene_dir/'building_height_m.npy'),
                               stride=stride, device=device))
                for stride in args.proxy_strides}
            result = inspect_region(case, policies, greedy_first, store,
                                    len(candidates) if args.all_first_sites else args.first_limit,
                                    region, proxy_cases)
            result['rt_greedy'] = greedy
            output['regions'][group].append(result)
            _save(args.output_dir/'diagnostic.json', output)


if __name__ == '__main__':
    main()
