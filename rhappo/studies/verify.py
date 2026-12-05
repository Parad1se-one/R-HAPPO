"""Independent reductions of archived numerical inputs for the extended paper.

No simulator, SSH, training or output overwrite. NumPy is used only to match
the original paired-bootstrap RNG. This does not reconstruct unavailable
historical checkpoints or certify benchmark graph assumptions.
"""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/extended'


def require(condition, detail):
    if not condition:
        raise ValueError(f'Evidence integrity check failed: {detail}')


def read(study, filename):
    with (DATA / study / filename).open(newline='') as f:
        return list(csv.DictReader(f))


def close(a, b, atol=2e-13):
    require(math.isfinite(float(a)) and math.isfinite(float(b)), ('finite values', a, b))
    require(math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=atol), (a, b))


def verify():
    checks = 0
    receipt = json.loads((ROOT / 'provenance/sources.json').read_text())
    for row in receipt['files'] + receipt['source_kernels']:
        require(hashlib.sha256((ROOT / row['path']).read_bytes()).hexdigest() == row['sha256'], row['path'])
        checks += 1

    e1 = 'mainmap_masks'
    endpoints = read(e1, 'paired_training_endpoints.csv')
    require([int(r['seed']) for r in endpoints] == [11, 12, 13], 'E1 seed identity')
    e1_means = {arm: statistics.fmean(float(r[arm]) for r in endpoints)
             for arm in ['full', 'semantic', 'random']}
    require([f'{e1_means[a]:.6f}' for a in e1_means] == ['0.697967', '0.737500', '0.775915'], 'E1 means')
    for r in endpoints:
        for c, a, b in [('semantic_minus_full','semantic','full'),
                        ('random_minus_full','random','full'),
                        ('semantic_minus_random','semantic','random')]:
            close(r[c], float(r[a])-float(r[b])); checks += 1
    diagnostic = read(e1, 'per_seed_checkpoint_diagnostics.csv')
    require(len(diagnostic) == 18, 'E1 diagnostic records')
    stages = {}
    for step in [1000000, 5000000, 9500000]:
        rows = [r for r in diagnostic if int(r['target']) == step and r['scope'] == 'all_agents']
        require(len(rows) == 3, 'E1 stage sources')
        for r in rows:
            for arm, cov in [('semantic','semantic_covariance_trace'),
                             ('random','random_mean_covariance_trace')]:
                close(r['full_to_'+arm+'_covariance_ratio'],
                      float(r['full_covariance_trace'])/float(r[cov])); checks += 1
        fields = ['full_to_semantic_covariance_ratio', 'full_to_random_covariance_ratio',
                  'full_ess_fraction', 'semantic_ess_fraction', 'random_ess_fraction',
                  'semantic_relative_mean_gap', 'random_relative_mean_gap']
        stages[step] = {k: statistics.median(float(r[k]) for r in rows) for k in fields}

    # Each displayed cell averages 128 per-fit norms, never a norm after
    # averaging vectors from different fitted models.
    for study in ['gap_factorial', 'gap_stress']:
        fits = read(study, 'factorial_outer_fits.csv')
        cells = read(study, 'factorial_cells.csv')
        require(len(fits) == 3072 and len(cells) == 24, study + ' factorial records')
        grouped = defaultdict(list)
        keys = ['scale', 'advantage', 'clip', 'reuse']
        for row in fits:
            grouped[tuple(row[k] for k in keys)].append(row)
            close(np.linalg.norm([float(row[f'gap_{i}']) for i in range(8)]),
                  row['observed_mean_gap_norm']); checks += 1
        for row in cells:
            selected = grouped[tuple(row[k] for k in keys)]
            require(len(selected) == 128 and len({r['fit'] for r in selected}) == 128, study + ' unique fits')
            for metric in ['conditional_gradient_gap_norm', 'observed_mean_gap_norm',
                           'full_mse', 'restricted_mse', 'true_clip_gate_fraction']:
                close(statistics.fmean(float(r[metric]) for r in selected), row[metric]); checks += 1

    e4 = 'coparent'
    e4end = read(e4, 'per_seed_endpoints.csv')
    require(len(e4end) == 90, 'E4 endpoint records')
    by = {(r['kappa'], r['seed'], r['arm']): float(r['endpoint']) for r in e4end}
    for r in read(e4, 'paired_comparisons.csv'):
        if r['metric'] != 'endpoint':
            continue
        a, b = r['contrast'].split('-minus-')
        seeds = sorted({s for k,s,arm in by if k == r['kappa']}, key=int)
        delta = np.array([by[r['kappa'],s,a]-by[r['kappa'],s,b] for s in seeds])
        close(delta.mean(), r['paired_mean_difference'])
        indices = np.random.default_rng(2026102904).integers(0,10,(20000,10))
        bounds = np.percentile(delta[indices].mean(axis=1), [2.5,97.5])
        close(bounds[0],r['ci_low']); close(bounds[1],r['ci_high']); checks += 3

    e5 = 'graph_errors'
    rows = read(e5, 'per_seed_endpoints.csv')
    require(len(rows) == 280, 'E5 endpoint records')
    by = {(r['seed'],r['arm'],r['budget']): float(r['endpoint']) for r in rows}
    seeds = [str(s) for s in range(52001,52021)]
    indices = np.random.default_rng(2026102910).integers(0,20,(20000,20))
    for r in read(e5, 'paired_results.csv'):
        if r['cohort'] != 'new20':
            continue
        delta = np.array([by[s,r['arm'],r['budget']]-by[s,'correct',r['budget']] for s in seeds])
        close(delta.mean(),r['mean_delta'])
        bounds = np.percentile(delta[indices].mean(axis=1),[2.5,97.5])
        close(bounds[0],r['ci_low']); close(bounds[1],r['ci_high']); checks += 3
    for s in seeds:
        for budget in ['200000','1000000']:
            require(by[s,'full',budget] == by[s,'add_two',budget], 'E5 identity'); checks += 1

    grf = 'football'
    curves = defaultdict(dict)
    for r in read(grf, 'win_evaluations.csv'):
        curves[r['arm'],int(r['seed'])][int(r['step'])] = float(r['win_rate'])
    endpoints = read(grf, 'corrected_endpoints.csv')
    peaks = {}
    for arm, expected in [('happo_shuffle',1.21),('rhappo_shuffle',35.49),('mappo',79.21)]:
        grid = sorted(curves[arm,1]); require(len(grid) == 48, 'GRF common checkpoints')
        for s in range(1,6):
            require(sorted(curves[arm,s]) == grid, 'GRF common grid')
            val = statistics.median(curves[arm,s][t] for t in grid[-10:])
            stored = next(r for r in endpoints if r['arm']==arm and int(r['seed'])==s and r['metric']=='win')
            close(val,stored['endpoint']); checks += 1
        means = {t: statistics.fmean(curves[arm,s][t] for s in range(1,6)) for t in grid}
        peak = max(means,key=means.get)
        require(round(means[peak]*100,2) == expected, 'GRF peak ' + arm)
        peaks[arm] = {'peak_step':peak,'peak_mean_win':means[peak]}
    return {'status':'PASS','checks':checks,'E1_means':e1_means,
            'E1_stage_medians':stages,'GRF_peaks':peaks}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
