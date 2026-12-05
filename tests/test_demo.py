"""Source-level and evidence contracts for the offline research showcase."""
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from scripts.build_demo import ROOT, build_evidence, rendered_files


def source_rows(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def test_generated_outputs_are_current():
    for path, content in rendered_files().items():
        assert (ROOT / path).read_text() == content


def test_manifest_covers_every_group_and_has_no_personal_paths():
    evidence = build_evidence()
    manifest = {row['path']: row for row in evidence['sources']}
    assert len(evidence['groups']) == 10
    for group in evidence['groups'].values():
        for path in group['sources']:
            assert path in manifest
    for path, row in manifest.items():
        assert not Path(path).is_absolute() and '..' not in Path(path).parts
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == row['sha256']
    # Historical source descriptions are preserved inside the exported raw metadata.
    assert '/Users/' not in json.dumps(evidence)


def test_graph_counts_and_first_tree_match_yaml():
    d = build_evidence()
    assert {r['name']: (r['retained'], r['depth'], r['full']) for r in d['groups']['graph']['rows']} == {
        '平衡树': (48, 3, 351), '深链': (108, 8, 351), '宽星形': (24, 1, 351)}
    assert len(d['presets']['tree']['edges']) == 8


def test_primary_raw_precision_and_populations():
    d = build_evidence()['groups']['primary']
    assert d['rows'][0]['n'] == d['rows'][1]['n'] == 10
    assert math.isclose(d['rows'][1]['iqm'] - d['rows'][0]['iqm'], .170680894308943)
    assert len(d['paired']) == 10
    assert d['paired'][0]['positive_pairs'] == 9


def test_e1_matches_independent_source_reduction():
    d = build_evidence()['groups']['e1']
    assert d['seeds'] == [11, 12, 13]
    rows = source_rows('data/extended/mainmap_masks/paired_training_endpoints.csv')
    for arm in ['full', 'semantic', 'random']:
        assert d['means'][arm] == statistics.mean(float(r[arm]) for r in rows)
    rows = source_rows('data/extended/mainmap_masks/per_seed_checkpoint_diagnostics.csv')
    for stage in d['stages']:
        selected = [r for r in rows if int(r['target']) == stage['step'] and r['scope'] == 'all_agents']
        assert len(selected) == stage['n'] == 3
        expected = statistics.median(math.sqrt(float(r['semantic_paired_gap_covariance'])/16)/float(r['full_mean_gradient_norm']) for r in selected)
        assert math.isclose(stage['semantic_paired_rms_relative'], expected)


def test_grf_peaks_are_maximum_of_mean_not_mean_of_maxima():
    d = build_evidence()['groups']['grf']
    raw = source_rows('data/extended/football/win_evaluations.csv')
    for arm in d['arms']:
        means = {step: statistics.mean(float(r['win_rate']) for r in raw if r['arm'] == arm['arm'] and int(r['step']) == step)
                 for step in {int(r['step']) for r in raw}}
        assert len(means) == 48
        assert arm['peak']['mean'] == max(means.values())
        assert len(arm['endpoints']) == 5
    assert [round(r['peak']['mean']*100, 2) for r in d['arms']] == [1.21, 35.49, 79.21]


def test_gap_scopes_and_null_covariance():
    d = build_evidence()['groups']['gap']
    for family in ['gap_factorial', 'gap_stress']:
        assert len(d[family]) == 24
        assert {r['n_outer_fits'] for r in d[family]} == {128}
        for row in d[family]:
            if row['reuse']:
                assert row['full_cov_trace'] is row['restricted_cov_trace'] is None
    assert d['scale_labels']['gap_stress']['4'] == 'RMS 0.4'


def test_controlled_tasks_both_budgets_and_all_arms():
    d = build_evidence()['groups']['structure']
    assert len(d['coparent']) == 6
    assert len(d['graph_errors']) == 12
    assert {r['budget'] for r in d['graph_errors']} == {200000, 1000000}
    assert {r['n'] for r in d['graph_errors']} == {20}
    assert d['enumeration'] == {'rows': 3968, 'graphs': 64, 'true_edge_supergraphs': 16}
    assert d['safe_full_gradient_gap'] < 1e-15


def test_html_has_unique_ids_and_self_contained_assets():
    html = (ROOT / 'demo/index.html').read_text()
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    assert not re.search(r'<(?:script|link|img)[^>]+(?:src|href)=["\']https?:', html, re.I)
    embedded = re.search(r'<script id="rhappo-evidence" type="application/json">(.*?)</script>', html, re.S)
    assert json.loads(embedded[1]) == json.loads((ROOT / 'demo/evidence.json').read_text())
    assert 'bridge.js' not in html
    assert '不表示录用状态' not in html
    assert 'forest_happo' not in (ROOT / 'demo/src/app.js').read_text()
