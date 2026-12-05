"""Keep published probe precision bound to immutable per-source records."""
import csv
import json
import math
from statistics import median

from rhappo.registry import ROOT


def test_probe_rounding_and_sampling_errors_match_display_contract():
    with (ROOT/'data/extended/mainmap_masks/per_seed_checkpoint_diagnostics.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['scope'] == 'all_agents']
    evidence = json.loads((ROOT/'demo/evidence.json').read_text())['groups']['e1']
    rms_expected = [3.88, 6.72, 9.79]
    ess_expected = [.993, .979, .987]
    for index, stage in enumerate(evidence['stages']):
        selected = [r for r in rows if int(r['target']) == stage['step']]
        assert len(selected) == 3
        ess = median(float(r['semantic_ess_fraction']) for r in selected)
        rms = median(math.sqrt(float(r['semantic_paired_gap_covariance'])/16)
            / float(r['full_mean_gradient_norm']) * 100 for r in selected)
        assert round(ess, 3) == ess_expected[index]
        assert round(rms, 2) == rms_expected[index]
        assert math.isclose(stage['semantic_ess_fraction'], ess)
        assert math.isclose(stage['semantic_paired_rms_relative']*100, rms)


def test_conditioning_information_includes_current_action():
    guide = (ROOT/'docs/PAPER_MAP.md').read_text()
    assert 'the current action' in guide
    assert 'retained predecessor' in guide
    assert 'co-influence safe set' in guide
