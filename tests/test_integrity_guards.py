"""Integrity guards stay active with optimized Python."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('optimized', [False, True])
def test_wrong_source_hash_rejected(tmp_path, optimized):
    (tmp_path/'provenance').mkdir()
    (tmp_path/'bad.txt').write_text('tampered')
    (tmp_path/'provenance/sources.json').write_text(json.dumps(
        {'files': [{'path': 'bad.txt', 'sha256': '0'*64}], 'source_kernels': []}))
    script = ('from pathlib import Path; import rhappo.studies.verify as v; '
        f'v.ROOT=Path({str(tmp_path)!r}); v.verify()')
    process = subprocess.run([sys.executable, *(['-O'] if optimized else []), '-c', script],
        cwd=ROOT, capture_output=True, text=True)
    assert process.returncode != 0 and 'Evidence integrity check failed' in process.stderr


@pytest.mark.parametrize('optimized', [False, True])
def test_wrong_download_hash_rejected(tmp_path, optimized):
    path = tmp_path/'source'; path.write_text('tampered')
    script = ('import runpy; from pathlib import Path; '
        f's=runpy.run_path({str(ROOT/"scripts/setup_football.py")!r}); '
        f's["verify_sha256"](Path({str(path)!r}), "'+'0'*64+'")')
    process = subprocess.run([sys.executable, *(['-O'] if optimized else []), '-c', script],
        cwd=ROOT, capture_output=True, text=True)
    assert process.returncode != 0 and 'Pinned source SHA-256 mismatch' in process.stderr


def test_environment_plan_exposes_both_ids():
    from rhappo.registry import plan
    for experiment, requested, effective in [('ant', 'Ant-v2', 'Ant-v5'),
        ('walker2d', 'Walker2d-v2', 'Walker2d-v5'),
        ('halfcheetah', 'HalfCheetah-v2', 'HalfCheetah-v5')]:
        payload = plan(experiment, 'rhappo', 1)
        assert payload['experiment']['environment_identity']['requested_scenario'] == requested
        assert payload['configuration']['env_args']['gymnasium_scenario'] == effective
