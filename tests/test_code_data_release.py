"""Public release identity, privacy and code-only distribution contracts."""
import json
import re

import yaml

from rhappo import __version__
from rhappo.registry import ROOT, resolve


def test_author_identity_matches_public_readme():
    citation = yaml.safe_load((ROOT/'CITATION.cff').read_text())
    readme = (ROOT/'README.md').read_text()
    assert len(citation['authors']) == 7
    assert len({a['email'] for a in citation['authors']}) == 7
    for author in citation['authors']:
        assert f"{author['given-names']} {author['family-names']}" in readme
        assert author['affiliation'] and '@' in author['email']


def test_release_versions_agree():
    citation = yaml.safe_load((ROOT/'CITATION.cff').read_text())
    project = (ROOT/'pyproject.toml').read_text()
    version = re.search(r'^version = "([^"]+)"$', project, re.MULTILINE).group(1)
    scope = json.loads((ROOT/'provenance/release_scope.json').read_text())
    assert version == citation['version'] == __version__ == scope['version']


def test_software_licenses_and_publication_scope_are_explicit():
    readme = (ROOT/'README.md').read_text()
    assert '[MIT license](LICENSE)' in readme
    assert '[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)' in readme
    assert 'Signed copyright forms' in readme
    assert not (ROOT/'paper').exists()
    assert not (ROOT/'scripts/build_paper.py').exists()
    scope = json.loads((ROOT/'provenance/release_scope.json').read_text())
    assert scope['distribution'] == 'code_and_data'
    assert scope['manuscript_files_included'] is False


def test_signature_and_administrative_forms_are_outside_repository():
    forbidden = ('签名', 'copyrightform', 'Copyright_CC-BY_Signed', 'Visa Invitation', '酒店预定')
    for path in ROOT.rglob('*'):
        if '.git' in path.relative_to(ROOT).parts:
            continue
        assert not any(token in path.name for token in forbidden), path


def test_every_reported_continuous_task_has_explicit_settings():
    for name, task in [('ant', 'Ant-v2'), ('walker2d', 'Walker2d-v2'), ('halfcheetah', 'HalfCheetah-v2')]:
        spec = resolve(name)
        assert spec['task'] == task and spec['budget'] == 10000000
        for key in ['actor_lr', 'critic_lr', 'clip', 'gae_lambda', 'threads', 'rollout_length']:
            assert key in spec
    from rhappo.envs.ma_mujoco import get_mamujoco_task
    spec = resolve('walker2d')
    assert get_mamujoco_task(spec['task'], spec['partition']).agent_conf == '6x1'


def test_payload_excludes_manuscripts_and_private_material():
    from scripts.check_release import payload
    for path in payload(ROOT):
        assert path.suffix.lower() not in {'.pdf', '.tex', '.bib', '.sty', '.bst'}
        assert path.relative_to(ROOT).parts[0] != 'paper'
    assert 'paper/' not in (ROOT/'README.md').read_text()
