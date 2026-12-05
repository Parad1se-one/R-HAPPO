"""Keep the Chinese and English repository entry points aligned."""
import re
from pathlib import Path

import yaml

from rhappo.registry import ROOT


def documents():
    return [(ROOT/'README.md').read_text(), (ROOT/'README.zh-CN.md').read_text()]


def test_readmes_link_to_each_other_and_keep_author_identity():
    english, chinese = documents()
    assert '[简体中文](README.zh-CN.md)' in english
    assert '[English](README.md)' in chinese
    citation = yaml.safe_load((ROOT/'CITATION.cff').read_text())
    for text in [english, chinese]:
        assert 'Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization' in text
        assert 'AAAI 2027 Main Technical Track' in text
        for author in citation['authors']:
            assert f"{author['given-names']} {author['family-names']}" in text


def test_readmes_share_numeric_results_and_cli_commands():
    english, chinese = documents()
    for prefix in ['| HAPPO / R-HAPPO', '| clip-HAPPO / R-clip-HAPPO', '| A2PO / R-A2PO']:
        row_en = next(line for line in english.splitlines() if line.startswith(prefix))
        row_zh = next(line for line in chinese.splitlines() if line.startswith(prefix))
        assert row_en == row_zh
    def commands(text):
        return [line.strip() for line in text.splitlines() if line.startswith(('python ', 'node ', 'source ', '  --cuda'))]
    assert commands(english) == commands(chinese)


def test_readme_relative_links_resolve_and_scopes_match():
    for text in documents():
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if '://' not in target and not target.startswith('#'):
                assert (ROOT/target.split('#')[0]).exists(), target
        assert 'MIT' in text and 'CC BY 4.0' in text
        assert 'Gymnasium v5' in text
        assert 'paper/' not in text
