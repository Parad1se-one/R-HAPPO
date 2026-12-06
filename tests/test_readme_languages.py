"""Keep the Chinese and English repository entry points aligned."""
import re
import unicodedata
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
        for author in citation['authors']:
            assert f"{author['given-names']} {author['family-names']}" in text
    assert 'AAAI 2027 Main Technical Track' in english
    assert 'AAAI-27 主会录用' in chinese
    assert 'Main Technical Track' not in chinese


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


def test_chinese_bold_delimiters_have_valid_punctuation_boundaries():
    chinese = documents()[1]
    for match in re.finditer(r'\*\*([^\n]+?)\*\*', chinese):
        if match.end() == len(chinese):
            continue
        previous = match.group(1)[-1]
        following = chinese[match.end()]
        assert not (unicodedata.category(previous).startswith('P')
            and unicodedata.category(following).startswith('L')), match.group(0)


def test_chinese_authors_and_correspondence_are_separate_paragraphs():
    chinese = documents()[1]
    assert '\n\n作者：' in chinese
    assert '\n\n共同通讯作者：' in chinese
