"""Bilingual builds share evidence and fail on incomplete translations."""
import json
import re
from html.parser import HTMLParser

import pytest

from scripts.build_demo import ROOT, english_app, rendered_files


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden, self.text = False, []

    def handle_starttag(self, tag, attrs):
        if tag in {'script', 'style'}:
            self.hidden = True

    def handle_endtag(self, tag):
        if tag in {'script', 'style'}:
            self.hidden = False

    def handle_data(self, value):
        if not self.hidden:
            self.text.append(value)


def test_both_languages_are_generated_and_share_identical_evidence():
    files = rendered_files()
    evidence = json.loads(files['demo/evidence.json'])
    for name, lang in [('demo/index.html', 'zh-CN'), ('demo/index.en.html', 'en')]:
        html = files[name]
        assert f'<html lang="{lang}">' in html
        embedded = re.search(r'<script id="rhappo-evidence" type="application/json">(.*?)</script>', html, re.S)
        assert json.loads(embedded[1]) == evidence
        assert 'data-language="zh"' in html and 'data-language="en"' in html
        ids = re.findall(r'\bid="([^"]+)"', html)
        assert len(ids) == len(set(ids))
        assert not re.search(r'<(?:script|link|img)[^>]+(?:src|href)=["\']https?:', html, re.I)
    assert 'demo/src/en.json' in {r['path'] for r in evidence['sources']}


def test_english_static_copy_and_accessibility_attributes_are_complete():
    html = rendered_files()['demo/index.en.html']
    parser = VisibleText()
    parser.feed(html)
    for text in parser.text:
        assert not re.search(r'[\u4e00-\u9fff]', text.replace('中文', '')), text
    assert not re.search(r'(?:aria-label|title)="[^"]*[\u4e00-\u9fff]', html)
    assert 'Exact calculation' in html
    assert 'Conditions for the exact result' in html
    assert 'AAAI 2027' in html
    style = re.search(r'<style>(.*?)</style>', html, re.S)[1]
    assert not re.search(r'[\u4e00-\u9fff]', style)
    assert 'Estimator variance (exact)' in style


def test_missing_translation_is_a_build_error():
    with pytest.raises(ValueError, match='Missing English translation'):
        english_app("const label='尚未提供英文的新内容';", {'text': {}})


def test_machine_data_labels_have_english_display_names():
    catalog = json.loads((ROOT / 'demo/src/en.json').read_text())
    evidence = json.loads((ROOT / 'demo/evidence.json').read_text())
    for group in ['order', 'graph']:
        for row in evidence['groups'][group]['rows']:
            if re.search(r'[\u4e00-\u9fff]', row['name']):
                assert row['name'] in catalog['display_labels']
                assert not re.search(r'[\u4e00-\u9fff]', catalog['display_labels'][row['name']])
