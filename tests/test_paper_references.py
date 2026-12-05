import re
import json

from rhappo.registry import ROOT


def test_formal_inline_code_references_exist_in_the_release_index():
    labels=set(json.loads((ROOT/'provenance/paper_reference_labels.json').read_text())['labels'])
    for path in (ROOT/'rhappo').rglob('*.py'):
        for reference in re.findall(r'\b(?:eq|prop|thm|alg):[A-Za-z0-9_-]+',path.read_text()):
            assert reference in labels,(path,reference)
