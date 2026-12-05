"""Validate the complete source payload, provenance and optional final ZIP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.pytest_cache', '__pycache__', '.venv', 'outputs', 'build', 'dist'}


def require(condition, detail):
    if not condition:
        raise ValueError(f'Release integrity failure: {detail}')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload(root):
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if not path.is_file() or SKIP.intersection(rel.parts):
            continue
        if any(part.endswith('.egg-info') for part in rel.parts):
            continue
        if path.name == '.DS_Store' or path.suffix == '.pyc':
            continue
        if rel.parts[0] != 'data' and path.suffix in {'.aux', '.log', '.out', '.blg'}:
            continue
        yield path


def check(root=ROOT, archive=None):
    manifest = {}
    for line in (root/'MANIFEST.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts, 'unsafe manifest path')
        require(name not in manifest, 'duplicate manifest entry')
        require(sha(root/name) == digest, name)
        manifest[name] = digest
    expected = {p.relative_to(root).as_posix() for p in payload(root)}
    require(expected == set(manifest) | {'MANIFEST.sha256'}, 'manifest coverage')
    scope_path = root/'provenance/release_scope.json'
    if scope_path.exists():
        scope = json.loads(scope_path.read_text())
        if scope['distribution'] == 'code_and_data':
            forbidden = [name for name in expected if Path(name).parts[0] == 'paper'
                or Path(name).suffix.lower() in {'.pdf', '.tex', '.bib', '.sty', '.bst'}]
            require(not forbidden, 'manuscript files in code-and-data release')
    source = json.loads((root/'provenance/sources.json').read_text())
    for row in source['files'] + source['source_kernels']:
        require(sha(root/row['path']) == row['sha256'], row['path'])
    with (root/'provenance/relocation.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        require(sha(root/row['path']) == row['release_sha256'], row['path'])
    if archive is not None:
        with zipfile.ZipFile(archive) as stream:
            names = [r.filename for r in stream.infolist() if not r.is_dir()]
            require(len(names) == len(set(names)), 'duplicate ZIP paths')
            require(stream.testzip() is None, 'ZIP CRC')
            require(set(names) == {'R-HAPPO/'+p for p in expected}, 'ZIP coverage')
            for name in names:
                require(stream.read(name) == (root/name[len('R-HAPPO/'):]).read_bytes(), name)
    return {'status': 'PASS', 'manifest_files': len(manifest),
        'source_files': len(source['files']), 'source_kernels': len(source['source_kernels']),
        'relocation_rows': len(rows), 'archive_checked': archive is not None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--build-archive', type=Path)
    args = parser.parse_args()
    if args.archive is not None and args.build_archive is not None:
        parser.error('Choose either --archive or --build-archive.')
    if args.build_archive is not None:
        check()
        args.build_archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.build_archive, 'x', zipfile.ZIP_DEFLATED) as archive:
            for path in payload(ROOT):
                archive.write(path, 'R-HAPPO/'+path.relative_to(ROOT).as_posix())
        args.archive = args.build_archive
    print(json.dumps(check(archive=args.archive), indent=2))
