"""Fetch pinned GRF_MARL source and apply the recorded R-HAPPO overlay.

No system packages or Python dependencies are installed by this script.
Existing runtime directories are preserved. Simulator setup follows upstream.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def verify_sha256(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Pinned source SHA-256 mismatch: {path}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Explicitly fetch the dependency into a new directory')
    parser.add_argument('--destination',type=Path,default=ROOT/'external/GRF_MARL-main')
    args=parser.parse_args()
    receipt=json.loads((ROOT/'provenance/football_runtime.json').read_text())
    target=args.destination.expanduser().resolve()
    if not args.download:
        print(json.dumps({'repository':receipt['repository'],'commit':receipt['commit'],'destination':str(target),
                          'overlay_files':[r['path']for r in receipt['overlays']]},indent=2));return
    if target.exists():raise FileExistsError(f'Existing runtime preserved: {target}')
    with tempfile.TemporaryDirectory(prefix='rhappo-grf-')as staging:
        clone=Path(staging)/'upstream'
        subprocess.run(['git','clone','--filter=blob:none','--depth','1','--no-checkout','-c','core.autocrlf=false',receipt['repository'],str(clone)],check=True)
        subprocess.run(['git','-C',str(clone),'fetch','--depth','1','origin',receipt['commit']],check=True)
        subprocess.run(['git','-C',str(clone),'sparse-checkout','set','--no-cone',
            '/light_malib/','/expr_configs/','/setup.py','/requirements.txt','/LICENSE.md','/README.md','!/light_malib/trained_models/'],check=True)
        subprocess.run(['git','-C',str(clone),'checkout','--detach',receipt['commit']],check=True)
        for row in receipt['base_files']:
            path=clone/row['path']
            verify_sha256(path, row['sha256'])
        for row in receipt.get('runtime_assets',[]):
            data=subprocess.check_output(['git','-C',str(clone),'show',receipt['commit']+':'+row['path']])
            blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if len(data) != row['bytes'] or blob != row['git_blob']:
                raise ValueError(f'Pinned asset identity mismatch: {row["path"]}')
            asset=clone/row['path'];asset.parent.mkdir(parents=True,exist_ok=True);asset.write_bytes(data)
        for row in receipt['overlays']:
            source=ROOT/'external/GRF_MARL_overlay'/row['path']
            verify_sha256(source, row['sha256'])
            shutil.copyfile(source,clone/row['path'])
        (clone/'RHAPPO_OVERLAY.json').write_text(json.dumps(receipt,indent=2)+'\n')
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(clone),target)
    print(f'Prepared pinned GRF_MARL runtime: {target}')


if __name__=='__main__':main()
