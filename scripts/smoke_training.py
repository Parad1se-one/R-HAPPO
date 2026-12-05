"""Validate both learned-factored training paths with two CPU PPO updates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhappo.cli import execute
from rhappo.registry import plan


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for method in ['happo','rhappo']:
        payload=plan('factored_tree',method,0)
        payload['experiment'].update(budget=4000,profile='installation_smoke',result_status='smoke_only')
        payload['experiment']['eval_interval_steps']=2000
        payload['configuration']['algo_args']['train']['num_env_steps']=4000
        payload['configuration']['algo_args']['train'].update(log_interval=1,eval_interval=1,save_interval=1)
        payload.pop('configuration_sha256')
        payload['configuration_sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        execute(payload,args.output_dir/method)
    print('PASS: HAPPO and R-HAPPO each completed two CPU PPO updates.')


if __name__=='__main__':main()
