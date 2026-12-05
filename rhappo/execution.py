"""Shared run receipts for serialized scientific configurations."""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class RunReceipt:
    def __init__(self, output, payload, runtime):
        self.output = output
        self.configuration = payload['configuration']
        self.record = {'status': 'running', 'experiment': payload['experiment']['id'],
            'method': payload['method'], 'seed': payload['seed'],
            'profile': payload['experiment']['profile'],
            'requested_steps': payload['experiment']['budget'], 'actual_steps': None,
            'configuration_sha256': payload['configuration_sha256'],
            'effective_configuration_sha256': digest(self.configuration),
            'started_utc': datetime.now(timezone.utc).isoformat(), 'runtime': runtime}
        packages = {}
        from . import __version__
        self.record['imported_code_version'] = __version__
        for name in ['rhappo', 'numpy', 'torch', 'gym', 'gymnasium', 'mujoco']:
            try: packages[name] = version(name)
            except PackageNotFoundError: packages[name] = None
        self.record['package_versions'] = packages

    def write(self, name, value):
        target = self.output / name
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(target)

    def __enter__(self):
        self.write('effective_configuration.json', self.configuration)
        self.write('run_state.json', self.record)
        return self

    def complete(self, steps, evidence):
        if int(steps) <= 0:
            raise ValueError('A completed training run must report positive actual steps.')
        self.record.update(status='completed', actual_steps=int(steps), step_evidence=evidence)

    def __exit__(self, kind, error, traceback):
        self.record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        if error is not None:
            self.record.update(status='interrupted' if issubclass(kind, (KeyboardInterrupt, SystemExit)) else 'failed',
                error_type=kind.__name__, error=str(error))
        elif self.record['status'] != 'completed':
            raise RuntimeError('Backend returned without a completion record.')
        self.write('run_state.json', self.record)
        if error is None:
            self.write('completion.json', self.record)
        return False
