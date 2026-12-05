"""Transparent supplemental fixed-RMS-displacement stress, not a replacement.

The primary 0/1/4 fitted-displacement grid had zero clipping events. This
amendment, recorded before drawing its samples, checks fixed RMS logit offsets
0, .1, .4, in the fitted direction, using the identical evaluation pipeline.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from rhappo.studies.gap import gap_factorial as core


class FixedRMSGame(core.TinyGame):
    def fit_actor(self,indices,adv):
        fitted=super().fit_actor(indices,adv)
        displacement=fitted-self.old
        rms=float(np.sqrt(np.mean(displacement**2)))
        if rms<1e-12:raise ValueError('undefined fitted direction')
        return self.old+.1*displacement/rms


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    protocol=args.out.parent/'e2_fixed_rms_stress_amendment.json'
    if protocol.exists():raise FileExistsError(protocol)
    protocol.write_text(json.dumps(dict(
        status='SEALED_BEFORE_SUPPLEMENTAL_OUTCOMES',
        rationale='Primary fitted-displacement scales 1 and 4 did not activate clipping; retained intact. Supplemental diagnostic only.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        all_fitted_parameter_rms_logits={'scale_0':0,'scale_1':.1,'scale_4':.4},
        outer_fits=128,train_episodes=128,holdout_batches=16,episodes_per_batch=128,
        sample_seeds='same paired outer-fit seeds as primary to isolate intervention',
        interpretation='fixed-amplitude stress, not historical or typical training displacement',
        report='all eight cells at every amplitude; main study remains primary'),indent=2))
    # Explicit dependency substitution, reusing the exact same factorial code.
    core.TinyGame=FixedRMSGame
    core.run_study(args.out)
