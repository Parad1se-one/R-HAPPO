import io
import unittest
import numpy as np
import pytest
torch = pytest.importorskip("torch", reason="Install rhappo[training] for normalizer-state tests")
from rhappo.studies.mainmap.snapshot_state import normalizer_snapshot,restore_normalizer
from rhappo.integrations.harl.bootstrap import ensure_harl_on_path
ensure_harl_on_path()
from harl.common.valuenorm import ValueNorm


class SnapshotTests(unittest.TestCase):
    def test_roundtrip_complete_without_rng_or_state_change(self):
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            norm=ValueNorm(1,device=torch.device(device))
            norm.update(np.array([[1.],[2.],[4.]],dtype=np.float32))
            cpu_rng=torch.get_rng_state().clone()
            cuda_rng=torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
            before={k:getattr(norm,k).detach().cpu().clone() for k in ('running_mean','running_mean_sq','debiasing_term')}
            state=normalizer_snapshot(norm)
            buffer=io.BytesIO();torch.save(state,buffer);buffer.seek(0)
            restored=ValueNorm(1,device=torch.device('cpu'))
            restore_normalizer(restored,torch.load(buffer,map_location='cpu',weights_only=True))
            for key,value in before.items():
                self.assertTrue(torch.equal(value,getattr(norm,key).detach().cpu()))
                self.assertTrue(torch.equal(value,getattr(restored,key)))
            self.assertTrue(torch.equal(cpu_rng,torch.get_rng_state()))
            if cuda_rng is not None:self.assertTrue(torch.equal(cuda_rng,torch.cuda.get_rng_state()))
            probe=np.array([[.3],[-.2]],dtype=np.float32)
            np.testing.assert_allclose(norm.denormalize(probe),restored.denormalize(probe),atol=1e-6)

    def test_empty_state_rejected(self):
        with self.assertRaises(ValueError):restore_normalizer(ValueNorm(1),{})


if __name__=='__main__':unittest.main()
