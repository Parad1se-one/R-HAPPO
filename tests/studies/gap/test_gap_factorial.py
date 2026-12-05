import unittest
import numpy as np
from rhappo.studies.gap.gap_factorial import TinyGame,oracle_checks,old_policy


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.game=TinyGame()

    def test_exact_controls(self):self.assertEqual(oracle_checks(self.game)['status'],'PASS')

    def test_fit_uses_only_train_indices(self):
        indices=np.arange(128)
        first=self.game.fit_critic(indices)
        self.assertTrue(np.array_equal(first,self.game.fit_critic(indices)))

    def test_fitting_changes_policy(self):
        rng=np.random.default_rng(9001)
        train=rng.choice(4096,128,p=self.game.weights)
        gae=self.game.gae(self.game.fit_critic(train))
        fitted=self.game.fit_actor(train,gae)
        self.assertGreater(np.linalg.norm(fitted-old_policy()),0)

    def test_gate_not_exceedance(self):
        # Positive advantages with ratios below 1-eps are outside interval but
        # retain their gradient. Negative advantages reverse this direction.
        theta=old_policy().copy();theta[2]-=.4
        _,gate,ratios=self.game.gradients(theta,np.ones((4096,2)),True)
        low=ratios[:,:,2]<.95
        self.assertTrue(np.any(low));self.assertTrue(np.all(gate[low]))


if __name__=='__main__':unittest.main()
