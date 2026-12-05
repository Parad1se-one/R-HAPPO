import random
import unittest
from rhappo.studies.mainmap.count_mask import masks_for_order, propagation_from_masks, sha


class MaskTests(unittest.TestCase):
    def test_subset_count_roots(self):
        ancestors = [(),(0,),(0,),()]
        for arm in ('full','semantic','random'):
            m = masks_for_order([3,0,2,1],ancestors,arm=arm,mask_seed=7,sweep=0)
            self.assertEqual(m[3],())
            self.assertTrue(set(m[1]).issubset({3,0,2}))
            if arm != 'full':
                self.assertEqual(m[0],())
                self.assertEqual([len(m[i]) for i in range(4)],[0,1,1,0])

    def test_chain_equals_full(self):
        anc=[(),(0,),(0,1),(0,1,2)]
        results=[masks_for_order([0,1,2,3],anc,arm=a,mask_seed=1,sweep=0) for a in ('full','semantic','random')]
        self.assertEqual(results[0],results[1]); self.assertEqual(results[1],results[2])

    def test_rng_isolation_and_resume(self):
        before=random.getstate()
        args=dict(order=[0,1,2,3],ancestors=[(),(0,),(0,),(0,)],arm='random',mask_seed=12,sweep=99)
        x=masks_for_order(**args)
        for t in range(100):
            masks_for_order(**dict(args,sweep=t))
        self.assertEqual(x,masks_for_order(**args))
        self.assertEqual(before,random.getstate())

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            masks_for_order([1,0],[(),(0,)],arm='random',mask_seed=1,sweep=0)

    def test_propagation_factor(self):
        m={0:(),1:(0,),2:(0,),3:(1,2)}
        targets=propagation_from_masks(m)
        f={i:1.0 for i in m}
        ratios=[.8,1.3,.7,1.1]
        for j in range(4):
            expected=1
            for k in m[j]: expected*=ratios[k]
            self.assertAlmostEqual(f[j],expected)
            for i in targets[j]: f[i]*=ratios[j]

    def test_uniform_singleton(self):
        counts={0:0,1:0,2:0}
        for sweep in range(6000):
            m=masks_for_order([0,1,2,3],[(),(),(),(0,)],arm='random',mask_seed=1,sweep=sweep)
            counts[m[3][0]]+=1
        self.assertTrue(all(1800<c<2200 for c in counts.values()),counts)

    def test_canonical_hash(self):
        self.assertEqual(sha({'a':1,'b':2}),sha({'b':2,'a':1}))


if __name__=='__main__': unittest.main()
