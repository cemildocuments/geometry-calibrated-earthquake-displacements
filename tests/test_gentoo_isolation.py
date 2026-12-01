"""Meaningful leakage test: held-out reference values cannot change the fit."""
from pathlib import Path
import sys
import unittest
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'src'))
from gentoo_baseline import fit_predict,fixed_split

class GentooIsolationTest(unittest.TestCase):
    def test_heldout_reference_perturbation(self):
        folder=BASE/'data'/'meinong'
        with np.load(folder/'stations.npz') as f:
            original={k:f[k] for k in f.files}
        tr,ca,te=fixed_split(len(original['gnss']),1000)
        changed={k:v.copy() for k,v in original.items()}
        changed['gnss'][np.r_[ca,te]] += np.array([1000.,-1000.,500.])
        kwargs=dict(active_size=80,maxiter=5,seed=1000)
        a=fit_predict(original,tr,folder/'sar_a.csv',folder/'sar_d.csv',**kwargs)
        b=fit_predict(changed,tr,folder/'sar_a.csv',folder/'sar_d.csv',**kwargs)
        np.testing.assert_allclose(a['mean'],b['mean'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(a['cov_latent'],b['cov_latent'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(a['active_idx'],b['active_idx'])
        self.assertGreater(np.max(np.abs(a['cov_latent'][:,0,2])),0)

if __name__=='__main__': unittest.main()
