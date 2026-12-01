import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from geometry_calibration import geometry,conformal_quantile,fit_predict

def test_geometry():
    rng=np.random.default_rng(52)
    A=rng.normal(size=(50,2,3));A/=np.linalg.norm(A,axis=2,keepdims=True)
    G,n,P=geometry(A)
    assert np.max(np.abs(A@G-np.eye(2)))<1e-12
    assert np.max(np.abs(np.einsum('nij,nj->ni',A,n)))<1e-12
    assert np.max(np.abs(P@P-P))<1e-12
    # Exact support is attained by adding the ellipse maximizer and null endpoint.
    C=G@np.broadcast_to(np.eye(2),(50,2,2))@G.transpose(0,2,1)
    sn=np.linspace(.1,3,50)
    for j in range(3):
        a=np.sqrt(C[:,j,j]);b=np.abs(n[:,j])*sn
        witness=C[:,:,j]/a[:,None]+n*(np.sign(n[:,j])*sn)[:,None]
        assert np.allclose(witness[:,j],a+b)

def test_rank():
    assert conformal_quantile(np.arange(20),.1)==18
    assert np.isinf(conformal_quantile(np.arange(20),.1/3))
    assert conformal_quantile(np.arange(9),.1)==8
    assert np.isinf(conformal_quantile(np.arange(8),.1))

def test_no_label_leakage():
    z=np.load(Path(__file__).resolve().parents[1]/'data/meinong/stations.npz')
    d={k:z[k].copy() for k in z.files};tr=np.arange(20)
    a=fit_predict(d,tr)
    d['gnss'][20:]+=100
    b=fit_predict(d,tr)
    assert np.allclose(a.mean,b.mean,atol=1e-12)
    assert np.allclose(a.full_cov,b.full_cov,atol=1e-12)
    assert np.max(np.abs(np.einsum('nij,nj->ni',d['look'],a.mean)-a.corrected_los))<1e-12

if __name__=='__main__':
    test_geometry();test_rank();test_no_label_leakage();print('Geometry, exact support, rank, and held-out-label isolation checks passed.')
