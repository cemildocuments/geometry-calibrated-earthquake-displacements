"""Check exact support attainability for implemented norm-family regions."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from geometry_calibration import geometry,Prediction,calibrate_regions,score_components

def test_norm_family_support():
    rng=np.random.default_rng(812)
    A=rng.normal(size=(30,2,3));A/=np.linalg.norm(A,axis=2,keepdims=True)
    G,n,P=geometry(A)
    B=rng.normal(size=(30,2,2));S=B@B.transpose(0,2,1)+.2*np.eye(2)
    C=G@S@G.transpose(0,2,1)
    sn=np.exp(rng.normal(size=30));mu=rng.normal(size=(30,3))
    p=Prediction(mu,C,n,sn,A,S,mu,mu,np.einsum('nij,nj->ni',A,mu),np.zeros(3))
    truth=mu+rng.normal(size=(30,3))*3
    regs=calibrate_regions(p,truth,np.arange(20),alpha=.1)
    for method,mode in [('OAC-hull',1),('Aligned-ellipsoid',2),('OAC-product',np.inf)]:
        q=regs[method]['q']
        for j in range(3):
            ar=np.sqrt(C[:,j,j]);bn=sn*np.abs(n[:,j])
            row_direction=C[:,:,j]/ar[:,None]
            null_direction=n*(sn*np.sign(n[:,j]))[:,None]
            if mode==1:
                witness=np.where((ar>=bn)[:,None],row_direction,null_direction)
            elif mode==2:
                den=np.hypot(ar,bn)
                witness=row_direction*(ar/den)[:,None]+null_direction*(bn/den)[:,None]
            else:
                witness=row_direction+null_direction
            candidate=mu+q*witness
            _,ro,rn=score_components(p,candidate)
            attained=ro+rn if mode==1 else np.hypot(ro,rn) if mode==2 else np.maximum(ro,rn)
            np.testing.assert_allclose(attained,q,rtol=2e-10,atol=2e-10)
            np.testing.assert_allclose(candidate[:,j]-mu[:,j],regs[method]['halfwidth'][:,j],rtol=2e-10,atol=2e-10)

if __name__=='__main__':
    test_norm_family_support()
    print('Hull, ellipsoid and product directional support witnesses attain every reported component bound.')
