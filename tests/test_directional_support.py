"""Test arbitrary-direction supports with attained boundary witnesses."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from geometry_calibration import geometry,Prediction,calibrate_regions,score_components
from directional_evaluation import directional_halfwidth


def test_support():
    rng=np.random.default_rng(31419);n_sites=35
    L=rng.normal(size=(n_sites,2,3));L/=np.linalg.norm(L,axis=-1,keepdims=True)
    G,n,P=geometry(L);B=rng.normal(size=(n_sites,2,2));S=B@B.transpose(0,2,1)+.4*np.eye(2)
    C=G@S@G.transpose(0,2,1);sn=np.exp(rng.normal(size=n_sites));mu=rng.normal(size=(n_sites,3))
    pred=Prediction(mu,C,n,sn,L,S,mu,mu,np.einsum('nij,nj->ni',L,mu),np.zeros(3))
    regs=calibrate_regions(pred,mu+rng.normal(size=mu.shape)*2,np.arange(20))
    axes=np.broadcast_to(np.eye(3),(n_sites,3,3));a=rng.normal(size=(n_sites,3));a/=np.linalg.norm(a,axis=-1,keepdims=True)
    for method in ['OAC-hull','Aligned-ellipsoid','OAC-product','Cartesian-max','Isotropic-ball','Formal-Gaussian']:
        np.testing.assert_allclose(directional_halfwidth(pred,regs[method],method,axes),regs[method]['halfwidth'],rtol=1e-12,atol=1e-12)
    ob=np.sqrt(np.einsum('ni,nij,nj->n',a,C,a));nu=sn*np.abs(np.sum(a*n,axis=1))
    vo=np.einsum('nij,nj->ni',C,a)/ob[:,None];vn=n*(sn*np.sign(np.sum(a*n,axis=1)))[:,None]
    for method in ['OAC-hull','Aligned-ellipsoid','OAC-product']:
        q=regs[method]['q']
        if method=='OAC-hull':v=np.where((ob>=nu)[:,None],vo,vn)
        elif method=='Aligned-ellipsoid':v=(vo*ob[:,None]+vn*nu[:,None])/np.hypot(ob,nu)[:,None]
        else:v=vo+vn
        witness=mu+q*v;_,ro,rn=score_components(pred,witness)
        attained=ro+rn if method=='OAC-hull' else np.hypot(ro,rn) if method=='Aligned-ellipsoid' else np.maximum(ro,rn)
        np.testing.assert_allclose(attained,q,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(np.sum(a*(witness-mu),axis=1),directional_halfwidth(pred,regs[method],method,a[:,None,:])[:,0],rtol=1e-10,atol=1e-10)
        infinite=dict(regs[method],q=np.inf)
        aa=np.stack([a,np.zeros_like(a)],axis=1);out=directional_halfwidth(pred,infinite,method,aa)
        assert np.isinf(out[:,0]).all() and (out[:,1]==0).all()
    corner=mu+np.sign(a)*regs['Cartesian-max']['halfwidth']
    np.testing.assert_allclose(np.sum(a*(corner-mu),axis=1),directional_halfwidth(pred,regs['Cartesian-max'],'Cartesian-max',a[:,None,:])[:,0])
    print('Arbitrary-direction support witnesses, ENU agreement, Cartesian corners and infinite-radius conventions passed.')
if __name__=='__main__':test_support()
