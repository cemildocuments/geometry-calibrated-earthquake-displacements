"""Exact directional supports of the fitted joint prediction regions."""
import numpy as np


def directional_halfwidth(pred, region, method, directions):
    """Return n-by-k supports for n-by-k-by-3 directions, including zero vectors.

    Directions may vary by station. The region is fitted and calibrated before
    this projection; the same joint-set event controls every projection.
    """
    a=np.asarray(directions,float)
    if a.ndim!=3 or a.shape[0]!=len(pred.mean) or a.shape[2]!=3 or not np.isfinite(a).all():
        raise ValueError('Finite (station,direction,3) directions are required')
    norm=np.linalg.norm(a,axis=-1)
    if method in ('Cartesian-max','Bonferroni-box'):
        terms=np.zeros_like(a)
        np.multiply(np.abs(a),region['halfwidth'][:,None,:],out=terms,where=a!=0)
        return terms.sum(axis=-1)
    if method=='Isotropic-ball':
        base=np.sqrt(np.trace(pred.full_cov,axis1=1,axis2=2)/3)[:,None]*norm
    else:
        observable=np.sqrt(np.maximum(np.einsum('nki,nij,nkj->nk',a,pred.obs_cov,a),0))
        null=pred.null_scale[:,None]*np.abs(np.einsum('nki,ni->nk',a,pred.null))
        if method=='OAC-hull':base=np.maximum(observable,null)
        elif method=='OAC-product':base=observable+null
        elif method in ('Aligned-ellipsoid','Formal-Gaussian'):base=np.hypot(observable,null)
        else:raise ValueError(method)
    q=float(region['q'])
    if np.isinf(q):return np.where(norm==0,0.,np.inf)
    return q*base
