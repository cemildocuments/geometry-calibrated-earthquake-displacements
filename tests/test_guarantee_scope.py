"""Exact finite-population and interpretation checks for the reported guarantees.

These checks enumerate a fixed noisy population and distinguish null point
invariance from the response of a recalibrated prediction region.
"""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from geometry_calibration import geometry, conformal_quantile, fit_predict, calibrate_regions

BASE=Path(__file__).resolve().parents[1]

def exhaustive_coverage(scores,m,alpha):
    scores=np.asarray(scores,float);hits=total=0
    for cal_tuple in combinations(range(len(scores)),m):
        cal=np.array(cal_tuple);q=conformal_quantile(scores[cal],alpha)
        for j in set(range(len(scores)))-set(cal_tuple):
            hits+=int(scores[j]<=q);total+=1
    return hits/total

def test_finite_population_ranks():
    scores=np.array([.2,.9,1.7,2.6,4.3,6.5,10.1])
    m=3;alpha=.3;k=int(np.ceil((m+1)*(1-alpha)))
    assert abs(exhaustive_coverage(scores,m,alpha)-k/(m+1))<1e-14
    assert exhaustive_coverage([0,0,1,1,1,2,2],m,alpha)>=k/(m+1)
    assert exhaustive_coverage(scores,m,.1)==1.0  # Infinite quantile, not max score.

def test_noisy_reference_is_not_latent_coverage():
    # Arbitrary fixed realized measurement errors are allowed by the rank result.
    observed=np.arange(10.,17.);latent=np.full(7,100.)
    assert exhaustive_coverage(np.abs(observed),3,.3)==.75
    hits=total=0
    for cal_tuple in combinations(range(7),3):
        q=conformal_quantile(np.abs(observed[list(cal_tuple)]),.3)
        for j in set(range(7))-set(cal_tuple):
            hits+=int(abs(latent[j])<=q);total+=1
    assert hits/total==0.0  # A latent guarantee requires a separate noise assumption.

def test_null_point_not_recalibrated_radius_is_isolated():
    with np.load(BASE/'data/meinong/stations.npz') as z:
        d={k:z[k].copy() for k in z.files}
    tr=np.arange(20);cal=np.arange(20,40)
    p=fit_predict(d,tr);a=calibrate_regions(p,d['gnss'],cal)
    changed={k:v.copy() for k,v in d.items()}
    # Two calibration-only LOS artifacts affect the 19th of20 score order statistic.
    changed['los'][cal[-2:],0]+=1.0
    r=fit_predict(changed,tr);b=calibrate_regions(r,d['gnss'],cal)
    np.testing.assert_allclose(np.einsum('ni,ni->n',p.null,p.mean),
                               np.einsum('ni,ni->n',r.null,r.mean),atol=2e-14,rtol=0)
    np.testing.assert_allclose(p.null_scale,r.null_scale,atol=0,rtol=0)
    assert b['OAC-product']['q']>a['OAC-product']['q']
    assert np.max(b['OAC-product']['halfwidth']-a['OAC-product']['halfwidth'])>0
    unbounded=calibrate_regions(p,d['gnss'],np.arange(20,23),alpha=.01)
    for name in ['OAC-hull','Aligned-ellipsoid','OAC-product','Cartesian-max','Isotropic-ball']:
        assert np.all(np.isinf(unbounded[name]['halfwidth']))
        assert np.all(unbounded[name]['inside'])

def test_orientation_chart_scope():
    for event in ['meinong','ridgecrest','meinong_radius1','ridgecrest_geometry_domain']:
        with np.load(BASE/'data'/event/'stations.npz') as z:
            _,n,_=geometry(z['look'])
        assert n[:,1].min()>.98
    # A north-positive chart can jump at n_N=0 even when the look rows are smooth.
    theta=np.array([-1e-6,1e-6]);natural=np.c_[np.cos(theta),np.sin(theta),np.zeros(2)]
    first=np.tile([0.,0.,1.],(2,1));second=np.cross(natural,first)
    look=np.stack([first,second],axis=1);_,oriented,_=geometry(look)
    assert np.linalg.norm(look[1]-look[0])<3e-6
    assert oriented[0]@oriented[1]<-.999999
    # The zero-N diagnostic has an additional restriction beyond rank(L)=2.
    eu=look[:,:,[0,2]]
    assert np.linalg.cond(eu).min()>1e5
    equatorial_chart=np.array([[[0.,0.,1.],[0.,-1.,0.]]])
    geometry(equatorial_chart)  # Full two-view geometry is still rank two.
    assert np.linalg.matrix_rank(equatorial_chart[0])==2
    assert np.linalg.matrix_rank(equatorial_chart[0][:,[0,2]])==1

if __name__=='__main__':
    test_finite_population_ranks()
    test_noisy_reference_is_not_latent_coverage()
    test_null_point_not_recalibrated_radius_is_isolated()
    test_orientation_chart_scope()
    print('Exact rank, noisy-reference target, recalibration response, infinite regions, and orientation-chart scope checks passed.')
