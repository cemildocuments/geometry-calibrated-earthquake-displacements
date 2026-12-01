"""Evaluate formal and calibrated Gentoo regions on held-out station splits."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from gentoo_baseline import BASE
from geometry_calibration import conformal_quantile,metrics
from aggregation import aggregate_runs

def summarize(event='meinong',alpha=.1):
    d=np.load(BASE/'data'/event/'stations.npz')
    rows=[]
    for path in sorted((BASE/'results').glob(f'gentoo_{event}_s*_m*.npz')):
        z=np.load(path);meta=json.loads(str(z['metadata_json']))
        if list(z['station_id'])!=list(d['station_id']):
            raise ValueError(f'Station IDs changed: {path}')
        r=d['gnss']-z['mean'];cov=z['cov_observed'];cal=z['cal_idx'];test=z['test_idx']
        score=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',r,np.linalg.inv(cov),r),0))
        sd=np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
        ellq=conformal_quantile(score[cal],alpha)
        cs=np.max(np.abs(r)/sd,axis=1);boxq=conformal_quantile(cs[cal],alpha)
        choices=[('Gentoo-formal',np.sqrt(chi2.ppf(1-alpha,3)),score),
                 ('Gentoo-calibrated-ellipse',ellq,score),
                 ('Gentoo-calibrated-box',boxq,cs)]
        for method,q,s in choices:
            result=metrics(z['mean'][test],d['gnss'][test],q*sd[test],s[test]<=q,alpha)
            rows.append(dict(dataset=event,seed=meta['seed'],active_size=meta['active_budget'],
                method=method,alpha=alpha,stopping=meta.get('stopping','fixed-budget'),
                active_selected=meta['active_selected'],n_train=len(z['train_idx']),n_cal=len(cal),n_test=len(test),
                q=q,fit_seconds=meta['wall_seconds'],optimize_success=meta['optimize_success'],**result))
    out=pd.DataFrame(rows)
    out.to_csv(BASE/'results'/f'gentoo_{event}_runs.csv',index=False)
    keys=['dataset','active_size','stopping','method','alpha']
    summary=aggregate_runs(out,keys)
    summary.to_csv(BASE/'results'/f'gentoo_{event}_summary.csv',index=False)
    for policy,label in [('published-demo','published'),('fixed-budget','balanced')]:
        out[out.stopping==policy].to_csv(BASE/'results'/f'gentoo_{event}_{label}_runs.csv',index=False)
        summary[summary.stopping==policy].to_csv(BASE/'results'/f'gentoo_{event}_{label}_summary.csv',index=False)
    print(summary[['active_size','stopping','n_runs','method','joint_coverage','width_east_mm','width_north_mm','width_up_mm','rmse_vector_mm','fit_seconds']].round(4).to_string(index=False))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--event',default='meinong');p.add_argument('--alpha',type=float,default=.1)
    a=p.parse_args();summarize(a.event,a.alpha)
