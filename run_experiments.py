#!/usr/bin/env python3
"""Reproduce statistical comparisons without accessing held-out labels in fitting."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys, time, json, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent/'src'))
from geometry_calibration import fit_predict,calibrate_regions,metrics,geometry
from aggregation import aggregate_runs
ROOT=Path(__file__).resolve().parent


def load_data(name):
    with np.load(ROOT/'data'/name/'stations.npz',allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def partition(n,seed,mode,x):
    rng=np.random.default_rng(seed)
    if mode=='random':
        idx=rng.permutation(n); nt=int(.4*n); nc=int(.4*n)
        return idx[:nt],idx[nt:nt+nc],idx[nt+nc:]
    # Spatial clusters use coordinates alone; all labels remain inaccessible.
    labels=KMeans(n_clusters=5,random_state=2026,n_init=20).fit_predict(x)
    block=(seed-1000)%5
    test=np.flatnonzero(labels==block)
    pool=rng.permutation(np.flatnonzero(labels!=block))
    nt=len(pool)//2
    return pool[:nt],pool[nt:],test


def run_one(args):
    dataset,seed,mode,alpha,keep=args
    with threadpool_limits(limits=1):
        data=load_data(dataset)
        n=len(data['gnss']);tr,ca,te=partition(n,seed,mode,data['xy_km'])
        t=time.perf_counter();p=fit_predict(data,tr);seconds=time.perf_counter()-t
        regs=calibrate_regions(p,data['gnss'],ca,alpha)
        rows=[]
        for method,v in regs.items():
            row={'dataset':dataset,'seed':seed,'mode':mode,'alpha':alpha,'method':method,
                 'n_train':len(tr),'n_cal':len(ca),'n_test':len(te),'fit_seconds':seconds,
                 'q':float(v['q'])}
            row.update(metrics(p.mean[te],data['gnss'][te],v['halfwidth'][te],v['inside'][te],alpha))
            rows.append(row)
        proj=p.mean-p.null*np.sum(p.null*p.mean,axis=1)[:,None]+p.null*np.sum(p.null*p.gp_only,axis=1)[:,None]
        north_gp=p.gp_only.copy()
        eu=np.linalg.solve(data['look'][:,:,[0,2]],p.corrected_los-data['look'][:,:,1]*north_gp[:,1,None])
        north_gp[:,0]=eu[:,0];north_gp[:,2]=eu[:,1]
        for name,mu in [('Zero-North',p.zero_n),('Reference-GP',p.gp_only),('Projected-reference-GP',proj),('North-constrained-GP',north_gp)]:
            row={'dataset':dataset,'seed':seed,'mode':mode,'alpha':alpha,'method':name,
                 'n_train':len(tr),'n_cal':len(ca),'n_test':len(te),'fit_seconds':seconds,'q':np.nan}
            row.update(metrics(mu[te],data['gnss'][te],np.full_like(mu[te],np.nan),np.full(len(te),False),alpha))
            for k in list(row):
                if any(s in k for s in ['coverage','width','certificate','wrong','interval_score']):row[k]=np.nan
            rows.append(row)
        if keep:
            arrays={'train':tr,'cal':ca,'test':te,'mean':p.mean,'obs_cov':p.obs_cov,
                    'null':p.null,'null_scale':p.null_scale,'zero_n':p.zero_n,
                    'reference_gp':p.gp_only,'corrected_los':p.corrected_los,
                    'gp_parameters':p.gp_parameters,'gp_diagnostics_json':np.array(json.dumps(p.gp_diagnostics))}
            for method,v in regs.items():
                arrays[method+'_halfwidth']=v['halfwidth'];arrays[method+'_inside']=v['inside'];arrays[method+'_q']=np.array(v['q'])
            np.savez_compressed(ROOT/'results'/f'{dataset}_{mode}_{seed}_a{alpha:g}.npz',**arrays)
        rows[0]['_gp_optimizer']=p.gp_diagnostics
        return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--datasets',nargs='+',default=['meinong','ridgecrest'])
    ap.add_argument('--repeats',type=int,default=200);ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--modes',nargs='+',default=['random','spatial']);ap.add_argument('--alpha',type=float,default=.1)
    ap.add_argument('--tag',default='primary');args=ap.parse_args()
    (ROOT/'results').mkdir(exist_ok=True)
    jobs=[(d,1000+i,m,args.alpha,i==0) for d in args.datasets for m in args.modes for i in range(args.repeats)]
    started=time.perf_counter(); rows=[];diagnostics=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(run_one,jobs)):
            diagnostics.append(dict(dataset=r[0]['dataset'],mode=r[0]['mode'],seed=r[0]['seed'],models=r[0].pop('_gp_optimizer')))
            rows.extend(r)
            if (i+1)%20==0 or i+1==len(jobs):print(f'{i+1}/{len(jobs)} fits, {time.perf_counter()-started:.1f}s',flush=True)
    (ROOT/'results'/f'{args.tag}_optimizer_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results'/f'{args.tag}_runs.csv',index=False)
    keys=['dataset','mode','alpha','method']
    aggregate_runs(df,keys).to_csv(ROOT/'results'/f'{args.tag}_summary.csv',index=False)
    (ROOT/'results'/f'{args.tag}_execution.json').write_text(json.dumps({'arguments':vars(args),'wall_seconds':time.perf_counter()-started,'fits':len(jobs),'python':sys.version,'numpy':np.__version__},indent=2))
    print(df.groupby(keys)[['joint_coverage','width_east_mm','width_north_mm','width_up_mm','rmse_vector_mm']].mean().to_string())
if __name__=='__main__':main()
