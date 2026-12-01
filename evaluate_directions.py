#!/usr/bin/env python3
"""Evaluate fixed viewing-geometry directions without selecting them from labels."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys,json,time,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_experiments import load_data,partition
sys.path.insert(0,str(Path(__file__).parent/'src'))
from geometry_calibration import fit_predict,calibrate_regions
from directional_evaluation import directional_halfwidth
from aggregation import aggregate_runs
ROOT=Path(__file__).resolve().parent
METHODS=['Formal-Gaussian','Isotropic-ball','Cartesian-max','OAC-hull','Aligned-ellipsoid','OAC-product']
DIRECTIONS=['ascending_LOS','descending_LOS','local_null']


def one(job):
    event,mode,seed,alpha=job
    with threadpool_limits(limits=1):
        data=load_data(event);tr,ca,te=partition(len(data['gnss']),seed,mode,data['xy_km'])
        pred=fit_predict(data,tr);regs=calibrate_regions(pred,data['gnss'],ca,alpha)
        a=np.concatenate([data['look'],pred.null[:,None,:]],axis=1)
        a/=np.linalg.norm(a,axis=-1,keepdims=True)
        residual=np.einsum('nki,ni->nk',a,data['gnss']-pred.mean)
        rows=[]
        for method in METHODS:
            hw=directional_halfwidth(pred,regs[method],method,a)
            for k,name in enumerate(DIRECTIONS):
                rows.append(dict(dataset=event,mode=mode,seed=seed,alpha=alpha,method=method,direction=name,
                    n_train=len(tr),n_cal=len(ca),n_test=len(te),q=float(regs[method]['q']),
                    width_mm=float(2000*np.mean(hw[te,k])),
                    projection_coverage=float(np.mean(np.abs(residual[te,k])<=hw[te,k])),
                    rmse_projected_mm=float(1000*np.sqrt(np.mean(residual[te,k]**2))),
                    joint_coverage=float(np.mean(regs[method]['inside'][te]))))
        return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets',nargs='+',default=['meinong','ridgecrest'])
    ap.add_argument('--modes',nargs='+',default=['random','spatial'])
    ap.add_argument('--repeats',type=int,default=200);ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--alpha',type=float,default=.1);args=ap.parse_args()
    jobs=[(d,m,1000+i,args.alpha) for d in args.datasets for m in args.modes for i in range(args.repeats)]
    start=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(one,jobs):rows.extend(batch)
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/directional_runs.csv',index=False)
    aggregate_runs(df,['dataset','mode','alpha','method','direction']).to_csv(ROOT/'results/directional_summary.csv',index=False)
    (ROOT/'results/directional_execution.json').write_text(json.dumps(dict(arguments=vars(args),fits=len(jobs),wall_seconds=time.perf_counter()-start,
        selection='ASC LOS, DESC LOS and local null fixed by geometry; no direction selection from outcomes',
        interpretation='Projected-reference coverage is not full joint-set coverage',
        status='Exploratory analysis added during second reviewer-style assessment'),indent=2)+'\n')
    print(df.query("mode=='random' and method in ['Aligned-ellipsoid','Cartesian-max','OAC-product']").groupby(['dataset','method','direction'])[['width_mm','projection_coverage']].mean().to_string())
if __name__=='__main__':main()
