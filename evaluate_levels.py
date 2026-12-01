#!/usr/bin/env python3
"""Nominal-level and decision-rate sensitivity using unchanged fitted predictors."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'1')
from pathlib import Path
import sys,argparse,time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'));from geometry_calibration import fit_predict,calibrate_regions,metrics
from aggregation import aggregate_runs
from run_experiments import load_data,partition
LEVELS=[.05,.1,.15,.2,.25,.3,.4,.5]

def one(job):
    event,seed=job
    with threadpool_limits(limits=1):
        d=load_data(event);tr,ca,te=partition(len(d['gnss']),seed,'random',d['xy_km']);p=fit_predict(d,tr);out=[]
        for alpha in LEVELS:
            for method,v in calibrate_regions(p,d['gnss'],ca,alpha).items():
                r={'dataset':event,'seed':seed,'alpha':alpha,'method':method,'n_test':len(te)}
                r.update(metrics(p.mean[te],d['gnss'][te],v['halfwidth'][te],v['inside'][te],alpha));out.append(r)
        return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=200);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    jobs=[(e,1000+i) for e in ['meinong','ridgecrest'] for i in range(a.repeats)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=[r for batch in pool.map(one,jobs) for r in batch]
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/levels_runs.csv',index=False)
    aggregate_runs(df,['dataset','alpha','method']).to_csv(ROOT/'results/levels_summary.csv',index=False)
    print('Saved nominal-level and certificate-frequency comparisons.')
if __name__=='__main__':main()
