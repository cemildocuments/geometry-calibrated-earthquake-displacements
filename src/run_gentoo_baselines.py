"""Repeat the published fusion baseline on recorded finite-station splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from gentoo_baseline import BASE

def worker(job):
    import contextlib
    from gentoo_baseline import run,portable_path
    event,seed,active,maxiter,published,force=job
    out=BASE/'results'/f'gentoo_{event}_s{seed}_m{active}{"_published" if published else ""}.npz'
    if out.exists() and not force: return dict(event=event,seed=seed,active=active,path=portable_path(out),cached=True)
    log=out.with_suffix('.log')
    with log.open('w') as f, contextlib.redirect_stdout(f):
        p=run(event,seed,active,maxiter,str(out),published)
    return dict(event=event,seed=seed,active=active,path=portable_path(p),cached=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--event',default='meinong')
    ap.add_argument('--start-seed',type=int,default=1000)
    ap.add_argument('--count',type=int,default=20)
    ap.add_argument('--active-size',type=int,default=400)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--maxiter',type=int,default=100)
    ap.add_argument('--published-stopping',action='store_true')
    ap.add_argument('--force',action='store_true',help='Recompute existing outputs')
    a=ap.parse_args()
    jobs=[(a.event,s,a.active_size,a.maxiter,a.published_stopping,a.force) for s in range(a.start_seed,a.start_seed+a.count)]
    reports=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(worker,j) for j in jobs]):
            r=f.result();reports.append(r);print(json.dumps(r),flush=True)
    report=BASE/'results'/f'gentoo_{a.event}_m{a.active_size}{"_published" if a.published_stopping else ""}_manifest.json'
    report.write_text(json.dumps(sorted(reports,key=lambda r:r['seed']),indent=2)+'\n')
