#!/usr/bin/env python3
"""Exploratory, training-only datum-matched Gentoo sensitivity.

Original source data and original prediction caches remain unchanged.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import argparse,contextlib,hashlib,json,sys,tempfile,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.stats import chi2,t as student_t
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from geometry_calibration import robust_plane,fit_predict as oac_predict,conformal_quantile,metrics
from gentoo_baseline import fit_predict as gentoo_predict,fixed_split
from aggregation import aggregate_runs


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fit_datum(stations,train):
    xy=stations['xy_km'];center=xy[train].mean(0);spread=np.maximum(xy[train].std(0),1.)
    X=np.column_stack([np.ones(len(xy)),(xy-center)/spread])
    residual=np.einsum('nij,nj->ni',stations['look'],stations['gnss'])-stations['los']
    beta=np.column_stack([robust_plane(X[train],residual[train,j]) for j in range(2)])
    return beta,center,spread

def design(xy,center,spread):
    return np.column_stack([np.ones(len(xy)),(xy-center)/spread])

def evaluate(stations,result,train,cal,test,event,seed,condition):
    mean=result['mean'];cov=result['cov_observed'];r=stations['gnss']-mean
    score=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',r,np.linalg.inv(cov),r),0))
    sd=np.sqrt(np.diagonal(cov,axis1=1,axis2=2));cs=np.max(abs(r)/sd,axis=1)
    options=[('Formal',float(np.sqrt(chi2.ppf(.9,3))),score),
             ('Calibrated-ellipsoid',conformal_quantile(score[cal],.1),score),
             ('Calibrated-box',conformal_quantile(cs[cal],.1),cs)]
    rows=[]
    for region,q,s in options:
        row=dict(dataset=event,seed=seed,condition=condition,region=region,n_train=len(train),n_cal=len(cal),n_test=len(test),alpha=.1,q=q,calibration_rank=(np.nan if region=='Formal' else int(np.ceil((len(cal)+1)*.9))))
        row.update(metrics(mean[test],stations['gnss'][test],q*sd[test],s[test]<=q,.1))
        row['mse_vector_mm2']=row['rmse_vector_mm']**2
        rows.append(row)
    return rows

def worker(job):
    event,seed,active,maxiter=job
    data_dir=ROOT/'data'/event;out_dir=ROOT/'results'/'matched_datum';out_dir.mkdir(exist_ok=True)
    with np.load(data_dir/'stations.npz',allow_pickle=False) as f:st={k:f[k] for k in f.files}
    tr,ca,te=fixed_split(len(st['gnss']),seed)
    original_path=ROOT/'results'/f'gentoo_{event}_s{seed}_m{active}_published.npz'
    with np.load(original_path,allow_pickle=False) as f:original={k:f[k] for k in f.files}
    om=json.loads(str(original['metadata_json']))
    assert om['stopping']=='published-demo' and om['maxiter']==maxiter
    for name,idx in [('train_idx',tr),('cal_idx',ca),('test_idx',te)]:np.testing.assert_array_equal(original[name],idx)
    hashes={name:digest(data_dir/name) for name in ['stations.npz','sar_a.csv','sar_d.csv']}
    assert hashes['stations.npz']==om['stations_sha256']
    assert {k:hashes[k] for k in ['sar_a.csv','sar_d.csv']}==om['sar_sha256']
    original_hash=digest(original_path)
    with threadpool_limits(limits=1):
        beta,center,spread=fit_datum(st,tr)
        changed={k:v.copy() for k,v in st.items()};changed['gnss'][np.r_[ca,te]] += [1000.,-1000.,500.]
        beta_changed,center_changed,spread_changed=fit_datum(changed,tr)
        np.testing.assert_array_equal(beta,beta_changed)
        np.testing.assert_array_equal(center,center_changed);np.testing.assert_array_equal(spread,spread_changed)
        correction=design(st['xy_km'],center,spread)@beta
        matched={k:v.copy() for k,v in st.items()};matched['los']+=correction
        op=oac_predict(st,tr)
        np.testing.assert_allclose(matched['los'],op.corrected_los,rtol=0,atol=1e-12)
        propagation=[]
        with tempfile.TemporaryDirectory(prefix=f'matched-datum-{event}-{seed}-') as temp:
            paths=[]
            for j,tag in enumerate(['a','d']):
                sar=pd.read_csv(data_dir/f'sar_{tag}.csv');xy=sar[['x_km','y_km']].to_numpy()
                delta=design(xy,center,spread)@beta[:,j]
                # Diagnostic: the plane is evaluated at each observation's own
                # coordinates. IDW at a station has a slightly different centroid.
                distances,neighbors=cKDTree(xy).query(st['xy_km'],k=3)
                weights=np.where(distances<=2,1/np.maximum(distances,1e-8)**2,0.)
                weights/=weights.sum(1)[:,None]
                propagation.append(float(np.max(abs((weights*delta[neighbors]).sum(1)-correction[:,j]))))
                sar['los_m']=sar.los_m+delta
                path=Path(temp)/f'sar_{tag}.csv';sar.to_csv(path,index=False,float_format='%.15g');paths.append(path)
            with (out_dir/f'{event}_s{seed}_m{active}.log').open('w') as log,contextlib.redirect_stdout(log):
                result=gentoo_predict(matched,tr,*paths,active_size=active,maxiter=maxiter,seed=seed,
                     ell_bounds=(1.,35.) if event=='meinong' else (1.,100.),jitter=1e-6,published_stopping=True)
        metadata=result.pop('metadata');metadata.update(event=event,condition='matched-datum',exploratory_review_addition=True,
            source_sha256=hashes,original_cache=original_path.relative_to(ROOT).as_posix(),original_cache_sha256=original_hash,
            datum_fitting='Exact OAC training-only robust planes; evaluated at each SAR/station coordinate',
            plane_label_isolation_exact=True,station_matches_oac_corrected_los=True,
            max_idw_plane_centroid_difference_m=propagation,
            noise_note='Archived Meinong sigma unchanged. Missing Ridgecrest scale is re-estimated from corrected training residuals by the unchanged wrapper.')
        result.update(train_idx=tr,cal_idx=ca,test_idx=te,station_id=st['station_id'],
            datum_beta=beta,datum_center_km=center,datum_spread_km=spread,station_correction_m=correction,
            metadata_json=np.array(json.dumps(metadata)))
        np.savez_compressed(out_dir/f'{event}_s{seed}_m{active}.npz',**result)
        rows=evaluate(st,original,tr,ca,te,event,seed,'Original')+evaluate(st,result,tr,ca,te,event,seed,'Matched-datum')
        for row in rows:row['fit_seconds']=om['wall_seconds'] if row['condition']=='Original' else metadata['wall_seconds']
    for name,h in hashes.items():assert digest(data_dir/name)==h
    assert digest(original_path)==original_hash
    return rows,metadata

def paired_summary(frame):
    keys=['dataset','region','seed']
    original=frame[frame.condition=='Original'].set_index(keys)
    matched=frame[frame.condition=='Matched-datum'].set_index(keys)
    assert original.index.equals(matched.index)
    names=[n for n in original.select_dtypes(include=np.number).columns if n not in ['seed','n_train','n_cal','n_test','alpha','fit_seconds']]
    rows=[]
    for (event,region),part in original.groupby(level=['dataset','region']):
        alt=matched.loc[part.index]
        for name in names:
            d=alt[name].to_numpy(float)-part[name].to_numpy(float)
            finite=np.isfinite(d);v=d[finite];n=len(v)
            mean=float(np.mean(v)) if n else np.nan
            sd=float(np.std(v,ddof=1)) if n>1 else np.nan
            half=float(student_t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
            rows.append(dict(dataset=event,region=region,metric=name,n_pairs=n,n_nonfinite=int((~finite).sum()),
               mean_matched_minus_original=mean,sd_paired_difference=sd,mc95_lower=mean-half,mc95_upper=mean+half))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--datasets',nargs='+',default=['meinong','ridgecrest']);ap.add_argument('--start-seed',type=int,default=1000)
    ap.add_argument('--count',type=int,default=20);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--active-size',type=int,default=400);ap.add_argument('--maxiter',type=int,default=200)
    args=ap.parse_args();(ROOT/'results').mkdir(exist_ok=True)
    jobs=[(e,s,args.active_size,args.maxiter) for e in args.datasets for s in range(args.start_seed,args.start_seed+args.count)]
    rows=[];meta=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(worker,j) for j in jobs]),1):
            r,m=future.result();rows.extend(r);meta.append(m)
            print(f'{i}/{len(jobs)} matched-datum fits complete in {time.perf_counter()-started:.1f}s',flush=True)
    frame=pd.DataFrame(rows).sort_values(['dataset','region','seed','condition'])
    frame.to_csv(ROOT/'results/matched_datum_runs.csv',index=False)
    summary=aggregate_runs(frame,['dataset','condition','region','alpha'])
    summary.to_csv(ROOT/'results/matched_datum_summary.csv',index=False)
    paired_summary(frame).to_csv(ROOT/'results/matched_datum_paired.csv',index=False)
    (ROOT/'results/matched_datum_execution.json').write_text(json.dumps(dict(arguments=vars(args),wall_seconds=time.perf_counter()-started,
       fits=len(jobs),converged=sum(bool(m['optimize_success']) for m in meta),all_plane_label_isolation_checks=True,
       all_source_and_original_cache_hash_checks=True,metadata=meta,
       paired_interval_interpretation='Monte Carlo uncertainty over role assignments of fixed networks, not new events or stations.'),indent=2)+'\n')
    print(summary[['dataset','condition','region','joint_coverage','rmse_vector_mm','width_up_mm']].to_string(index=False))
if __name__=='__main__':main()
