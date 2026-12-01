#!/usr/bin/env python3
"""Compare four estimators after controlled, LOS-only coherent perturbations.

All source data remain unchanged. Independent station-coordinate extraction
applies the same smooth field to full SAR observations and paired station LOS.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import argparse,contextlib,hashlib,json,sys,tempfile,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'src'))
from geometry_calibration import fit_predict as oac_predict,geometry
from gentoo_baseline import fit_predict as gentoo_predict,fixed_split


def coherent_field(xy,scale_km=30.):
    """Unit-peak positive Gaussian centered at the fixed native origin."""
    return np.exp(-np.sum(np.asarray(xy)**2,axis=1)/(2*scale_km**2))


def perturbation_at_stations(sar,xy,ratio,radius=2.):
    """Sample the added source-pixel field with exactly the primary IDW rule."""
    distance,index=cKDTree(sar[['x_km','y_km']].to_numpy()).query(xy,k=3)
    weight=np.where(distance<=radius,1/np.maximum(distance,1e-8)**2,0.)
    if np.any(weight.sum(1)==0):raise ValueError('Canonical paired station lacks a SAR neighbor')
    weight/=weight.sum(1)[:,None]
    field=ratio*coherent_field(sar[['x_km','y_km']].to_numpy())
    return (weight*field[index]).sum(1),(weight*sar.los_m.to_numpy()[index]).sum(1)


def north_constrained(pred,look):
    """Preserve GNSS-only geographic north and solve radar east/up components."""
    mean=pred.gp_only.copy()
    rhs=pred.corrected_los-look[:,:,1]*mean[:,1,None]
    eu=np.linalg.solve(look[:,:,[0,2]],rhs)
    mean[:,0]=eu[:,0];mean[:,2]=eu[:,1]
    return mean


def summarize(method,event,seed,amplitude,mean,base,truth,null,projector,test,seconds):
    delta=mean-base
    dn=np.einsum('ni,ni->n',null,delta)
    do=np.einsum('nij,nj->ni',projector,delta)
    rn=np.einsum('ni,ni->n',null,mean-truth)
    ro=np.einsum('nij,nj->ni',projector,mean-truth)
    return dict(dataset=event,seed=seed,amplitude_mm=amplitude,method=method,n_test=len(test),
        east_change_rms_mm=1000*np.sqrt(np.mean(delta[test,0]**2)),
        north_change_rms_mm=1000*np.sqrt(np.mean(delta[test,1]**2)),
        up_change_rms_mm=1000*np.sqrt(np.mean(delta[test,2]**2)),
        north_rmse_mm=1000*np.sqrt(np.mean((mean[test,1]-truth[test,1])**2)),
        null_change_rms_mm=1000*np.sqrt(np.mean(dn[test]**2)),
        null_change_max_abs_mm=1000*np.max(abs(dn[test])),
        observable_change_rms_mm=1000*np.sqrt(np.mean(np.sum(do[test]**2,axis=1))),
        null_rmse_mm=1000*np.sqrt(np.mean(rn[test]**2)),
        observable_rmse_mm=1000*np.sqrt(np.mean(np.sum(ro[test]**2,axis=1))),
        vector_rmse_mm=1000*np.sqrt(np.mean(np.sum((mean[test]-truth[test])**2,axis=1))),
        fit_seconds=seconds)


def worker(job):
    event,seed,amplitudes,active_size,maxiter=job
    folder=BASE/'data'/event
    with np.load(folder/'stations.npz',allow_pickle=False) as z: original={k:z[k] for k in z.files}
    sar=[pd.read_csv(folder/f'sar_{tag}.csv') for tag in ['a','d']]
    offsets=[]
    for j,ratio in enumerate([1.,-.6]):
        off,reconstruction=perturbation_at_stations(sar[j],original['xy_km'],ratio)
        np.testing.assert_allclose(reconstruction,original['los'][:,j],atol=5e-10,rtol=1e-8)
        offsets.append(off)
    station_field=np.stack(offsets,axis=1)
    train,cal,test=fixed_split(len(original['gnss']),seed)
    _,null,projector=geometry(original['look'])
    out=BASE/'results'/'los_perturbation';out.mkdir(exist_ok=True)
    hashes={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['stations.npz','sar_a.csv','sar_d.csv']}
    rows=[];base_mean={}
    with threadpool_limits(limits=1),tempfile.TemporaryDirectory(prefix=f'oac-los-{event}-{seed}-') as tmp:
        for amplitude in amplitudes:
            a=amplitude/1000.
            stations={k:v.copy() for k,v in original.items()}
            stations['los']=original['los']+a*station_field
            paths=[]
            for j,ratio in enumerate([1.,-.6]):
                frame=sar[j].copy()
                frame['los_m']=frame.los_m+a*ratio*coherent_field(frame[['x_km','y_km']].to_numpy())
                path=Path(tmp)/f'sar_{j}.csv';frame.to_csv(path,index=False,float_format='%.15g');paths.append(path)
            start=time.perf_counter();op=oac_predict(stations,train);oac_seconds=time.perf_counter()-start
            log=out/f'{event}_s{seed}_a{amplitude:g}.log'
            with log.open('w') as f,contextlib.redirect_stdout(f):
                gp=gentoo_predict(stations,train,*paths,active_size=active_size,maxiter=maxiter,seed=seed,
                    ell_bounds=(1.,35.) if event=='meinong' else (1.,100.),jitter=1e-6,published_stopping=False)
            north_gp=north_constrained(op,stations['look'])
            means={'OAC':op.mean,'Gentoo-SLFM-IVM':gp['mean'],'Reference-GP':op.gp_only,'North-constrained-GP':north_gp}
            if amplitude==0:base_mean={k:v.copy() for k,v in means.items()}
            metadata=dict(event=event,seed=seed,amplitude_mm=amplitude,field='exp(-(x_km^2+y_km^2)/(2*30^2))',
                track_ratios=[1.,-.6],station_sampling='same up-to-3-neighbor IDW within2km as primary data',
                source_sha256=hashes,gnss_changed=False,geometry_changed=False,gentoo=gp['metadata'])
            np.savez_compressed(out/f'{event}_s{seed}_a{amplitude:g}.npz',
                station_id=original['station_id'],train_idx=train,cal_idx=cal,test_idx=test,
                mean_oac=op.mean,mean_gentoo=gp['mean'],mean_reference_gp=op.gp_only,mean_north_gp=north_gp,oac_corrected_los=op.corrected_los,null=null,observable_projector=projector,
                added_los_m=a*station_field,oac_null_scale=op.null_scale,
                gentoo_cov_latent=gp['cov_latent'],gentoo_active_idx=gp['active_idx'],
                metadata_json=np.array(json.dumps(metadata)))
            for method,mean in means.items():
                rows.append(summarize(method,event,seed,amplitude,mean,base_mean[method],original['gnss'],null,projector,test,
                    oac_seconds if method in ['OAC','Reference-GP','North-constrained-GP'] else gp['metadata']['wall_seconds']))
            # This asserted property is independent of held-out GNSS labels.
            if amplitude>0:
                null_delta=np.einsum('ni,ni->n',null,op.mean-base_mean['OAC'])
                if np.max(abs(null_delta))>1e-10:raise AssertionError('OAC null changed under LOS-only perturbation')
    for name,expected in hashes.items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:raise AssertionError('Input data modified')
    return rows



def save_summary(frame):
    keys=['dataset','amplitude_mm','method']
    summary=frame.groupby(keys).mean(numeric_only=True).reset_index()
    pooled=[]
    for key,part in frame.groupby(keys):
        item=dict(zip(keys,key))
        for name in ['null_change_rms_mm','observable_change_rms_mm','null_rmse_mm','observable_rmse_mm','vector_rmse_mm','east_change_rms_mm','north_change_rms_mm','up_change_rms_mm','north_rmse_mm']:
            item['pooled_'+name]=float(np.sqrt(np.average(part[name]**2,weights=part.n_test)))
        item['test_evaluations']=int(part.n_test.sum())
        pooled.append(item)
    summary=summary.merge(pd.DataFrame(pooled),on=keys,validate='one_to_one')
    summary.to_csv(BASE/'results'/'los_perturbation_summary.csv',index=False)
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--datasets',nargs='+',default=['meinong','ridgecrest'])
    ap.add_argument('--start-seed',type=int,default=1000);ap.add_argument('--count',type=int,default=6)
    ap.add_argument('--amplitudes-mm',type=float,nargs='+',default=[0.,10.,30.])
    ap.add_argument('--active-size',type=int,default=400);ap.add_argument('--maxiter',type=int,default=100)
    ap.add_argument('--workers',type=int,default=2);args=ap.parse_args()
    amplitudes=sorted(set([0.]+args.amplitudes_mm))
    jobs=[(event,seed,amplitudes,args.active_size,args.maxiter) for event in args.datasets for seed in range(args.start_seed,args.start_seed+args.count)]
    start=time.perf_counter();rows=[]
    (BASE/'results').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(as_completed([pool.submit(worker,j) for j in jobs]),1):
            rows.extend(result.result());print(f'{i}/{len(jobs)} paired refits complete in{time.perf_counter()-start:.1f}s',flush=True)
    frame=pd.DataFrame(rows).sort_values(['dataset','seed','amplitude_mm','method'])
    frame.to_csv(BASE/'results'/'los_perturbation_runs.csv',index=False)
    summary=save_summary(frame)
    (BASE/'results'/'los_perturbation_execution.json').write_text(json.dumps(dict(arguments=vars(args),wall_seconds=time.perf_counter()-start,paired_jobs=len(jobs),gentoo_fits=len(jobs)*len(amplitudes)),indent=2)+'\n')
    print(summary[['dataset','amplitude_mm','method','null_change_rms_mm','observable_change_rms_mm','null_rmse_mm']].to_string(index=False))
if __name__=='__main__':main()
