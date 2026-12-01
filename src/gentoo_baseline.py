"""Published Gentoo SLFM-IVM baseline with isolated training GNSS.

The MIT-licensed upstream v0.1.3 code is retained unchanged in vendor/gentoo.
This wrapper adds full 3x3 posterior covariance and a station-split interface.
All distances are km and displacements are m. The canonical SAR arrays contain
measurements at their original positions; no held-out GNSS value enters fitting.

Usage from experiments:
  python src/gentoo_baseline.py --event meinong --seed 1000 --active-size 400
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import resource
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "oac-matplotlib"))
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "vendor" / "gentoo"))

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, solve_triangular
from datasets import GNSSData, InSARData, FusedDataset, Hyperparams
from variography import hyperparams_from_variography
from fusion_models import SLFMIVMModel
from utilities import _safe_cholesky


def portable_path(path):
    """Package-relative diagnostic path without machine-specific home names."""
    p=Path(path)
    if not p.is_absolute():
        return str(p)
    try:
        return str(p.relative_to(BASE))
    except ValueError:
        return p.name


def fixed_split(n: int, seed: int, fraction: float = .4):
    """Uniform finite-station split; remainder is test, with no label access."""
    p = np.random.default_rng(seed).permutation(n)
    nt = int(n*fraction)
    nc = int(n*fraction)
    return p[:nt], p[nt:nt+nc], p[nt+nc:]


def _load_sar(path: Path, fallback_sigma=None):
    a = pd.read_csv(path)
    required = ['x_km','y_km','los_m','l_e','l_n','l_u']
    if a[required].isna().any().any():
        raise ValueError(f'Nonfinite SAR input: {path}')
    bad=~np.isfinite(a.sigma_m.to_numpy(float)) | (a.sigma_m.to_numpy(float)<=0)
    if np.any(bad):
        if fallback_sigma is None or not np.isfinite(fallback_sigma) or fallback_sigma<=0:
            raise ValueError('SAR uncertainty absent and no training-derived fallback supplied')
        a.loc[bad,'sigma_m']=fallback_sigma
    return InSARData(a[['x_km','y_km']].to_numpy(float),
                     a.los_m.to_numpy(float), a.sigma_m.to_numpy(float)**2,
                     a[['l_e','l_n','l_u']].to_numpy(float))


def full_posterior(model, xstar):
    """Full conditional covariance implied by the published SLFM prior.

    Independent latent priors become correlated after mixed LOS observations.
    This retains those off-diagonal terms. Upstream predict_latent supplies only
    marginal variances, which are checked against the full calculation.
    """
    idx = np.asarray(model.A_idx, int)
    xa, ha = model.data.X[idx], model.data.H[idx]
    ya, va = model.data.y[idx], model.data.var[idx]
    ka = model._cov_y(xa, ha, xa, ha, model.hp) + np.diag(va+model.jitter)
    chol = _safe_cholesky(ka, model.jitter)
    alpha = cho_solve((chol,True), ya, check_finite=False)
    cross = np.stack([model._k_latent(j,xstar,xa,model.hp)*ha[:,j][None,:]
                      for j in range(3)], axis=1)  # (queries,components,active)
    mean = cross @ alpha
    whitened = solve_triangular(chol, cross.reshape(-1,len(idx)).T,
                                 lower=True,check_finite=False).T.reshape(cross.shape)
    cov = np.broadcast_to(np.diag(model.hp.var_xyz),(len(xstar),3,3)).copy()
    cov -= np.einsum('qja,qka->qjk',whitened,whitened)
    cov = .5*(cov+np.swapaxes(cov,-1,-2))
    eig = np.linalg.eigvalsh(cov)
    if eig.min() < -1e-9:
        raise ArithmeticError(f'Posterior covariance not PSD: {eig.min()}')
    # Check against the published marginal implementation, not a second copy
    # of the same full covariance calculation.
    official_mean, official_var = model.predict_latent(xstar)
    np.testing.assert_allclose(mean, official_mean, atol=2e-10,rtol=1e-7)
    np.testing.assert_allclose(np.diagonal(cov,axis1=1,axis2=2), official_var,
                               atol=2e-10,rtol=1e-7)
    return mean,cov


def fit_predict(stations, train_idx, sar_a, sar_d, *, active_size=400,
                maxiter=100, seed=1000, ell_bounds=(1.,35.), jitter=1e-6, published_stopping=False):
    """Return predictions at all station coordinates with training-only labels.

    stations is a dict/npz with xy_km, gnss, gnss_sigma. train_idx is explicit;
    caller owns calibration/test allocation. No upstream full-data result files
    are used. Runtime is measured around fitting and prediction.
    """
    xy=np.asarray(stations['xy_km'],float)
    train_idx=np.asarray(train_idx,int)
    if len(np.unique(train_idx)) != len(train_idx):
        raise ValueError('Training indices must be unique')
    g=GNSSData(xy[train_idx],np.asarray(stations['gnss'])[train_idx].copy(),
               np.asarray(stations['gnss_sigma'])[train_idx]**2)
    # Archived Ridgecrest products omit measurement sigma. Derive a robust
    # per-track scale from training residuals only; this is an estimated
    # discrepancy scale, never a claim of measured instrument precision.
    look_tr=np.asarray(stations['look'])[train_idx]
    los_tr=np.asarray(stations['los'])[train_idx]
    discrepancy=np.einsum('nij,nj->ni',look_tr,g.U)-los_tr
    fallback=np.maximum(.003,1.4826*np.median(np.abs(discrepancy-np.median(discrepancy,axis=0)),axis=0))
    sigma_missing=[bool(pd.read_csv(v,usecols=['sigma_m']).sigma_m.isna().any()) for v in [sar_a,sar_d]]
    aa=_load_sar(Path(sar_a),fallback[0]); dd=_load_sar(Path(sar_d),fallback[1])
    fused=FusedDataset.from_sources(gnss=g,insar_list=[aa,dd])
    # Track tags expose the upstream algorithm's ascending/descending balancing.
    start=fused.meta['idx_insar'].start
    if not published_stopping:
        fused.tags[start:start+len(aa.los)]=['insar_asc']*len(aa.los)
        fused.tags[start+len(aa.los):]=['insar_des']*len(dd.los)
    hp0=hyperparams_from_variography(g,default_ell=10.,shared_ell=False)
    initial_var=hp0.var_xyz.copy();initial_ell=hp0.ell_xyz.copy()
    model=SLFMIVMModel(fused,hp0,active_size=active_size,jitter=jitter,random_state=seed)
    if published_stopping:
        original_record=model.record
        monitor={'nll':0}
        def record_progress(i,obj,hp_vec,notes=None):
            original_record(i,obj,hp_vec,notes)
            if notes and notes.get('event')=='select' and (i+1)%500==0:
                print(f'[Gentoo] selected {i+1} observations',flush=True)
            if notes and notes.get('objective')=='SoD_nll':
                monitor['nll']+=1
                if monitor['nll']%20==0:
                    print(f"[Gentoo] likelihood evaluations {monitor['nll']}; objective {obj:.3f}",flush=True)
        model.record=record_progress
    # Avoid the unused upstream diagnostic branch that appends gain_history.
    # Zero tolerances force the requested active-set budget.
    t0=time.perf_counter();c0=time.process_time()
    model.fit(learn_hyperparams=True,maxiter=maxiter,early_stop=True,
              enforce_gnss_first=True,min_insar_after_gnss=800 if published_stopping else max(0,active_size-3*len(g.X)),
              gain_tol=5e-4 if published_stopping else 0.,
              var_tol=1.2e-3 if published_stopping else 0.,ell_bounds=ell_bounds)
    opt=model.state.cache.get('opt_sod')
    if opt is not None:
        # Upstream mutates hp inside the objective; explicitly retain the
        # optimizer's returned optimum rather than its last finite-difference
        # evaluation. No objective or kernel is changed.
        model.hp=Hyperparams.from_vector(opt.x,shared_ell=False,log_space=True)
    selected=set(map(int,model.A_idx))
    if not set(range(3*len(train_idx))).issubset(selected):
        raise AssertionError('Training GNSS missing from the active set')
    mean,cov=full_posterior(model,xy)
    elapsed=time.perf_counter()-t0;cpu=time.process_time()-c0
    obs=cov.copy()
    for j in range(3):obs[:,j,j]+=np.asarray(stations['gnss_sigma'])[:,j]**2
    meta=dict(method='Gentoo SLFM-IVM v0.1.3',event=None,seed=int(seed),
      active_budget=int(active_size),active_selected=len(model.A_idx),
      n_training_stations=len(train_idx),n_sar_a=len(aa.los),n_sar_d=len(dd.los),
      initial_var=initial_var.tolist(),initial_ell=initial_ell.tolist(),
      hp_var=model.hp.var_xyz.tolist(),hp_ell=model.hp.ell_xyz.tolist(),
      jitter_m2=float(jitter),ell_bounds_km=list(ell_bounds),maxiter=int(maxiter),
      sigma_source=['training-residual-MAD-floor3mm' if b else 'archived-point-standard-deviation' for b in sigma_missing],
      fallback_sigma_m=fallback.tolist(),
      optimize_success=bool(opt.success) if opt is not None else None,
      optimize_message=str(opt.message) if opt is not None else None,
      optimize_iterations=int(opt.nit) if opt is not None else None,
      wall_seconds=elapsed,cpu_seconds=cpu,
      numerical_thread_limits={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']},
      peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024),
      stopping='published-demo' if published_stopping else 'fixed-budget',
      stopping_gain_tol=5e-4 if published_stopping else 0.,
      stopping_var_tol=1.2e-3 if published_stopping else 0.,
      stopping_min_insar=800 if published_stopping else max(0,active_size-3*len(g.X)),
      covariance='Full 3x3 posterior; future GNSS diagonal variance added for observation target',
      implementation_notes=['Preserved upstream source','Original combined InSAR tags' if published_stopping else 'Separate track tags for balanced active-set selection',
          'Original published stopping tolerances' if published_stopping else 'Zero early-stop thresholds impose stated active budget','Restore optimizer returned hyperparameters',
          'Full posterior cross-component covariance computed and diagonal checked against upstream'])
    return dict(mean=mean,cov_latent=cov,cov_observed=obs,
                active_idx=np.asarray(model.A_idx,int),metadata=meta)


def run(event='meinong',seed=1000,active_size=400,maxiter=100,output=None,published_stopping=False):
    folder=BASE/'data'/event
    with np.load(folder/'stations.npz') as f:st={k:f[k] for k in f.files}
    tr,ca,te=fixed_split(len(st['gnss']),seed)
    result=fit_predict(st,tr,folder/'sar_a.csv',folder/'sar_d.csv',
                       active_size=active_size,maxiter=maxiter,seed=seed,
                       ell_bounds=(1.,35.) if event=='meinong' else (1.,100.),
                       published_stopping=published_stopping)
    meta=result.pop('metadata');meta['event']=event
    meta['stations_sha256']=hashlib.sha256((folder/'stations.npz').read_bytes()).hexdigest()
    meta['sar_sha256']={v:hashlib.sha256((folder/v).read_bytes()).hexdigest() for v in ['sar_a.csv','sar_d.csv']}
    p=Path(output) if output else BASE/'results'/f'gentoo_{event}_s{seed}_m{active_size}{"_published" if published_stopping else ""}.npz'
    p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,**result,train_idx=tr,cal_idx=ca,test_idx=te,
                        station_id=st['station_id'],metadata_json=np.array(json.dumps(meta)))
    p.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    summary={**meta,'test_rmse_mm':(1000*np.sqrt(np.mean((result['mean'][te]-st['gnss'][te])**2,axis=0))).tolist(),
             'output':portable_path(p),'n_calibration':len(ca),'n_test':len(te)}
    print(json.dumps(summary,indent=2),flush=True)
    return p

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--event',default='meinong')
    ap.add_argument('--seed',type=int,default=1000)
    ap.add_argument('--active-size',type=int,default=400)
    ap.add_argument('--maxiter',type=int,default=100)
    ap.add_argument('--output')
    ap.add_argument('--published-stopping',action='store_true')
    a=ap.parse_args();run(a.event,a.seed,a.active_size,a.maxiter,a.output,a.published_stopping)
