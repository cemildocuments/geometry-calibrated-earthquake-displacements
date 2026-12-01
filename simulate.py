#!/usr/bin/env python3
"""Okada half-space experiments with known latent truth and noisy reference targets."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
from pathlib import Path
import sys,json,time,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from okada_wrapper import dc3dwrapper
sys.path.insert(0,str(Path(__file__).parent/'src'))
from geometry_calibration import fit_predict,calibrate_regions,metrics,score_components
from aggregation import aggregate_runs
ROOT=Path(__file__).resolve().parent
SOURCES={'strike_slip':(345.,85.,1.,0.),'dip_slip':(30.,40.,0.,1.),'oblique':(315.,65.,.7,.7)}

def displacement(x,kind):
    strike,dip,ss,ds=SOURCES[kind];a=np.deg2rad(strike)
    local=np.column_stack([np.sin(a)*x[:,0]+np.cos(a)*x[:,1],-np.cos(a)*x[:,0]+np.sin(a)*x[:,1]])
    out=[]
    for xx,yy in local:
        code,u,grad=dc3dwrapper(2/3,[xx,yy,0.],3.,dip,[-15.,15.],[-12.,0.],[ss,ds,0.])
        if code: raise RuntimeError(f'Okada status {code}')
        out.append([np.sin(a)*u[0]-np.cos(a)*u[1],np.cos(a)*u[0]+np.sin(a)*u[1],u[2]])
    return np.asarray(out)

def field(x,rng,scale=18.):
    w=rng.normal(size=(48,2))/scale;b=rng.uniform(0,2*np.pi,48);coef=rng.normal(size=48)
    f=np.cos(x@w.T+b)@coef/np.sqrt(24)
    return (f-f.mean())/max(f.std(),1e-8)

def make_population(kind,noise,seed,n=120):
    rng=np.random.default_rng(seed);x=rng.uniform(-60,60,(n,2));u=displacement(x,kind)
    theta=np.deg2rad(37)+.045*x[:,0]/60;heading=np.deg2rad(13)
    la=np.column_stack([-np.sin(theta)*np.cos(heading),-np.sin(theta)*np.sin(heading),np.cos(theta)])
    td=np.deg2rad(41)-.035*x[:,0]/60
    ld=np.column_stack([np.sin(td)*np.cos(heading),-np.sin(td)*np.sin(heading),np.cos(td)])
    look=np.stack([la,ld],axis=1);los=np.einsum('nij,nj->ni',look,u)
    if noise=='gaussian':error=rng.normal(0,.01,los.shape)
    else:
        error=np.column_stack([.01*field(x,rng),.01*field(x,rng)])+rng.normal(0,.002,los.shape)
        if noise=='cycle_slip':
            center=rng.uniform(-25,25,2);bad=np.linalg.norm(x-center,axis=1)<15
            error[bad,0]+=.0277*rng.choice([-1,1])
    # Datum planes are deliberately unknown to the fitting routine.
    error+=np.column_stack([.008+.006*x[:,0]/60,-.012+.004*x[:,1]/60])
    los+=error
    sig=np.broadcast_to([.001,.001,.004],u.shape).copy()
    g=u+rng.normal(size=u.shape)*sig
    return {'xy_km':x,'look':look,'los':los,'gnss':g,'gnss_sigma':sig,
            'los_sigma':np.full_like(los,.003),'truth':u}

def one(job):
    kind,noise,rep=job;seed=20000+1000*list(SOURCES).index(kind)+100*['gaussian','atmosphere','cycle_slip'].index(noise)+rep
    with threadpool_limits(limits=1):
        d=make_population(kind,noise,seed);rng=np.random.default_rng(seed+100000)
        idx=rng.permutation(len(d['gnss']));tr=idx[:48];ca=idx[48:96];te=idx[96:]
        p=fit_predict(d,tr);reg=calibrate_regions(p,d['gnss'],ca,.1)
        _,ro,rn=score_components(p,d['truth'])
        rows=[]
        for name,v in reg.items():
            r={'source':kind,'noise':noise,'seed':seed,'method':name,'n_test':24,'n_train':48,'n_cal':48};r.update(metrics(p.mean[te],d['gnss'][te],v['halfwidth'][te],v['inside'][te]))
            r['latent_envelope_coverage']=float(np.mean(np.all(np.abs(d['truth'][te]-p.mean[te])<=v['halfwidth'][te],axis=1)))
            r['latent_rmse_vector_mm']=float(1000*np.sqrt(np.mean(np.sum((d['truth'][te]-p.mean[te])**2,axis=1))))
            if name=='OAC-product':r['latent_set_coverage']=float(np.mean(np.maximum(ro[te],rn[te])<=v['q']))
            rows.append(r)
        proj=p.mean-p.null*np.sum(p.null*p.mean,axis=1)[:,None]+p.null*np.sum(p.null*p.gp_only,axis=1)[:,None]
        north_gp=p.gp_only.copy()
        eu=np.linalg.solve(d['look'][:,:,[0,2]],p.corrected_los-d['look'][:,:,1]*north_gp[:,1,None])
        north_gp[:,0]=eu[:,0];north_gp[:,2]=eu[:,1]
        for name,mu in [('Zero-North',p.zero_n),('Reference-GP',p.gp_only),('Projected-reference-GP',proj),('North-constrained-GP',north_gp)]:
            r={'source':kind,'noise':noise,'seed':seed,'method':name,'n_test':24,'n_train':48,'n_cal':48,'latent_rmse_vector_mm':float(1000*np.sqrt(np.mean(np.sum((d['truth'][te]-mu[te])**2,axis=1))))}
            rows.append(r)
        if rep==0:
            np.savez_compressed(ROOT/'results'/f'simulation_{kind}_{noise}.npz',**d,train=tr,cal=ca,test=te,mean=p.mean,halfwidth=reg['OAC-product']['halfwidth'])
        rows[0]['_gp_optimizer']=p.gp_diagnostics
        return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=100);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    jobs=[(s,n,r) for s in SOURCES for n in ['gaussian','atmosphere','cycle_slip'] for r in range(args.repeats)]
    start=time.perf_counter();rows=[];diagnostics=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(one,jobs)):
            diagnostics.append(dict(source=r[0]['source'],noise=r[0]['noise'],seed=r[0]['seed'],models=r[0].pop('_gp_optimizer')))
            rows.extend(r)
            if (i+1)%100==0:print(f'{i+1}/{len(jobs)} simulations',flush=True)
    (ROOT/'results/simulation_optimizer_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/simulation_runs.csv',index=False)
    aggregate_runs(df,['source','noise','method']).to_csv(ROOT/'results/simulation_summary.csv',index=False)
    (ROOT/'results/simulation_execution.json').write_text(json.dumps({'repeats':args.repeats,'workers':args.workers,'wall_seconds':time.perf_counter()-start,'sources':SOURCES,'n_population':120,'n_train':48,'n_cal':48,'n_test':24,'depth_km':3,'along_strike_km':[-15,15],'updip_km':[-12,0],'poisson_ratio':.25},indent=2))
    print(df.groupby('method')[['joint_coverage','width_east_mm','width_north_mm','width_up_mm','latent_rmse_vector_mm']].mean().to_string())
if __name__=='__main__':main()
