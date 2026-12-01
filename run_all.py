#!/usr/bin/env python3
"""Run the recorded experiment configurations through explicit subprocesses."""
from pathlib import Path
import argparse,json,os,shlex,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
STAGES=['verify','prepare','tests','primary','simulation','levels','sensitivity','directions','gentoo','gentoo_balanced','published','perturbation','matched_datum','summaries','uncertainty']
THREAD_KEYS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS')

def commands(stage,c,force):
    if stage=='verify':return [(['verify_sources.py'],1)]
    if stage=='prepare':return [(['prepare_data.py','--event',name],1) for name in [*c['datasets'],'meinong_radius1','ridgecrest_geometry_domain']]
    if stage=='tests':return [(['tests/'+name],1) for name in ['test_geometry.py','test_norm_family.py','test_gentoo_isolation.py','test_guarantee_scope.py','test_directional_support.py']]
    if stage=='primary':return [(['run_experiments.py','--datasets',*c['datasets'],'--repeats',str(c['primary_repeats']),'--workers',str(c['base_workers']),'--tag','primary'],1)]
    if stage=='simulation':return [(['simulate.py','--repeats',str(c['simulation_repeats_per_scenario']),'--workers',str(c['base_workers'])],1)]
    if stage=='levels':return [(['evaluate_levels.py','--repeats',str(c['level_repeats']),'--workers',str(c['base_workers'])],1)]
    if stage=='sensitivity':return [(['run_experiments.py','--datasets','ridgecrest_geometry_domain','meinong_radius1','--repeats',str(c['sensitivity_repeats']),'--workers',str(min(c['base_workers'],4)),'--tag','sampling_sensitivity'],1)]
    if stage=='directions':return [(['evaluate_directions.py','--datasets',*c['datasets'],'--repeats',str(c['directional_repeats']),'--workers',str(c['base_workers'])],1)]
    if stage=='matched_datum':return [(['matched_datum.py','--datasets',*c['datasets'],'--start-seed',str(c['gentoo_start_seed']),'--count',str(c['matched_datum_count']),'--active-size',str(c['matched_datum_active_size']),'--maxiter',str(c['gentoo_maxiter']),'--workers',str(c['gentoo_workers'])],1)]
    if stage=='uncertainty':return [(['summarize_randomization.py'],1)]
    if stage in ['gentoo','gentoo_balanced','published']:
        out=[]
        repeated=stage!='published'
        maxiter=c['gentoo_maxiter'] if stage=='gentoo' else c['gentoo_balanced_maxiter'] if stage=='gentoo_balanced' else c['published_maxiter']
        for event in c['datasets']:
            budgets=c['gentoo_active_sizes'] if repeated else [c['published_active_budget']]
            for budget in budgets:
                cmd=['src/run_gentoo_baselines.py','--event',event,'--active-size',str(budget),
                    '--start-seed',str(c['gentoo_start_seed'] if repeated else c['published_seed']),
                    '--count',str(c['gentoo_count'] if repeated else 1),
                    '--workers',str(c['gentoo_workers'] if repeated else 1),
                    '--maxiter',str(maxiter)]
                if stage in ['gentoo','published']:cmd.append('--published-stopping')
                if force:cmd.append('--force')
                out.append((cmd,1 if repeated else c.get('published_blas_threads_by_event',{}).get(event,c['published_blas_threads'])))
        return out
    if stage=='perturbation':return [(['los_perturbation.py','--datasets',*c['datasets'],'--start-seed',str(c['perturbation_start_seed']),
        '--count',str(c['perturbation_count']),'--workers',str(c['perturbation_workers']),
        '--active-size',str(c['perturbation_active_size']),'--maxiter',str(c['perturbation_maxiter']),
        '--amplitudes-mm',*map(str,c['perturbation_amplitudes_mm'])],1)]
    if stage=='summaries':return [(['src/summarize_gentoo.py','--event',event],1) for event in c['datasets']]
    raise ValueError(stage)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/reproduction.json')
    ap.add_argument('--stages',nargs='+',choices=STAGES,default=STAGES)
    ap.add_argument('--workers',type=int,help='Override base experiment process count')
    ap.add_argument('--force-gentoo',action='store_true',help='Recompute the included Gentoo prediction caches')
    ap.add_argument('--dry-run',action='store_true',help='Print commands and resource settings without running them')
    args=ap.parse_args();config=json.loads(args.config.read_text())
    if args.workers is not None:config['base_workers']=args.workers
    if config['base_workers']<1:ap.error('--workers must be positive')
    if not args.dry_run:(ROOT/'results').mkdir(exist_ok=True)
    reports=[];start=time.perf_counter()
    for stage in args.stages:
        for cmd,threads in commands(stage,config,args.force_gentoo):
            full=[sys.executable,*cmd]
            print(f'[{stage}; numerical threads={threads}] {shlex.join(full)}',flush=True)
            if args.dry_run:continue
            env=os.environ.copy()
            for name in THREAD_KEYS:env[name]=str(threads)
            t=time.perf_counter();subprocess.run(full,cwd=ROOT,env=env,check=True)
            reports.append(dict(stage=stage,command=cmd,numerical_threads=threads,wall_seconds=time.perf_counter()-t))
    if not args.dry_run:
        stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
        output=ROOT/'results'/f'reproduction_{stamp}.json'
        output.write_text(json.dumps(dict(config=config,stages=args.stages,force_gentoo=args.force_gentoo,
            wall_seconds=time.perf_counter()-start,commands=reports),indent=2)+'\n')
        print(f'Execution record: {output}')
if __name__=='__main__':main()
