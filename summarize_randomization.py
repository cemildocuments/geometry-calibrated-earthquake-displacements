#!/usr/bin/env python3
"""Paired Monte Carlo precision for fixed-network random role assignments.

The split is the unit. These approximate t intervals describe numerical
precision of means over fresh role assignments, not event generalization,
independent-station inference or correction of post-result analysis choices.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(__file__).resolve().parent


def paired_interval(left,right,scale=1.,squared=False):
    a,b=left.align(right,join='inner')
    if not a.index.is_unique or not b.index.is_unique:raise ValueError('Duplicate split identifiers')
    if not a.index.equals(left.index) or not b.index.equals(right.index):raise ValueError('Unmatched splits')
    x=a.to_numpy(float);y=b.to_numpy(float)
    good=np.isfinite(x)&np.isfinite(y)
    x=x[good];y=y[good]
    if squared:x=x*x;y=y*y
    d=(x-y)*scale;n=len(d)
    if n<2:raise ValueError('At least two finite paired assignments are required')
    mean=float(np.mean(d));se=float(np.std(d,ddof=1)/np.sqrt(n));half=float(t.ppf(.975,n-1)*se)
    return dict(n_pairs=n,n_excluded=int(len(good)-n),mean_difference=mean,mc_standard_error=se,lower95=mean-half,upper95=mean+half)


def main():
    rows=[]
    primary=pd.read_csv(ROOT/'results/primary_runs.csv');primary=primary[primary['mode']=='random']
    contrasts=[('Aligned-ellipsoid','Formal-Gaussian','joint_coverage',100,False,'percentage points'),
        ('Aligned-ellipsoid','Isotropic-ball','width_east_mm',1,False,'mm'),
        ('Aligned-ellipsoid','Isotropic-ball','width_up_mm',1,False,'mm'),
        ('Aligned-ellipsoid','Isotropic-ball','width_north_mm',1,False,'mm'),
        ('Aligned-ellipsoid','Cartesian-max','joint_coverage',100,False,'percentage points'),
        ('Aligned-ellipsoid','North-constrained-GP','rmse_vector_mm',1,True,'mm^2')]
    for event,g in primary.groupby('dataset'):
        for left,right,metric,scale,square,unit in contrasts:
            a=g[g.method==left].set_index('seed')[metric].sort_index();b=g[g.method==right].set_index('seed')[metric].sort_index()
            rows.append(dict(experiment='primary_random',dataset=event,left=left,right=right,metric='vector_MSE' if square else metric,unit=unit,**paired_interval(a,b,scale,square)))
    for event in ['meinong','ridgecrest']:
        f=ROOT/'results'/f'gentoo_{event}_published_runs.csv'
        if not f.exists():continue
        g=pd.read_csv(f)
        for method in ['Gentoo-formal','Gentoo-calibrated-ellipse','Gentoo-calibrated-box']:
            for metric,scale,square,unit in [('joint_coverage',100,False,'percentage points'),('width_up_mm',1,False,'mm'),('rmse_vector_mm',1,True,'mm^2')]:
                a=g[(g.method==method)&(g.active_size==1200)].set_index('seed')[metric].sort_index()
                b=g[(g.method==method)&(g.active_size==400)].set_index('seed')[metric].sort_index()
                rows.append(dict(experiment='gentoo_budget',dataset=event,left=method+'_1200',right=method+'_400',metric='vector_MSE' if square else metric,unit=unit,**paired_interval(a,b,scale,square)))
    f=ROOT/'results/directional_runs.csv'
    if f.exists():
        data=pd.read_csv(f);data=data[data['mode']=='random']
        for (event,direction),g in data.groupby(['dataset','direction']):
            for method in ['OAC-hull','Aligned-ellipsoid','OAC-product']:
                for metric,scale,unit in [('width_mm',1,'mm'),('projection_coverage',100,'percentage points')]:
                    a=g[g.method==method].set_index('seed')[metric].sort_index();b=g[g.method=='Cartesian-max'].set_index('seed')[metric].sort_index()
                    rows.append(dict(experiment='directional_random',dataset=event,left=method,right='Cartesian-max',direction=direction,metric=metric,unit=unit,**paired_interval(a,b,scale)))
    pd.DataFrame(rows).to_csv(ROOT/'results/randomization_intervals.csv',index=False)
    (ROOT/'results/randomization_intervals.json').write_text(json.dumps(dict(interval='mean paired difference +/- t_(R-1,0.975)*sd(difference)/sqrt(R)',
        population='Fixed station network; independently drawn random role assignments',confidence=.95,
        limitations=['Approximate Monte Carlo precision, not across-earthquake inference','No independent-station binomial intervals','No multiplicity or post-result-selection adjustment','No spatial-mode or single8000-run intervals'],rows=rows),indent=2)+'\n')
    print(pd.DataFrame(rows).query("experiment=='primary_random' or (experiment=='gentoo_budget' and metric=='joint_coverage')").to_string(index=False))
if __name__=='__main__':main()
