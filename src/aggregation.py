"""Pool test-station evaluations; retain runs for randomization diagnostics."""
import numpy as np
import pandas as pd

def aggregate_runs(df, keys):
    rows=[]
    for key,g in df.groupby(keys,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        out=dict(zip(keys,key));w=g.get('n_test',pd.Series(np.ones(len(g)),index=g.index)).to_numpy(float)
        out['n_runs']=len(g);out['n_test_evaluations']=float(w.sum())
        for col in g.select_dtypes(include=np.number).columns:
            if col in keys:continue
            v=g[col].to_numpy(float);good=~np.isnan(v)
            if not good.any():out[col]=np.nan;continue
            ww=w[good];vv=v[good]
            if 'rmse_' in col:out[col]=float(np.sqrt(np.average(vv**2,weights=ww)))
            elif col in ['seed','fit_seconds','q','n_train','n_cal','n_test']:
                out[col]=float(np.mean(vv))
            else:out[col]=float(np.average(vv,weights=ww))
        if 'wrong_any' in out and 'certificate_any' in out:
            out['wrong_conditional']=out['wrong_any']/out['certificate_any'] if out['certificate_any']>0 else np.nan
        rows.append(out)
    return pd.DataFrame(rows)
