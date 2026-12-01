"""Recalculate manuscript endpoints from record-level supplementary data."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr

SIX=('base_ET','topology_ET','esm_only_ridge100','esm_chem_ridge100',
     'esm_chem_ridge1000','esm_chem_svr4')
TEN=SIX+('topology_tail2','topology_tail4','topology_expand125','topology_expand150')

def metrics(d):
    rows=[]
    for sp,s in d.groupby('species'):
        y=s.observed_log2_uM.to_numpy(float)
        for col in s.filter(regex='_prediction_log2_uM$'):
            p=s[col].to_numpy(float);e=p-y
            if not np.isfinite(p).all():raise ValueError(f'Missing predictions: {col}')
            valid=np.std(y)>1e-12 and np.std(p)>1e-12
            rows.append(dict(species=sp,model=col.removesuffix('_prediction_log2_uM'),n=len(y),
                MAE_log2=np.mean(abs(e)),RMSE_log2=np.sqrt(np.mean(e**2)),
                within_2fold=np.mean(abs(e)<=1),within_4fold=np.mean(abs(e)<=2),
                signed_bias_log2=np.mean(e),PCC=pearsonr(y,p).statistic if valid else np.nan,
                Spearman=spearmanr(y,p).statistic if valid else np.nan))
    return pd.DataFrame(rows)

def primary_intervals(d):
    """Original family-bootstrap order, RNG, tolerance and 2,000 replicates."""
    rng=np.random.default_rng(20261126);rows=[]
    for sp in ['EC','PA','SA']:
        s=d[d.species.eq(sp)];e=s.base_ET_prediction_log2_uM-s.observed_log2_uM
        med=abs(s.median_prediction_log2_uM-s.observed_log2_uM)
        a=pd.DataFrame(dict(family=s.family_id,n=1.,ae=abs(e),se=e**2,
            hit2=(abs(e)<=1+1e-9).astype(float),hit4=(abs(e)<=2+1e-9).astype(float),
            median_ae=med,median_hit2=(med<=1+1e-9).astype(float))).groupby('family').sum()
        weights=rng.multinomial(len(a),np.ones(len(a))/len(a),size=2000)
        z=weights@a.to_numpy(float);total=a.sum().to_numpy(float)
        def values(z):
            n=z[...,0]
            return {'MAE_log2':z[...,1]/n,'RMSE_log2':np.sqrt(z[...,2]/n),
                'within_2fold':z[...,3]/n,'within_4fold':z[...,4]/n,
                'MAE_gain_over_median':(z[...,5]-z[...,1])/n,
                'within_2fold_change_vs_median':(z[...,3]-z[...,6])/n}
        for key,b in values(z).items():
            low,high=np.quantile(b,[.025,.975])
            rows.append(dict(species=sp,metric=key,estimate=values(total)[key],
                CI95_low=low,CI95_high=high,n=len(s),n_families=len(a)))
    return pd.DataFrame(rows)

def persistence(d,models=SIX,threshold=2.):
    cols=[m+'_prediction_log2_uM' for m in models]
    if set(cols)-set(d):raise ValueError('Persistence requires complete prediction columns')
    ids=d.groupby('entity_id').species.nunique().loc[lambda x:x.eq(3)].index
    s=d[d.entity_id.isin(ids)].copy()
    p=s[cols].to_numpy(float)
    if not np.isfinite(p).all():raise ValueError('Incomplete configuration predictions')
    s['bad']=(abs(p-s.observed_log2_uM.to_numpy()[:,None])>threshold).all(axis=1)
    wide=s.pivot(index='entity_id',columns='species',values='bad')[['SA','EC','PA']]
    family=s.drop_duplicates('entity_id').set_index('entity_id').family_id
    entities=pd.DataFrame({'entity_id':wide.index,'family_id':family.loc[wide.index].to_numpy(),
        'pattern':['+'.join(np.array(['SA','EC','PA'])[x]) if x.any() else 'none' for x in wide.to_numpy()],
        'n_failing_targets':wide.sum(axis=1).to_numpy()})
    counts=entities.groupby('pattern').agg(n=('entity_id','size'),n_families=('family_id','nunique')).reset_index()
    return entities,counts

def signed_correlations(d):
    ids=d.groupby('entity_id').species.nunique().loc[lambda x:x.eq(3)].index
    s=d[d.entity_id.isin(ids)].copy();s['error']=s.topology_ET_prediction_log2_uM-s.observed_log2_uM
    for sp,g in s.groupby('species'):
        y=g.observed_log2_uM.to_numpy();x=np.column_stack([np.ones(len(g)),y,y*y])
        s.loc[g.index,'adjusted']=g.error.to_numpy()-x@np.linalg.lstsq(x,g.error.to_numpy(),rcond=None)[0]
    rows=[]
    for kind in ['error','adjusted']:
        wide=s.pivot(index='entity_id',columns='species',values=kind)
        for a,b in itertools.combinations(['SA','EC','PA'],2):
            rows.append(dict(kind=kind,pair=a+'_'+b,r=pearsonr(wide[a],wide[b]).statistic))
    return pd.DataFrame(rows)

def structural_pairs(pairs):
    mask=pairs.primary_verified.astype(str).str.lower().isin(['true','1'])
    s=pairs[mask].copy()
    for prefix in ['primary','base_ET','topology_ET']:
        a=s[prefix+'_linear_ug_ml'].to_numpy(float);b=s[prefix+'_bonded_ug_ml'].to_numpy(float)
        if not (np.isfinite(a).all() and np.isfinite(b).all() and (a>0).all() and (b>0).all()):
            raise ValueError('Verified pair lacks positive measured/predicted mass MIC')
        s[prefix+'_recalculated_delta']=np.log2(b/a)
    s['large_measured_contrast']=abs(s.primary_recalculated_delta)>=2-1e-9
    s['base_change_under_twofold']=abs(s.base_ET_recalculated_delta)<1
    s['topology_change_under_twofold']=abs(s.topology_ET_recalculated_delta)<1
    return s

def right_censored_status(lower,prediction):
    """For observed MIC > lower: a lower bound never proves agreement."""
    if not np.isfinite([lower,prediction]).all() or min(lower,prediction)<=0:
        raise ValueError('Bounds and predictions must be positive and finite')
    return 'definitely_error_gt_fourfold' if prediction<=lower/4 else 'unresolved'
