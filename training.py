"""Fixed tree models on the published family folds, with citation purging.

No feature/parameter selection is performed here. The historical ESM and nested
selection experiments are evaluated from supplied OOF predictions, not refitted
by this compact implementation. Reusing published folds is intentional: making
new folds after excluding records would change the experiment.
"""
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

TREE_MODELS=('base_ET','topology_ET','topology_tail2','topology_tail4',
             'topology_expand125','topology_expand150')

def load_records(path):
    # The supplementary CSV stores the original binary-float values as decimal
    # text. Round-trip parsing prevents one-ULP label changes that can affect
    # regression-tree tie-breaking, despite negligible changes in label values.
    d=pd.read_csv(path,float_precision='round_trip')
    required={'entity_id','species','observed_log2_uM','sequence','family_id',
              'outer_fold','paper_units','simple_head_tail_cycle'}
    if required-set(d):raise ValueError(f'Missing fields: {sorted(required-set(d))}')
    if d.duplicated(['entity_id','species']).any():raise ValueError('Duplicate entity–strain records')
    if d[list(required)].isna().any().any():raise ValueError('Missing identity, target or split fields')
    if not d.species.isin(['EC','PA','SA']).all():raise ValueError('Unknown target strain')
    if not np.isfinite(d.observed_log2_uM).all():raise ValueError('Non-finite point targets')
    if d.paper_units.str.contains('UNRESOLVED',case=False).any():raise ValueError('Unresolved sources must be excluded')
    if not d.outer_fold.isin(range(5)).all():raise ValueError('Expected fold numbers 0–4')
    if d.groupby('family_id').outer_fold.nunique().max()!=1:raise ValueError('Family split across folds')
    for col in ['family_id','outer_fold','sequence']:
        if d.groupby('entity_id')[col].nunique().max()!=1:raise ValueError(f'Inconsistent {col} across targets')
    return d.sort_values(['entity_id','species']).reset_index(drop=True)

def paper_sets(d):
    result=[set(re.split(r'[|;]',v))- {''} for v in d.paper_units]
    if not all(result):raise ValueError('Empty publication identifiers')
    return result

def purged_split(d,species,fold):
    test=np.flatnonzero(d.species.eq(species)&d.outer_fold.eq(fold))
    candidate=np.flatnonzero(d.species.eq(species)&d.outer_fold.ne(fold))
    papers=paper_sets(d);forbidden=set().union(*(papers[i] for i in test))
    train=np.array([i for i in candidate if not papers[i]&forbidden],dtype=int)
    if not len(test) or not len(train):raise ValueError('Empty training or evaluation fold')
    if set(d.family_id.iloc[train])&set(d.family_id.iloc[test]):raise ValueError('Family leakage')
    if set().union(*(papers[i] for i in train))&forbidden:raise ValueError('Source leakage')
    return train,test,dict(species=species,outer_fold=fold,n_possible_train=len(candidate),
        n_train_after_paper_purge=len(train),n_internal_test=len(test),
        excluded_for_shared_paper=len(candidate)-len(train),overlapping_entities=0,
        overlapping_families=0,overlapping_source_identifiers=0)

def estimator(jobs=1):
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
        ExtraTreesRegressor(n_estimators=192,min_samples_leaf=2,max_features=.6,
                            n_jobs=jobs,random_state=20261120))

def refit_oof(d,base,topology,models=('base_ET',),jobs=1):
    if set(models)-set(TREE_MODELS):raise ValueError('Unknown tree configuration')
    banks={'base_ET':base.to_numpy(float),'topology_ET':np.column_stack([base,topology])}
    y=d.observed_log2_uM.to_numpy(float)
    predictions={name:np.full(len(d),np.nan) for name in ('median',)+tuple(models)};audit=[]
    for sp in ['SA','EC','PA']:
        for fold in range(5):
            train,test,info=purged_split(d,sp,fold);audit.append(info)
            center=np.median(y[train]);predictions['median'][test]=center
            needed=set(models)
            if any(n.startswith('topology_expand') for n in needed):needed.add('topology_ET')
            fitted={}
            for name in sorted(needed):
                if name.startswith('topology_expand'):continue
                x=banks['base_ET' if name=='base_ET' else 'topology_ET']
                kwargs={}
                if name.startswith('topology_tail'):
                    lo,hi=np.quantile(y[train],[.2,.8])
                    kwargs['extratreesregressor__sample_weight']=np.where((y[train]<=lo)|(y[train]>=hi),float(name[-1]),1.)
                with threadpool_limits(limits=2):
                    fitted[name]=estimator(jobs).fit(x[train],y[train],**kwargs).predict(x[test])
            for name in models:
                if name.startswith('topology_expand'):
                    factor={'topology_expand125':1.25,'topology_expand150':1.5}[name]
                    p=center+factor*(fitted['topology_ET']-center)
                else:p=fitted[name]
                predictions[name][test]=p
            print(f'{sp} fold {fold}: train={len(train)}, evaluation={len(test)}',flush=True)
    result=d.copy()
    for name,p in predictions.items():
        if not np.isfinite(p).all():raise ValueError('Incomplete OOF predictions')
        result[name+'_prediction_log2_uM']=p
    return result,pd.DataFrame(audit)
