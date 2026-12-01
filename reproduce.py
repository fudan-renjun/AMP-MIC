"""Command-line entry point. Run python 00_README.py for scope and examples."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
from training import load_records,refit_oof,TREE_MODELS
from features import feature_matrices
from analysis import metrics,primary_intervals,persistence,signed_correlations,structural_pairs,right_censored_status,TEN

def save_metadata(out,inputs,action):
    versions={}
    for name in ['numpy','pandas','scipy','scikit-learn','statsmodels','patsy','threadpoolctl']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='not installed'
    report=dict(action=action,python=platform.python_version(),packages=versions,
        inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        scope='Inspected development data; fixed family folds; no untouched internal test',
        limitations='Curation, ESM encoding, nested model selection and retrospective rule discovery are not rerun by this compact package.')
    (out/'run_metadata.json').write_text(json.dumps(report,indent=2),encoding='utf8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['analyse','train'])
    p.add_argument('--tables',type=Path,required=True,help='Supplementary Data_CSV directory')
    p.add_argument('--output',type=Path,required=True,help='New output directory, outside the code/data directories')
    p.add_argument('--models',nargs='+',choices=TREE_MODELS,default=['base_ET'])
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--tree-oof',type=Path,help='Optional complete tree OOF file for ten-configuration analysis')
    args=p.parse_args();tables=args.tables.resolve();out=args.output.resolve();code=Path(__file__).resolve().parent
    if out.exists():raise FileExistsError('Choose a new output directory; existing results are never overwritten')
    if out==code or code in out.parents or out==tables or tables in out.parents:
        raise ValueError('Output must be outside the code and input directories')
    inputs=[]
    def read(name):
        path=tables/(name+'.csv');inputs.append(path)
        return pd.read_csv(path)
    src=tables/'S1b_Records_OOF.csv';d=load_records(src);inputs.append(src)
    base,topology=feature_matrices(d)
    out.mkdir(parents=True)
    if args.action=='train':
        result,audit=refit_oof(d,base,topology,tuple(args.models),args.jobs)
        # Do not carry historical candidate columns into a file presented as retrained.
        keep=[c for c in result if not c.endswith('_prediction_log2_uM') or
              c in [n+'_prediction_log2_uM' for n in ['median']+args.models]]
        result=result[keep];result.to_csv(out/'tree_oof.csv',index=False)
        audit.to_csv(out/'outer_split_audit.csv',index=False)
        metrics(result).to_csv(out/'refitted_metrics.csv',index=False)
        comparisons=[]
        for name in ['median']+args.models:
            col=name+'_prediction_log2_uM'
            if col in d:
                delta=abs(result[col]-d[col])
                comparisons.append(dict(model=name,max_absolute_prediction_difference=delta.max(),n_above_1e_minus_8=int(delta.gt(1e-8).sum())))
        pd.DataFrame(comparisons).to_csv(out/'comparison_with_supplied_predictions.csv',index=False)
    else:
        from error_statistics import associations
        metrics(d).to_csv(out/'model_metrics.csv',index=False)
        primary_intervals(d).to_csv(out/'primary_intervals.csv',index=False)
        entities,patterns=persistence(d);entities.to_csv(out/'matched_entities.csv',index=False)
        patterns.to_csv(out/'failure_patterns.csv',index=False)
        threshold_rows=[]
        for threshold in [1,2,3]:
            e,_=persistence(d,threshold=threshold)
            threshold_rows.append(dict(absolute_log2_error_threshold=threshold,fold_error=2**threshold,
                **{key:int(e.n_failing_targets.eq(i).sum()) for i,key in enumerate(['no_target','one_target','two_targets','all_three'])}))
        pd.DataFrame(threshold_rows).to_csv(out/'threshold_sensitivity.csv',index=False)
        signed_correlations(d).to_csv(out/'signed_correlations.csv',index=False)
        adjusted,within=associations(d,base)
        adjusted.to_csv(out/'disulfide_associations.csv',index=False);within.to_csv(out/'within_paper.csv',index=False)
        pairs=structural_pairs(read('S8_Structural_pairs'));pairs.to_csv(out/'verified_structural_pairs.csv',index=False)
        bladesin=read('S10e_Bladesin')
        bladesin['recalculated_status']=[right_censored_status(a,b) for a,b in zip(bladesin.lower_bound_uM,bladesin.predicted_uM)]
        bladesin['recalculated_fold_error_bound']=bladesin.lower_bound_uM/bladesin.predicted_uM
        bladesin.to_csv(out/'bladesin_bound_check.csv',index=False)
        assay=read('S10f_Assay_pairs')
        mask=assay.both_numeric_points.astype(str).str.lower().isin(['true','1'])
        rows=[]
        for sp,s in assay[mask].groupby('species'):
            e=abs(np.log2(s.point_ug_ml_high/s.point_ug_ml_standard))
            rows.append(dict(species=sp,n=len(s),n_differing_over_fourfold=int(e.gt(2).sum()),median_fold_difference=np.median(2**e)))
        pd.DataFrame(rows).to_csv(out/'assay_phase_pairs.csv',index=False)
        if args.tree_oof:
            t=load_records(args.tree_oof);inputs.append(args.tree_oof)
            keys=['entity_id','species'];joined=d.merge(t,on=keys,suffixes=('','_tree'),validate='one_to_one')
            if len(joined)!=len(d):raise ValueError('Incomplete tree predictions')
            for c in ['observed_log2_uM','outer_fold','family_id']:
                if not np.array_equal(joined[c],joined[c+'_tree']):raise ValueError('Tree predictions use different labels/folds')
            for model in TEN[6:]:joined[model+'_prediction_log2_uM']=joined[model+'_prediction_log2_uM_tree'] if model+'_prediction_log2_uM_tree' in joined else joined[model+'_prediction_log2_uM']
            e,c=persistence(joined,models=TEN);e.to_csv(out/'ten_configuration_entities.csv',index=False);c.to_csv(out/'ten_configuration_patterns.csv',index=False)
        else:
            # Audit the supplied selected cases without presenting them as rediscovered.
            cases=read('S5c_Common_ten_configs')
            e,c=persistence(cases,models=TEN)
            e.to_csv(out/'supplied_ten_configuration_case_check.csv',index=False)
    save_metadata(out,inputs,args.action)
    print(f'Completed {args.action}: {out}',flush=True)

if __name__=='__main__':main()
