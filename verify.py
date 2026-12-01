"""Check recalculated scientific endpoints against supplementary tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import right_censored_status
from training import load_records,purged_split

def compare(actual,expected,keys,columns,tolerance=1e-8):
    if actual.duplicated(keys).any() or expected.duplicated(keys).any():raise AssertionError('Duplicate comparison keys')
    a=actual.set_index(keys).sort_index();e=expected.set_index(keys).sort_index()
    if not a.index.equals(e.index):raise AssertionError(f'Mismatched rows for {keys}')
    np.testing.assert_allclose(a[columns].to_numpy(float),e[columns].to_numpy(float),rtol=tolerance,atol=tolerance,equal_nan=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tables',type=Path,required=True);p.add_argument('--results',type=Path,required=True);args=p.parse_args()
    read=lambda folder,name:pd.read_csv(folder/(name+'.csv'))
    d=load_records(args.tables/'S1b_Records_OOF.csv')
    if len(d)!=9516 or d.entity_id.nunique()!=5675:raise AssertionError('Not the manuscript cohort')
    audit=[]
    for sp in ['EC','PA','SA']:
        for fold in range(5):audit.append(purged_split(d,sp,fold)[2])
    compare(pd.DataFrame(audit),read(args.tables,'S2a_Outer_splits'),['species','outer_fold'],
        ['n_possible_train','n_train_after_paper_purge','n_internal_test','excluded_for_shared_paper'])
    invalid=d.copy();train,test,_=purged_split(d,'EC',0)
    invalid.loc[train[0],'family_id']=invalid.loc[test[0],'family_id']
    try:purged_split(invalid,'EC',0)
    except ValueError:pass
    else:raise AssertionError('Family leakage was accepted')
    compare(read(args.results,'model_metrics'),read(args.tables,'S3a_Model_metrics'),['species','model'],
        ['n','MAE_log2','RMSE_log2','within_2fold','within_4fold','PCC','Spearman'])
    compare(read(args.results,'primary_intervals'),read(args.tables,'S3d_Metric_uncertainty'),['species','metric'],['estimate','CI95_low','CI95_high'])
    compare(read(args.results,'failure_patterns'),read(args.tables,'S5b_Failure_patterns'),['pattern'],['n','n_families'])
    compare(read(args.results,'threshold_sensitivity'),read(args.tables,'S6a_Error_thresholds'),['fold_error'],['no_target','one_target','two_targets','all_three'])
    compare(read(args.results,'disulfide_associations'),read(args.tables,'S7a_Disulfide_adjustment'),['species','scope','specification'],['OR','CI_low','CI_high','p','BH_q_over_12'],1e-6)
    compare(read(args.results,'within_paper'),read(args.tables,'S7b_Within_paper'),['species'],['n','risk_difference','CI_low','CI_high','p'],1e-6)
    correlations=read(args.results,'signed_correlations')
    correlations['kind']=correlations.kind.map({'error':'raw_signed_error','adjusted':'after_quadratic_observed_MIC_adjustment'})
    compare(correlations,read(args.tables,'S5d_Residual_correlations'),['kind','pair'],['r'])
    assay=read(args.results,'assay_phase_pairs').set_index('species')
    np.testing.assert_allclose(assay.loc[['EC','SA'],['n','n_differing_over_fourfold','median_fold_difference']],[[20,15,5.],[11,5,3.2]])
    bladesin=read(args.results,'bladesin_bound_check')
    if len(bladesin)!=6 or not bladesin.recalculated_status.eq('definitely_error_gt_fourfold').all():raise AssertionError('Bladesin bound check failed')
    ten=args.results/'ten_configuration_entities.csv'
    if ten.exists():
        cases=pd.read_csv(ten);common=cases[cases.n_failing_targets.eq(3)]
        if len(cases)!=949 or len(common)!=14 or common.family_id.nunique()!=9:raise AssertionError('Ten-configuration intersection differs')
    pairs=read(args.results,'verified_structural_pairs')
    if len(pairs)!=17 or pairs.large_measured_contrast.sum()!=4:raise AssertionError('Structural-pair counts differ')
    large=pairs[pairs.large_measured_contrast]
    if not (large.base_change_under_twofold.all() and large.topology_change_under_twofold.all()):raise AssertionError('Structural contrasts differ')
    if right_censored_status(64,16)!='definitely_error_gt_fourfold':raise AssertionError('Strict bound at equality')
    if right_censored_status(64,24)!='unresolved':raise AssertionError('Bound incorrectly treated as a point')
    for bad in [0,-1,np.nan]:
        try:right_censored_status(64,bad)
        except ValueError:pass
        else:raise AssertionError('Invalid MIC accepted')
    print('PASS: metrics, bootstrap intervals, persistence, thresholds, adjusted associations, within-paper estimates, correlations, literature pairs, structural contrasts, split separation and censoring checks.')

if __name__=='__main__':main()
