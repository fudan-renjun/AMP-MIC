"""Original descriptive disulfide-association estimators.

Observed MIC is used only for retrospective error adjustment, never as a
predictor input. Cluster covariance uses the original finite-sample correction.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from patsy import dmatrix
FEATURES=['log_length','charge_density','hydrophobic_fraction','d_residue_fraction']

def design(d,spec,reference=None):
    reference=d if reference is None else reference
    x=pd.DataFrame({'intercept':np.ones(len(d)), 'recorded_disulfide':d.n_disulfide_bonds.gt(0).to_numpy(float)},index=d.index)
    if spec!='unadjusted':
        mu=reference.observed_log2_uM.mean();sd=reference.observed_log2_uM.std()
        z=(d.observed_log2_uM-mu)/sd
        if spec=='MIC_spline_plus_sequence':
            assert reference is d
            basis=dmatrix('cr(z, df=4) - 1',{'z':z},return_type='dataframe')
            for j in range(1,4):x['MIC_spline_'+str(j)]=basis.iloc[:,j].to_numpy()
        else:
            x['MIC_z']=z;x['MIC_z2']=z*z
    if 'sequence' in spec:
        for col in FEATURES:
            sd=reference[col].std()
            if sd>1e-10:x[col]=(d[col]-reference[col].mean())/sd
    return x

def fit_glm(d,spec,cluster='family_id',reference=None):
    x=design(d,spec,reference)
    fit=sm.GLM(d.bad.astype(float),x,family=sm.families.Binomial()).fit(maxiter=150)
    assert fit.converged and np.isfinite(fit.params).all()
    # Canonical Bernoulli-logit score/Hessian avoid statsmodels' generic
    # second-link-derivative expression (0 * inf at saturated fitted p=1).
    # This changes neither the fitted coefficients nor the probabilities.
    xx=x.to_numpy(float);pr=np.asarray(fit.fittedvalues);yy=d.bad.to_numpy(float)
    information=xx.T @ ((pr*(1-pr))[:,None]*xx)
    bread=np.linalg.inv(information)
    scores=pd.DataFrame((yy-pr)[:,None]*xx).groupby(np.asarray(d[cluster])).sum().to_numpy()
    n,kdim=xx.shape;ng=len(scores)
    covariance=(bread @ (scores.T@scores) @ bread)*(ng/(ng-1))*((n-1)/(n-kdim))
    assert np.isfinite(covariance).all() and (np.diag(covariance)>0).all()
    if spec=='unadjusted':
        check=sm.GLM(d.bad.astype(float),x,family=sm.families.Binomial()).fit(
            cov_type='cluster',cov_kwds={'groups':d[cluster]})
        assert np.allclose(covariance,check.cov_params(),rtol=1e-7,atol=1e-9)
    k='recorded_disulfide';b=float(fit.params[k]);se=float(np.sqrt(covariance[x.columns.get_loc(k),x.columns.get_loc(k)]))
    return dict(n=len(d),n_disulfide=int(d.n_disulfide_bonds.gt(0).sum()),n_clusters=d[cluster].nunique(),
                log_OR=b,cluster_SE=se,OR=float(np.exp(b)),CI_low=float(np.exp(b-1.96*se)),
                CI_high=float(np.exp(b+1.96*se)),p=float(2*norm.sf(abs(b/se))),converged=True,
                information_condition_number=float(np.linalg.cond(information)),
                numerical_inference_reliable=bool(np.linalg.cond(information)<1e8))

def associations(frame,base):
    d=frame.copy().reset_index(drop=True)
    for col in FEATURES:d[col]=base[col].to_numpy()
    d['bad']=(d.base_ET_prediction_log2_uM-d.observed_log2_uM).abs()>2+1e-9
    results=[];within=[]
    for sp,s in d.groupby('species'):
        single=s[~s.paper_units.str.contains('[|;]',regex=True)].copy()
        for scope,t,cluster in [('all_development',s,'family_id'),('single_source',single,'paper_units')]:
            for spec in ['unadjusted','MIC_quadratic','MIC_quadratic_plus_sequence','MIC_spline_plus_sequence']:
                results.append(dict(species=sp,scope=scope,specification=spec,cluster=cluster,**fit_glm(t,spec,cluster)))
        single['ss']=single.n_disulfide_bonds.gt(0)
        mixed=single.groupby('paper_units').ss.nunique().loc[lambda x:x.eq(2)].index
        m=single[single.paper_units.isin(mixed)].copy().reset_index(drop=True)
        x=design(m,'MIC_quadratic_plus_sequence').drop(columns='intercept')
        x=pd.concat([x,pd.get_dummies(m.outer_fold,prefix='fold',drop_first=True,dtype=float)],axis=1)
        xd=x-x.groupby(m.paper_units).transform('mean');xd=xd.loc[:,xd.pow(2).sum()>1e-10]
        yd=m.bad.astype(float)-m.bad.astype(float).groupby(m.paper_units).transform('mean')
        if np.linalg.matrix_rank(xd.to_numpy())!=xd.shape[1]:raise ValueError('Rank-deficient within-paper design')
        fit=sm.OLS(yd,xd).fit(cov_type='cluster',cov_kwds={'groups':m.family_id})
        n=len(m);rank=xd.shape[1];g=m.paper_units.nunique();k='recorded_disulfide'
        se=float(fit.bse[k])*np.sqrt((n-rank)/(n-rank-g));b=float(fit.params[k])
        within.append(dict(species=sp,n=n,n_disulfide=int(m.ss.sum()),n_mixed_papers=g,n_families=m.family_id.nunique(),risk_difference=b,cluster_SE=se,CI_low=b-1.96*se,CI_high=b+1.96*se,p=2*norm.sf(abs(b/se))))
    results=pd.DataFrame(results);within=pd.DataFrame(within)
    for scope,g in results.groupby('scope'):results.loc[g.index,'BH_q_over_12']=multipletests(g.p,method='fdr_bh')[1]
    within['BH_q_over_3']=multipletests(within.p,method='fdr_bh')[1]
    return results,within
