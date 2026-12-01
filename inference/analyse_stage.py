"""Godambe covariance and conditional Wald inference, gated by MCMC diagnostics."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import norm,rankdata,chi2
ROOT=Path(__file__).resolve().parents[1]

def split_rhat(x):
    chains,length=x.shape
    half=length//2
    if half<4:return float('nan')
    x=np.concatenate([x[:,:half],x[:,-half:]],axis=0)
    def rhat(values):
        w=np.var(values,axis=1,ddof=1).mean();b=half*np.var(values.mean(axis=1),ddof=1)
        if w<1e-30:return 1. if b<1e-30 else float('inf')
        return float(np.sqrt(((half-1)/half*w+b/half)/w))
    def z(v):return norm.ppf((rankdata(v.ravel(),method='average')-3/8)/(v.size+1/4)).reshape(v.shape)
    return max(rhat(z(x)),rhat(z(np.abs(x-np.median(x)))))

def main():
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--mode',default='final');a=p.parse_args()
    base=ROOT/'results/inference'/a.stage/a.mode
    meta=json.loads((ROOT/'results/inference/inputs'/a.stage/'metadata.json').read_text())
    theta=pd.read_csv(ROOT/'results/inference/inputs'/a.stage/'theta.csv')
    validity=json.loads((base/'score_validation.json').read_text())
    diagnostics=[]
    for name in ['network_statistics','score_samples']:
        data=pd.read_csv(base/(name+'.csv'))
        ess=pd.read_csv(base/(name+'_ess.csv')).set_index('variable')
        for variable in ess.index:
            matrix=data.pivot(index='chain',columns='draw',values=variable).to_numpy(float)
            rhat=split_rhat(matrix)
            diagnostics.append(dict(group=name,variable=variable,rhat_rank_split_folded=rhat,
                    effective_sample_size=ess.loc[variable,'ess'],constant=bool(ess.loc[variable,'constant'])))
    diagnostic=pd.DataFrame(diagnostics);diagnostic.to_csv(base/'mcmc_diagnostics.csv',index=False)
    stochastic=diagnostic[~diagnostic.constant]
    maxrhat=float(stochastic.rhat_rank_split_folded.max())
    miness=float(stochastic.effective_sample_size.min())
    mixing=bool(maxrhat<=1.05 and miness>=100 and np.isfinite(stochastic.rhat_rank_split_folded).all() and np.isfinite(stochastic.effective_sample_size).all())
    scores=pd.read_csv(base/'score_samples.csv');terms=list(theta.term);beta=theta.estimate.to_numpy()
    U=scores[terms].to_numpy(float);hs=np.load(base/'hessian_samples.npy');H=hs.mean(axis=0)
    B=np.cov(U,rowvar=False,ddof=1)
    Hscale=np.sqrt(np.maximum(np.diag(H),1e-300));normalized=H/Hscale[:,None]/Hscale[None,:]
    hcondition=float(np.linalg.cond(normalized))
    inv=np.linalg.inv(normalized)/Hscale[:,None]/Hscale[None,:]
    V=inv@B@inv.T;V=(V+V.T)/2
    eig=np.linalg.eigvalsh(V)
    se=np.sqrt(np.maximum(np.diag(V),0))
    covariance_ok=bool(hcondition<1e12 and np.isfinite(V).all() and np.all(se>0) and eig.min()>-1e-8*max(eig.max(),1.))
    score_ess=diagnostic[diagnostic.group=='score_samples'].set_index('variable').effective_sample_size.reindex(terms).to_numpy()
    meanU=U.mean(axis=0);mcse=U.std(axis=0,ddof=1)/np.sqrt(score_ess)
    centered=np.divide(meanU,mcse,out=np.full(len(terms),np.nan),where=mcse>0)
    maxcenter=float(np.nanmax(np.abs(centered)))
    score_centered=bool(maxcenter<=4.)
    enough=bool(len(U)>=256 and not validity['failures'] and len(U)==validity['networks'])
    monte_carlo_valid=bool(mixing and covariance_ok and score_centered and enough)
    pd.DataFrame(V,index=terms,columns=terms).to_csv(base/'godambe_covariance_candidate.csv')
    pd.DataFrame(dict(term=terms,mean_score=meanU,mcse_mean_score=mcse,score_mean_z=centered)).to_csv(base/'score_centering.csv',index=False)
    # GOF envelopes are simulation diagnostics, not refit-calibrated test p-values.
    observed=json.loads((base/'observed_topology.json').read_text())
    topology=pd.read_csv(base/'topology_samples.csv');gof=[]
    for metric,value in observed.items():
        v=topology[metric].to_numpy()
        lower,median,upper=np.quantile(v,[.025,.5,.975])
        tail=min(1.,2*min((1+np.sum(v<=value))/(len(v)+1),(1+np.sum(v>=value))/(len(v)+1)))
        gof.append(dict(metric=metric,observed=value,simulated_mean=float(v.mean()),median=median,
                        lower_95=lower,upper_95=upper,outside_95=bool(value<lower or value>upper),simulation_tail_area=tail))
    gof=pd.DataFrame(gof);gof['simulation_convergence_pass']=mixing;gof['interpretation']='model-based diagnostic envelope' if mixing else 'provisional only: unconverged chains';gof.to_csv(base/'gof_envelopes.csv',index=False)
    major=['edges','isolated_node_fraction','weak_component_count','largest_wcc_fraction','reciprocity','mean_path_largest_wcc_8_sources']
    major_fail=gof[gof.metric.isin(major)&gof.outside_95].metric.to_list()
    fit_acceptable=not major_fail
    publishable=bool(monte_carlo_valid and fit_acceptable)
    table=theta.copy();table.insert(0,'stage',a.stage)
    table['godambe_se_candidate']=se
    table['std_error']=se if monte_carlo_valid else np.nan
    z=beta/se
    table['wald_z']=z if monte_carlo_valid else np.nan
    table['p_wald_two_sided']=2*norm.sf(np.abs(z)) if monte_carlo_valid else np.nan
    table['ci95_lower']=beta-1.959963984540054*se if monte_carlo_valid else np.nan
    table['ci95_upper']=beta+1.959963984540054*se if monte_carlo_valid else np.nan
    table['conditional_model_inference_valid']=monte_carlo_valid
    table['paper_ready_mechanism_inference']=publishable
    table['rare_path_support']=False
    support=pd.read_csv(ROOT/'reports/六类通道样本支持.csv')
    for i,row in table.iterrows():
        if row.term.startswith('channel__'):
            _,sender,receiver=row.term.split('__');n=int(support[(support.stage==a.stage)&(support.channel==sender+'→'+receiver)].positive.iloc[0])
            table.loc[i,'positive_path_count']=n;table.loc[i,'rare_path_support']=n<10
    table.to_csv(base/'coefficients_godambe.csv',index=False)
    joints=[]
    for name,select in [('six_channels',[i for i,t in enumerate(terms) if t.startswith('channel__')]),('two_technical_relations',[i for i,t in enumerate(terms) if t in ['direct_share_std','bridge_share_std']])]:
        sub=V[np.ix_(select,select)];stat=float(beta[select]@np.linalg.solve(sub,beta[select]));df=len(select)
        joints.append(dict(stage=a.stage,test=name,df=df,wald_chi2=stat if monte_carlo_valid else np.nan,
                           p_value=chi2.sf(stat,df) if monte_carlo_valid else np.nan,conditional_model_inference_valid=monte_carlo_valid,
                           paper_ready_mechanism_inference=publishable))
    pd.DataFrame(joints).to_csv(base/'joint_wald_tests.csv',index=False)
    status=dict(stage=a.stage,mode=a.mode,simulated_networks=validity['networks'],valid_score_draws=len(U),
         max_rank_normalized_split_folded_rhat=maxrhat,min_effective_sample_size=miness,mixing_pass=mixing,
         covariance_pass=covariance_ok,scaled_hessian_condition=hcondition,
         max_score_centering_z=maxcenter,score_centering_pass=score_centered,enough_monte_carlo_samples=enough,
         conditional_model_inference_valid=monte_carlo_valid,major_gof_failures=major_fail,
         paper_ready_mechanism_inference=publishable,
         method='simulation-calibrated Godambe H^-1 Var(U) H^-1; repeated outcome-adaptive stratified dyad sampling',
         assumptions='fixed risk nodes, actor types, past technical profiles, geographic covariates and standardization; correct joint ERGM',
         thresholds=dict(rhat_max=1.05,ess_min=100,draws_min=256,score_centering_abs_z_max=4),
         notes='Candidate SE is not released as std_error/p if Monte Carlo validation fails; poor GOF separately blocks mechanism claims.')
    (base/'inference_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(status,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
