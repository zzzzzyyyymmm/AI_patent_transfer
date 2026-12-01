"""Export exactly the fitted model to compact full-network Statnet inputs."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit_ai_transfer_ergm import load_model_input,history_state,load_hierarchy,feature_sets
from revision_common import digest
ROOT=Path(__file__).resolve().parents[1]
EXOG=feature_sets()[3][1][4:]
EXOG=[x for x in EXOG if x not in ['sender_type_missing','receiver_type_missing']]

def main():
    model=ROOT/'results/main_observed';out=ROOT/'results/inference/inputs';out.mkdir(parents=True,exist_ok=True)
    m=json.loads((model/'run_manifest.json').read_text())
    for name,h in m['outputs'].items():assert digest(model/name)==h,name
    data=load_model_input(ROOT/'data/cleaned_2011_2024',ROOT/'sorting_hierarchy.xlsx')
    l2,l3=load_hierarchy(ROOT/'sorting_hierarchy.xlsx')
    for start,end in [(2016,2018),(2019,2021),(2022,2024)]:
        label=f'{start}-{end}';source=model/f'period_{start}_{end}';target=out/label;target.mkdir(exist_ok=True)
        nodes=pd.read_csv(source/'risk_nodes.csv').fillna('');names=list(nodes.actor);idx={a:i+1 for i,a in enumerate(names)}
        profiles,outs,ins,hist=history_state(data,start)
        active=[a for a in names if profiles.get(a)];aidx={a:i+1 for i,a in enumerate(active)};k=len(active)
        tags=sorted({t for a in active for t in profiles[a]});tidx={t:i for i,t in enumerate(tags)}
        w=np.zeros((k,len(tags)))
        for i,a in enumerate(active):
            total=sum(profiles[a].values())
            for t,v in profiles[a].items():w[i,tidx[t]]=v/total
        presence=w>0;bridge=np.zeros_like(w)
        for t,j in tidx.items():
            kind,tag=t.split('::',1)
            if kind=='L3':
                parent=l3[tag]
                siblings=[v for key,v in tidx.items() if key.startswith('L3::') and l3[key.split('::',1)[1]]==parent]
                bridge[:,j]=presence[:,siblings].any(axis=1)&(~presence[:,j])
        params=json.loads((source/'scaling.json').read_text())
        zzero=[]
        for variable,indicator in [('direct',presence),('bridge',bridge)]:
            raw=w@indicator.T
            p=params[variable+'_share'];zero=0.
            if p['winsorized']:raw=np.clip(raw,p['lower'],p['upper']);zero=float(np.clip(0,p['lower'],p['upper']))
            matrix=(raw-p['mean'])/p['std'] if not p['zero_variance'] else np.zeros_like(raw)
            zzero.append((zero-p['mean'])/p['std'] if not p['zero_variance'] else 0.)
            matrix.astype('<f8').tofile(target/f'{variable}.bin')
        nodes['id']=np.arange(1,len(nodes)+1)
        nodes['type_code']=nodes.actor_type.map({'企业':1,'学校':2,'科研单位':3}).fillna(0).astype(int)
        provinces={p:i+1 for i,p in enumerate(sorted(set(nodes.province)-{''}))}
        nodes['province_code']=nodes.province.map(provinces).fillna(0).astype(int)
        nodes['out_stock']=nodes.actor.map(outs).fillna(0.);nodes['in_stock']=nodes.actor.map(ins).fillna(0.)
        nodes['active_id']=nodes.actor.map(aidx).fillna(0).astype(int)
        nodes.to_csv(target/'nodes.csv',index=False,encoding='utf-8')
        edges=pd.read_csv(source/'positive_edges.csv')
        numeric=np.column_stack([edges.sender.map(idx),edges.receiver.map(idx)]).astype(int)
        pd.DataFrame(numeric,columns=['tail','head']).to_csv(target/'edges.csv',index=False)
        history=[(idx[a],idx[b]) for a,b in hist if a in idx and b in idx and a!=b]
        pd.DataFrame(history,columns=['tail','head']).to_csv(target/'history_edges.csv',index=False)
        dyads=pd.read_csv(source/'dyads.csv');coefs=pd.read_csv(source/'coefficients.csv')
        coefs=coefs[(coefs.model=='Model3')&(coefs.status=='estimated')]
        terms=list(coefs.term);theta=coefs.estimate.to_numpy(float)
        assert terms[:4]==['edges_term','gwesp_term','gwidegree_term','gwodegree_term'] and terms[4:]==EXOG
        coef_map=dict(zip(terms,theta))
        pd.DataFrame({'term':terms,'estimate':theta}).to_csv(target/'theta.csv',index=False)
        # Validate compressed exogenous arrays against every actual sampled dyad.
        a=dyads.sender.map(idx).to_numpy(int)-1;b=dyads.receiver.map(idx).to_numpy(int)-1
        aa=nodes.active_id.to_numpy(int)[a]-1;bb=nodes.active_id.to_numpy(int)[b]-1;mask=(aa>=0)&(bb>=0)
        max_errors={}
        for j,var in enumerate(['direct','bridge']):
            matrix=np.memmap(target/f'{var}.bin',dtype='<f8',mode='r',shape=(k,k))
            values=np.full(len(a),zzero[j]);values[mask]=matrix[aa[mask],bb[mask]]
            err=float(np.max(np.abs(values-dyads[f'{var}_share_std'])))
            assert err<1e-8,(label,var,err);max_errors[var]=err
        expected=dyads.loc[dyads.edge==1,terms[4:]].sum().to_list()
        import networkx as nx
        g=nx.DiGraph();g.add_nodes_from(range(1,len(nodes)+1));g.add_edges_from(numeric)
        q=1-np.exp(-.5);esps=[len(set(g.successors(a))&set(g.predecessors(b))) for a,b in g.edges()]
        observed=[len(edges),float(np.exp(.5)*np.sum(1-q**np.array(esps))),
                  float(np.exp(.5)*sum(1-q**d for a,d in g.in_degree())),float(np.exp(.5)*sum(1-q**d for a,d in g.out_degree())),*expected]
        checks=dyads.groupby('edge',sort=True).head(8).copy()
        checks['tail']=checks.sender.map(idx);checks['head']=checks.receiver.map(idx)
        checks[['tail','head','edge',*terms]].to_csv(target/'toggle_checks.csv',index=False)
        meta=dict(stage=label,n=len(nodes),k=k,terms=terms,exogenous_terms=EXOG,zero_standardized=zzero,
                  observed_statistics=observed,degree_decay=.5,esp_decay=.5,negative_ratio=5,history_share=.25,
                  matrix_max_errors=max_errors,source_run_manifest=digest(model/'run_manifest.json'),
                  conditioning='fixed observed node set, stage types, geography, pre-stage history, and scaling',
                  matrix_dtype='little_endian_float64_row_major')
        (target/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'[EXPORTED] {label} n={len(nodes)} historical_active={k}, errors={max_errors}',flush=True)
        del w,presence,bridge,raw,matrix
if __name__=='__main__':main()
