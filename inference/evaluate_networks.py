"""Full-network diagnostics and Godambe score ingredients, fixed observed covariates.

The inverse-probability dyad sampling design is repeated for every network draw.
No dyads are treated as independent networks, and no observed adjacency is reused
as the simulated structural statistic.
"""
from pathlib import Path
import argparse,json,sys
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,shortest_path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit_ai_transfer_ergm import sample_negative_dyads,make_gwesp_change
ROOT=Path(__file__).resolve().parents[1]
DEG_BINS=[0,1,2,3,4,5,10,20,np.inf]

def topology(edges,n,seed):
    arr=np.array(sorted(edges),dtype=int).reshape(-1,2)
    m=len(arr);out=np.bincount(arr[:,0],minlength=n+1)[1:] if m else np.zeros(n,int)
    inc=np.bincount(arr[:,1],minlength=n+1)[1:] if m else np.zeros(n,int)
    A=coo_matrix((np.ones(m), (arr[:,0]-1,arr[:,1]-1)),shape=(n,n)).tocsr()
    U=(A+A.T).astype(bool).tocsr()
    count,labels=connected_components(U,directed=False)
    sizes=np.bincount(labels);largest=np.flatnonzero(labels==np.argmax(sizes))
    meanpath=0.
    if len(largest)>1:
        sub=U[largest][:,largest]
        sources=np.random.default_rng(seed).choice(len(largest),min(8,len(largest)),replace=False)
        distances=shortest_path(sub,directed=False,unweighted=True,indices=sources)
        valid=np.isfinite(distances)&(distances>0)
        meanpath=float(distances[valid].mean()) if valid.any() else 0.
    outn=defaultdict(set);inn=defaultdict(set)
    for a,b in edges:outn[a].add(b);inn[b].add(a)
    esp=np.array([len(outn[a]&inn[b]) for a,b in edges])
    metrics=dict(edges=m,isolated_node_fraction=float(((out+inc)==0).mean()),
         weak_component_count=int(count),largest_wcc_fraction=float(len(largest)/n),
         reciprocity=float(A.multiply(A.T).sum()/m) if m else 0.,
         mean_path_largest_wcc_8_sources=meanpath,
         max_indegree=int(inc.max()),max_outdegree=int(out.max()))
    for prefix,values in [('indegree',inc),('outdegree',out)]:
        counts=np.histogram(values,bins=DEG_BINS)[0]/n
        for name,value in zip(['0','1','2','3','4','5_9','10_19','20_plus'],counts):metrics[f'{prefix}_fraction_{name}']=float(value)
    for v in range(5):metrics[f'otp_esp_fraction_{v}']=float((esp==v).mean()) if m else 0.
    metrics['otp_esp_fraction_5_plus']=float((esp>=5).mean()) if m else 0.
    return metrics

class Score:
    def __init__(self,stage):
        self.path=ROOT/'results/inference/inputs'/stage
        self.meta=json.loads((self.path/'metadata.json').read_text())
        self.nodes=pd.read_csv(self.path/'nodes.csv').fillna('')
        self.n=self.meta['n'];self.k=self.meta['k']
        self.terms=self.meta['terms'];self.theta=pd.read_csv(self.path/'theta.csv')['estimate'].to_numpy()
        self.history=Counter({tuple(map(int,e)):1 for e in pd.read_csv(self.path/'history_edges.csv').to_numpy()})
        self.arrays={name:np.r_[0,self.nodes[col].to_numpy()] for name,col in [('type','type_code'),('province','province_code'),('outstock','out_stock'),('instock','in_stock'),('active','active_id')]}
        self.direct=np.memmap(self.path/'direct.bin',dtype='<f8',mode='r',shape=(self.k,self.k))
        self.bridge=np.memmap(self.path/'bridge.bin',dtype='<f8',mode='r',shape=(self.k,self.k))
    def design(self,edges,seed):
        positive=sorted(edges);m=len(positive)
        if not m:raise ValueError('empty simulated network: outcome-adaptive MPLE sampling/refit undefined')
        negatives,summary=sample_negative_dyads(list(range(1,self.n+1)),edges,self.history,m*5,np.random.default_rng(seed),.25)
        pairs=np.array(positive+[e for e,w,s,pi in negatives],dtype=int)
        tail,head=pairs.T;y=np.r_[np.ones(m),np.zeros(len(negatives))]
        weights=np.r_[np.ones(m),[w for e,w,s,pi in negatives]]
        X=np.zeros((len(y),18));X[:,0]=1
        change=make_gwesp_change(edges,.5)
        X[:,1]=np.fromiter((change(int(a),int(b)) for a,b in pairs),dtype=float,count=len(pairs))
        pdges=np.array(positive,dtype=int)
        ideg=np.bincount(pdges[:,1],minlength=self.n+1);odeg=np.bincount(pdges[:,0],minlength=self.n+1)
        q=1-np.exp(-.5);X[:,2]=q**(ideg[head]-y);X[:,3]=q**(odeg[tail]-y)
        types=self.arrays['type'];province=self.arrays['province'];active=self.arrays['active']
        for j,(a,b) in enumerate([(1,2),(2,1),(1,3),(3,1),(2,3),(3,2)]):X[:,4+j]=(types[tail]==a)&(types[head]==b)
        X[:,10]=(province[tail]>0)&(province[tail]==province[head]);X[:,11]=(province[tail]>0)&(province[head]>0)
        X[:,12]=self.arrays['outstock'][tail];X[:,13]=self.arrays['instock'][head]
        X[:,14]=active[tail]>0;X[:,15]=active[head]>0
        ai=active[tail].astype(int)-1;aj=active[head].astype(int)-1;both=(ai>=0)&(aj>=0)
        for j,matrix in enumerate([self.direct,self.bridge]):
            X[:,16+j]=self.meta['zero_standardized'][j]
            X[both,16+j]=matrix[ai[both],aj[both]]
        return X,y,weights
    def ingredients(self,edges,seed,verify=False):
        X,y,w=self.design(edges,seed);mu=expit(X@self.theta)
        U=X.T@(w*(y-mu));H=X.T@((w*mu*(1-mu))[:,None]*X)
        error=None
        if verify:
            numeric=np.empty_like(H);eps=1e-6
            for j in range(len(self.theta)):
                step=np.zeros(len(self.theta));step[j]=eps
                up=X.T@(w*(y-expit(X@(self.theta+step))))
                low=X.T@(w*(y-expit(X@(self.theta-step))))
                numeric[:,j]=-(up-low)/(2*eps)
            error=float(np.linalg.norm(numeric-H)/max(np.linalg.norm(H),1.))
            if error>1e-5:raise ValueError(f'Hessian finite-difference mismatch {error}')
        return U,H,error

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('--mode',default='final');a=parser.parse_args()
    base=ROOT/'results/inference'/a.stage/a.mode
    assert json.loads((base/'simulation_complete.json').read_text())['completed']
    s=Score(a.stage);rows=[];scores=[];hessians=[];failures=[];verification=None
    observed={tuple(map(int,e)) for e in pd.read_csv(s.path/'edges.csv').to_numpy()}
    (base/'observed_topology.json').write_text(json.dumps(topology(observed,s.n,20261201),indent=2),encoding='utf-8')
    for chain in range(1,5):
        files=sorted((base/f'chain_{chain}').glob('network_*.csv'))
        for number,path in enumerate(files,1):
            el=pd.read_csv(path).iloc[:,:2].to_numpy(int);edges={tuple(map(int,e)) for e in el}
            if len(edges)!=len(el) or any(a==b or a<1 or b>s.n for a,b in edges):raise ValueError('invalid simulated edge list')
            seed=20261201+chain*10000+number+int(a.stage[:4])
            metrics=topology(edges,s.n,seed);rows.append(dict(chain=chain,draw=number,**metrics))
            try:
                U,H,error=s.ingredients(edges,seed,verify=verification is None)
                if error is not None:verification=error
                scores.append(dict(chain=chain,draw=number,**dict(zip(s.terms,U))))
                hessians.append(H)
            except (ValueError,np.linalg.LinAlgError) as exc:
                failures.append(dict(chain=chain,draw=number,error=str(exc)))
            if number%8==0:
                print(f'[SCORED] {a.stage} {a.mode} chain={chain} draw={number}',flush=True)
        pd.DataFrame(rows).to_csv(base/'topology_samples.csv',index=False)
        pd.DataFrame(scores).to_csv(base/'score_samples.csv',index=False)
        np.save(base/'hessian_samples.npy',np.array(hessians))
    (base/'score_validation.json').write_text(json.dumps(dict(stage=a.stage,networks=len(rows),valid_scores=len(scores),failures=failures,
        hessian_relative_finite_difference_error=verification,method='outcome-adaptive inverse-probability weighted MPLE score; fixed observed preprocessing',
        repeated_sampling_design=dict(positive='all',negative_ratio=5,history_share=.25)),indent=2),encoding='utf-8')
    print(f'[DONE] {a.stage}: {len(rows)} networks, {len(scores)} valid score vectors',flush=True)
if __name__=='__main__':main()
