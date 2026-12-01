"""Validate real simulated graphs and ensure invalid inference cannot be released."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    rows=[];q=1-np.exp(-.5)
    for stage in ['2016-2018','2019-2021','2022-2024']:
        meta=json.loads((ROOT/'results/inference/inputs'/stage/'metadata.json').read_text())
        for mode in ['final','triadic']:
            base=ROOT/'results/inference'/stage/mode
            stats=pd.read_csv(base/'network_statistics.csv');scores=pd.read_csv(base/'score_samples.csv')
            assert len(stats)==len(scores)==256 and not stats[['chain','draw']].duplicated().any()
            assert set(stats.chain)==set(range(1,5)) and set(stats.draw)==set(range(1,65))
            assert np.isfinite(stats[meta['terms']].to_numpy()).all()
            status=json.loads((base/'inference_status.json').read_text())
            table=pd.read_csv(base/'coefficients_godambe.csv')
            protected=['std_error','wald_z','p_wald_two_sided','ci95_lower','ci95_upper']
            if not status['conditional_model_inference_valid']:assert table[protected].isna().all().all()
            max_error=0.
            for chain in range(1,5):
                for draw in [1,64]:
                    edges={tuple(e) for e in pd.read_csv(base/f'chain_{chain}/network_{draw:03d}.csv').to_numpy(int)}
                    out=defaultdict(set);inc=defaultdict(set)
                    for u,v in edges:
                        assert 1<=u<=meta['n'] and 1<=v<=meta['n'] and u!=v
                        out[u].add(v);inc[v].add(u)
                    own=[len(edges),np.exp(.5)*sum(1-q**len(out[u]&inc[v]) for u,v in edges),
                        np.exp(.5)*sum(1-q**len(x) for x in inc.values()),np.exp(.5)*sum(1-q**len(x) for x in out.values())]
                    stored=stats[(stats.chain==chain)&(stats.draw==draw)][meta['terms'][:4]].iloc[0].to_numpy()
                    error=float(np.max(np.abs(np.array(own)-stored)));max_error=max(error,max_error)
                    assert error<1e-6,(stage,mode,chain,draw,error)
            rows.append(dict(stage=stage,mode=mode,draws=256,actual_graphs_independently_rechecked=8,max_structural_statistic_absolute_error=max_error,inference_release_guard_pass=True))
    release=pd.read_csv(ROOT/'reports/inference/三阶段_正式推断发布表.csv')
    assert len(release)==54
    invalid=~release.conditional_model_inference_valid
    assert release.loc[invalid,['std_error','wald_z','p_wald_two_sided','ci95_lower','ci95_upper','p_holm_24_core_tests']].isna().all().all()
    for stage in release.stage.unique():
        expected=pd.read_csv(ROOT/'results/inference/inputs'/stage/'theta.csv').set_index('term').estimate
        actual=release[release.stage==stage].set_index('term').estimate.reindex(expected.index)
        assert np.max(np.abs(expected.to_numpy()-actual.to_numpy()))<1e-12
    result=dict(passed=True,source='actual retained full-network draws; no artificial networks',checks=rows,release_rows=len(release),formal_rows_released=int((~invalid).sum()))
    (ROOT/'reports/inference/output_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
