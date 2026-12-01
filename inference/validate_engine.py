from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate_networks import Score,ROOT
rows=[]
for stage in ['2016-2018','2019-2021','2022-2024']:
    engine=Score(stage);source=ROOT/'results/main_observed'/('period_'+stage.replace('-','_'))
    d=pd.read_csv(source/'dyads.csv')
    graph={tuple(map(int,e)) for e in pd.read_csv(engine.path/'edges.csv').to_numpy()}
    X,y,w=engine.design(graph,42+int(stage[:4]))
    expected=d[engine.terms].to_numpy(float)
    error=float(np.max(np.abs(X-expected)))
    assert error<1e-8 and np.array_equal(y,d.edge) and np.allclose(w,d.sample_weight,rtol=1e-12)
    assert engine.terms==list(pd.read_csv(engine.path/'theta.csv').term)
    rows.append(dict(stage=stage,actual_dyads=len(d),max_design_error=error,labels_identical=True,weights_identical=True,passed=True))
(ROOT/'results/inference/engine_validation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
