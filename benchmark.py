"""Run both supervised baselines and normal-only triage on supplied labeled splits."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from engine import read_csv,evaluate
from study import FEATURES,errors,IsolationForest,MLPRegressor,StandardScaler,train_test_split
from triage import audit,queue

def run(a,b,out):
    tr,te=Path(a).read_bytes(),Path(b).read_bytes()
    train,test=read_csv(tr),read_csv(te)
    normal=train.loc[train.label.eq(0),FEATURES]
    if len(normal)<100:raise ValueError('Expected at least 100 normal training rows')
    for x in [train,test]:
        v=x[FEATURES].to_numpy(dtype=float)
        if not np.isfinite(v).all() or (v<0).any():raise ValueError('Invalid eight-feature inputs')
    report,_,_=evaluate(tr,te,'Supplied labeled CSV pair. Verify provenance and split sizes before interpretation.')
    fit,cal=train_test_split(normal,test_size=.20,random_state=42)
    sc=StandardScaler().fit(np.log1p(fit))
    x,c,z=[sc.transform(np.log1p(d[FEATURES])) for d in (fit,cal,test)]
    f=IsolationForest(n_estimators=150,random_state=42).fit(x)
    n=MLPRegressor(hidden_layer_sizes=(12,3,12),activation='tanh',random_state=42,early_stopping=True,max_iter=400).fit(x,x)
    e=errors(n,z)
    s=pd.DataFrame(dict(row=np.arange(len(test))+1,label=test.label,largest_error=np.array(FEATURES)[e.argmax(axis=1)]))
    s['matched']=pd.MultiIndex.from_frame(test[FEATURES]).isin(pd.MultiIndex.from_frame(normal)).astype(int)
    info=dict(autoencoder_iterations=int(n.n_iter_),iteration_limit_reached=bool(n.n_iter_>=n.max_iter),fit=len(x),calibration=len(c),matching_vectors=int(s.matched.sum()),models={})
    for name,base,val in [('Forest',-f.score_samples(c),-f.score_samples(z)),('Autoencoder',errors(n,c).mean(axis=1),e.mean(axis=1))]:
        cuts={str(p):float(np.percentile(base,p)) for p in [90,95,97,99,99.5]}
        if min(cuts.values())<=0:raise ValueError('Degenerate calibration distribution')
        info['models'][name]={'cuts':cuts}
        s[name]=val
    folder=Path(out)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'run.json').write_text(json.dumps(dict(supervised=report,anomaly=info),indent=2))
    audit(s,info).to_csv(folder/'comparison.csv',index=False)
    queue(s,info=info).to_csv(folder/'review.csv',index=False)
    print('Completed',len(train),'training and',len(test),'testing records. See',folder)
if __name__=='__main__':
    if len(sys.argv)!=4:sys.exit('python benchmark.py TRAIN.csv TEST.csv NEW_OUTPUT_FOLDER')
    run(*sys.argv[1:])
