"""Recreate the normal-only anomaly experiment. Run demo.py to generate synthetic inputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from engine import score

FEATURES='dur spkts dpkts sbytes dbytes rate sttl dttl'.split()

def errors(model,X):
    return (model.predict(X)-X)**2

def main():
    train,test=[pd.read_csv('demo_data/'+k+'.csv') for k in ['training','testing']]
    assert train.label.eq(0).all() and set(test.label)=={0,1}
    fit,cal=train_test_split(train,test_size=.20,random_state=42)
    scale=StandardScaler().fit(np.log1p(fit[FEATURES]))
    x,c,z=[scale.transform(np.log1p(d[FEATURES])) for d in (fit,cal,test)]
    forest=IsolationForest(n_estimators=150,random_state=42).fit(x)
    net=MLPRegressor(hidden_layer_sizes=(12,3,12),activation='tanh',random_state=42,
        early_stopping=True,max_iter=400).fit(x,x)
    results=Path('results'); results.mkdir(exist_ok=True)
    overlap=pd.MultiIndex.from_frame(test[FEATURES]).isin(pd.MultiIndex.from_frame(train[FEATURES]))
    info=dict(fit=len(x),calibration=len(c),test=len(z),matching_vectors=int(overlap.sum()),models={})
    rows=test[['id','category','label']].copy()
    rows['category']=rows.category.replace({'Reconnaiss':'Reconnaissance'})
    rows['matched']=overlap.astype(int)
    err=errors(net,z)
    rows['largest_error']=np.array(FEATURES)[err.argmax(axis=1)]
    for name,base,p in [('Forest',-forest.score_samples(c),-forest.score_samples(z)),
                        ('Autoencoder',errors(net,c).mean(axis=1),err.mean(axis=1))]:
        cuts={str(q):float(np.percentile(base,q)) for q in [90,95,97,99,99.5]}
        info['models'][name]=dict(cuts=cuts,metrics=score(test.label,p,cuts['99']))
        rows[name]=p
    rows.to_csv(results/'scores.csv',index=False)
    (results/'study.json').write_text(json.dumps(info,indent=2))
    print('Synthetic software demo',info)
    np.savez_compressed(results/'weights.npz',mean=scale.mean_,scale=scale.scale_,
        **{'W'+str(i):v for i,v in enumerate(net.coefs_)},
        **{'b'+str(i):v for i,v in enumerate(net.intercepts_)})
    np.savez_compressed(results/'forest.npz',**{f'tree{i}':np.column_stack(
        [t.tree_.children_left,t.tree_.children_right,t.tree_.feature,t.tree_.threshold,t.tree_.n_node_samples])
        for i,t in enumerate(forest.estimators_)})
if __name__=='__main__': main()
