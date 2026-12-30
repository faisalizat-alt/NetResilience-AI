"""Research-only queue. Truth labels are used solely in the audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def queue(rows, percentile='99', info=None):
    if info is None:
        info=json.loads(Path('results/study.json').read_text())
    a,b=[rows[k]/info['models'][k]['cuts'][str(percentile)] for k in ('Autoencoder','Forest')]
    result=rows.copy()
    result['votes']=(a>=1).astype(int)+(b>=1).astype(int)
    result['tier']=result.votes.map({2:'Dual flag',1:'Single flag',0:'Unflagged'})
    result['tie_break']=np.minimum(a,b)
    return result.sort_values(['votes','tie_break'],ascending=False,kind='stable')

def audit(rows,info):
    records=[]
    for sample,data in [('all',rows),('no_fit_or_calibration_matches',rows.loc[rows.matched==0])]:
        for p in info['models']['Autoencoder']['cuts']:
            r=queue(data,p,info)
            a,b=[r[k]>=info['models'][k]['cuts'][p] for k in ('Autoencoder','Forest')]
            truth=r.label.eq(1)
            for name,mask in [('Autoencoder',a),('Forest',b),('Dual flag',a&b),('Either flag',a|b)]:
                tp,fp,fn,tn=[int(z.sum()) for z in (mask&truth,mask&~truth,~mask&truth,~mask&~truth)]
                records.append(dict(sample=sample,percentile=p,rule=name,tp=tp,fp=fp,fn=fn,tn=tn,
                recall=tp/(tp+fn) if tp+fn else None,fpr=fp/(fp+tn) if fp+tn else None))
    return pd.DataFrame(records)
if __name__=='__main__':
    import sys
    from predict import predict
    if len(sys.argv)>1:
        Path('private').mkdir(exist_ok=True)
        queue(predict(pd.read_csv(sys.argv[1]))).to_csv('private/queue.csv',index=False)
    else:
        data=pd.read_csv('results/scores.csv')
        audit(data,json.loads(Path('results/study.json').read_text())).to_csv('results/comparison.csv',index=False)
