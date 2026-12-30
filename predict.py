"""Offline inference from numeric arrays. No model pickle or network connection."""
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np
from study import FEATURES

def length(n):
    a=np.maximum(2,n)
    return np.where(n<2,0,np.where(n==2,1,2*(np.log(a-1)+np.euler_gamma)-2*(a-1)/a))

def predict(df):
    x=df[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x<0).any(): raise ValueError('Expected finite nonnegative flows')
    w=np.load('results/weights.npz',allow_pickle=False)
    z=(np.log1p(x)-w['mean'])/w['scale']
    v=z
    for i in range(4):
        v=v@w['W'+str(i)]+w['b'+str(i)]
        if i<3: v=np.tanh(v)
    e=(v-z)**2
    depth=np.zeros(len(z))
    a=z.astype('float32')
    with np.load('results/forest.npz',allow_pickle=False) as forest:
        for key in forest:
            tree=forest[key]
            node=np.zeros(len(z),dtype=int)
            while True:
                idx=np.flatnonzero(tree[node,0]>=0)
                if not len(idx): break
                r=tree[node[idx]]
                node[idx]=np.where(a[idx,r[:,2].astype(int)]<=r[:,3],r[:,0],r[:,1]).astype(int)
                depth[idx]+=1
            depth+=length(tree[node,4])
        risk=2**(-depth/(len(forest)*length(256)))
    out=pd.DataFrame(dict(row=np.arange(1,len(z)+1),Autoencoder=e.mean(axis=1),Forest=risk,
        largest_error=np.array(FEATURES)[e.argmax(axis=1)]))
    for name,m in json.loads(Path('results/study.json').read_text())['models'].items():
        out[name+'_flag']=out[name]>=m['cuts']['99']
    return out

if __name__=='__main__':
    Path('private').mkdir(exist_ok=True)
    predict(pd.read_csv(sys.argv[1])).to_csv('private/review.csv',index=False)
