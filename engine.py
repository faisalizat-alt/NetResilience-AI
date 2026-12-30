"""Offline binary intrusion detection, fixed split, reproducible evaluation."""
import hashlib, io, time, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, average_precision_score)

SEED = 42
CAT = ['proto','service','state']
NUM = """dur spkts dpkts sbytes dbytes rate sttl dttl sload dload sloss dloss sinpkt dinpkt sjit djit swin stcpb dtcpb dwin tcprtt synack ackdat smean dmean trans_depth response_body_len ct_srv_src ct_state_ttl ct_dst_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm is_ftp_login ct_ftp_cmd ct_flw_http_mthd ct_src_ltm ct_srv_dst is_sm_ips_ports""".split()
FEATURES = CAT + NUM

def read_csv(raw):
    if len(raw)>100*1024**2: raise ValueError('CSV exceeds 100 MB')
    df=pd.read_csv(io.BytesIO(raw))
    df.columns=df.columns.str.strip().str.lower()
    if df.columns.duplicated().any(): raise ValueError('Duplicate column names')
    if not 0<len(df)<=300000: raise ValueError('Expected 1–300,000 records')
    return df

def features(df):
    missing=set(FEATURES)-set(df.columns)
    if missing: raise ValueError('Missing UNSW partition features: '+', '.join(sorted(missing)))
    x=df[FEATURES].copy()
    for c in CAT:
        x[c]=x[c].fillna('missing').astype(str)
        if x[c].nunique()>500: raise ValueError('Unexpected categorical cardinality: '+c)
    for c in NUM:
        raw=x[c]; x[c]=pd.to_numeric(raw,errors='coerce')
        if (raw.notna() & x[c].isna()).any(): raise ValueError('Non-numeric value in '+c)
        x[c]=x[c].replace([np.inf,-np.inf],np.nan)
    return x.astype({k:'float64' for k in NUM})

def labels(df):
    if 'label' not in df: raise ValueError('Labeled split must have label column')
    y=pd.to_numeric(df.label,errors='coerce')
    if not y.isin([0,1]).all() or y.nunique()!=2:
        raise ValueError('Each evaluation split must contain both binary classes (0 and 1)')
    return y.astype(int)

def pipeline(kind):
    prep=ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),NUM),
        ('category',OneHotEncoder(handle_unknown='ignore'),CAT)])
    clf=(LogisticRegression(max_iter=500,class_weight='balanced',random_state=SEED)
         if kind=='Logistic regression' else RandomForestClassifier(n_estimators=80,max_depth=18,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=2))
    if kind=='XGBoost':
        from xgboost import XGBClassifier
        clf=XGBClassifier(n_estimators=100,max_depth=5,learning_rate=.08,n_jobs=2,random_state=SEED,tree_method='hist')
    return Pipeline([('prep',prep),('model',clf)])

def score(y,p,threshold=.5):
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred),f1=f1_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),
        false_positive_rate=float(fp/(fp+tn)),roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def evaluate(train_raw,test_raw,source):
    if hashlib.sha256(train_raw).digest()==hashlib.sha256(test_raw).digest():
        raise ValueError('Train and test files must be different')
    train,test=read_csv(train_raw),read_csv(test_raw)
    x,z=features(train),features(test); y,v=labels(train),labels(test)
    # Strict feature-level overlap handling: remove exact duplicate test feature vectors from evaluation.
    h1=pd.util.hash_pandas_object(x,index=False)
    h2=pd.util.hash_pandas_object(z,index=False)
    keep=~h2.isin(h1)
    overlap=int((~keep).sum())
    z=z.loc[keep]; v=v.loc[keep]; test=test.loc[keep]
    if v.nunique()!=2: raise ValueError('Both classes required in test after overlap removal')
    result=dict(source=source,seed=SEED,threshold=.5,train_rows=len(x),test_input_rows=len(keep),
        test_rows=len(z),overlapping_test_rows_removed=overlap,
        train_sha256=hashlib.sha256(train_raw).hexdigest(),test_sha256=hashlib.sha256(test_raw).hexdigest(),
        train_attack_rows=int(y.sum()),test_attack_rows=int(v.sum()),versions={'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},models={})
    models={}; predictions={}
    for kind in ['Logistic regression','Random forest','XGBoost']:
        m=pipeline(kind); start=time.perf_counter(); m.fit(x,y); fit=time.perf_counter()-start
        start=time.perf_counter(); prob=m.predict_proba(z)[:,1]; elapsed=time.perf_counter()-start
        metrics=score(v,prob); metrics.update(fit_seconds=fit,batch_inference_seconds=elapsed,mean_batch_ms_per_row=1000*elapsed/len(z))
        result['models'][kind]=metrics;models[kind]=m;predictions[kind]=prob
    # Input order retained; no fabricated timestamps.
    rows=pd.DataFrame({'source_row':test.index+1,'actual_label':v.to_numpy()})
    if 'attack_cat' in test: rows['actual_category']=test.attack_cat.to_numpy()
    rows['risk_score']=predictions['Random forest']
    rows['alert']=(rows.risk_score>=.5).astype(int)
    return result,models,rows

def monitor(model,raw,threshold=.5):
    df=read_csv(raw); x=features(df); probability=model.predict_proba(x)[:,1]
    return pd.DataFrame({'source_row':np.arange(1,len(df)+1),'risk_score':probability,
        'alert':(probability>=threshold).astype(int),
        'action':np.where(probability>=threshold,'Review authorized flow context','Continue routine monitoring')})

def synthetic(seed,n):
    """Artificial feature records exclusively for software smoke testing."""
    r=np.random.default_rng(seed); y=r.binomial(1,.42,n)
    df=pd.DataFrame({c:r.lognormal(1+.45*y,1.2,n) for c in NUM})
    df['proto']=r.choice(['tcp','udp','icmp'],n);df['service']=r.choice(['http','dns','-'],n)
    df['state']=r.choice(['FIN','CON','INT'],n)
    df['label']=y;df['attack_cat']=np.where(y,'Synthetic anomaly','Normal')
    return df.to_csv(index=False).encode()
