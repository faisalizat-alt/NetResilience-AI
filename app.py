import json, hashlib
import pandas as pd
import streamlit as st
from engine import evaluate, monitor, synthetic
st.set_page_config(page_title='NetResilience Lab',page_icon='🛡️',layout='wide')
st.title('NetResilience Lab')
st.caption('Offline AI intrusion detection • research prototype • binary flow classification')
st.warning('Research only. No live capture, network scanning, automated blocking or production validation. Model scores are not calibrated probabilities.')
mode=st.sidebar.radio('Data source',['Synthetic software demo','UNSW-format CSV partitions','Saved anomaly models'])
if mode=='Saved anomaly models':
    from pathlib import Path
    if not Path('results/forest.npz').exists():
        st.info('Run python demo.py from the project folder first, then refresh.')
        st.stop()
    from predict import predict,FEATURES
    st.subheader('Synthetic anomaly models • software demonstration')
    st.write('Use numeric columns in the supplied flow template. Records stay on this machine.')
    st.warning('These models use artificial data. Do not interpret the scores as evidence of threats.')
    st.code(','.join(FEATURES))
    file=st.file_uploader('Local CSV',type='csv')
    if file:
        try:
            from triage import queue
            scored=queue(predict(pd.read_csv(file)))
            st.caption("Dual flags appear first, followed by single flags and unflagged rows. Votes represent agreement, not severity.")
            st.dataframe(scored.head(500))
            st.download_button('Download scores',scored.to_csv(index=False),'scores.csv')
        except Exception as e: st.error(str(e))
    st.stop()
if mode=='Synthetic software demo':
    st.info('Synthetic records only. These results cannot establish real-world or UNSW-NB15 performance.')
    tr,te=synthetic(42,2400),synthetic(43,1000);source='SYNTHETIC SOFTWARE TEST — NOT UNSW-NB15'
else:
    st.info('Supply the original labeled training and testing CSV partitions. Provenance is your responsibility.')
    a=st.sidebar.file_uploader('Training CSV',type='csv');b=st.sidebar.file_uploader('Testing CSV',type='csv')
    tr=a.getvalue() if a else None;te=b.getvalue() if b else None
    source='User-supplied CSVs — provenance not independently authenticated'
key=(mode,hashlib.sha256(tr).hexdigest() if tr else None,hashlib.sha256(te).hexdigest() if te else None)
if st.session_state.get('key')!=key:
    st.session_state.pop('run',None);st.session_state['key']=key
if st.sidebar.button('Train and evaluate',disabled=not(tr and te),type='primary'):
    try:
        with st.spinner('Fitting models and evaluating held-out records…'):
            st.session_state['run']=evaluate(tr,te,source)
    except Exception as e: st.error(str(e))
if 'run' not in st.session_state:
    st.write('Select a source and train the models to view measured results.')
    st.stop()
report,models,rows=st.session_state['run']
st.caption(report['source'])
tabs=st.tabs(['Evaluation','Alert review','Offline monitoring','Run provenance'])
with tabs[0]:
    st.caption('Summary, alert review and monitoring use Random forest. The comparison includes all three supervised models.')
    m=report['models']['Random forest']; cols=st.columns(4)
    for col,k,label in zip(cols,['recall','false_positive_rate','f1','roc_auc'],['Attack recall','False-positive rate','Attack F1','ROC AUC']):
        col.metric(label,f"{m[k]:.1%}")
    st.caption(f"Training rows: {report['train_rows']:,}; evaluated test rows: {report['test_rows']:,}; overlapping test rows excluded: {report['overlapping_test_rows_removed']:,}")
    st.subheader('Fixed-threshold model comparison')
    st.dataframe(pd.DataFrame(report['models']).T, width='stretch')
    st.subheader('Random forest confusion matrix')
    st.dataframe(pd.DataFrame([[m['tn'],m['fp']],[m['fn'],m['tp']]],index=['Actual normal','Actual attack'],columns=['Predicted normal','Predicted attack']))
with tabs[1]:
    st.subheader('Held-out flow alert queue')
    st.caption('Labels are ground truth for evaluation only, never a prediction feature.')
    selected=st.checkbox('Show flagged rows only',value=True)
    st.dataframe((rows[rows.alert==1] if selected else rows).sort_values('risk_score',ascending=False).head(500))
    st.download_button('Export complete held-out predictions',rows.to_csv(index=False),'predictions.csv','text/csv')
    if 'actual_category' in rows:
        st.bar_chart(rows.groupby('actual_category').alert.mean())
        st.caption('Fraction flagged by true category; normal fraction is the false-positive rate.')
with tabs[2]:
    st.subheader('Score an authorized offline flow CSV')
    st.caption('Same feature schema, label optional. Changing this threshold does not alter the fixed evaluation.')
    up=st.file_uploader('Monitoring CSV',type='csv',key='monitor')
    threshold=st.slider('Alert threshold',.05,.95,.5,.05)
    if up:
        try:
            out=monitor(models['Random forest'],up.getvalue(),threshold)
            st.metric('Flagged records',int(out.alert.sum()))
            st.dataframe(out.sort_values('risk_score',ascending=False).head(500))
            st.download_button('Export monitoring alerts',out.to_csv(index=False),'monitoring.csv','text/csv')
        except Exception as e:st.error(str(e))
with tabs[3]:
    st.json(report)
    st.download_button('Export evaluation JSON',json.dumps(report,indent=2),'metrics.json','application/json')
