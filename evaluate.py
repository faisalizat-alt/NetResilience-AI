import argparse,json,pathlib
from engine import evaluate,synthetic
p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true');p.add_argument('--train',type=pathlib.Path);p.add_argument('--test',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('results'))
a=p.parse_args()
if a.demo:
    if a.train or a.test:p.error('Choose demo or CSVs')
    tr,te=synthetic(42,2400),synthetic(43,1000);source='SYNTHETIC SOFTWARE TEST — NOT UNSW-NB15'
elif a.train and a.test:
    tr,te=a.train.read_bytes(),a.test.read_bytes();source='User-supplied CSVs — provenance not independently authenticated'
else:p.error('Use --demo or --train and --test')
report,_,rows=evaluate(tr,te,source)
a.out.mkdir(parents=True,exist_ok=True)
(a.out/'metrics.json').write_text(json.dumps(report,indent=2))
rows.to_csv(a.out/'predictions.csv',index=False)
print(json.dumps(report,indent=2))
