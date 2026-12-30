"""Create local synthetic inputs for the two anomaly models."""
from pathlib import Path
from engine import synthetic,read_csv
from study import main,FEATURES
if __name__=='__main__':
    folder=Path('demo_data')
    folder.mkdir(exist_ok=True)
    for seed,size,split in [(42,6000,'training'),(43,1000,'testing')]:
        df=read_csv(synthetic(seed,size))
        if split=='training':
            df=df[df.label==0].copy()
        df['category']=df.attack_cat
        df['id']=range(1,len(df)+1)
        df[['id',*FEATURES,'category','label']].to_csv(folder/(split+'.csv'),index=False)
    main()
