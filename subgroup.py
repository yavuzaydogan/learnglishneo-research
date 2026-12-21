"""Run after run.py with locally trained models only."""
import numpy as np, pandas as pd, pickle
a=np.load('clean.npz')
k=a['part']==2
t,y,c,w=[a[n][k] for n in ['t','y','c','w']]
r=pd.read_csv('results.csv').set_index('name')
rows=[]
for name in ['Ridge','HLR']:
    with open('models/'+name+'.pkl','rb') as f: m=pickle.load(f)
    if name=='Ridge':
        p=m.predict(np.column_stack([np.log1p(t),np.log1p(c),np.log1p(w),(c+1)/(c+w+2)])).clip(0,1)
    else:
        p=0.5**(t/2**np.clip(m[0]+m[1]*np.log1p(c)+m[2]*np.log1p(w),-20,20))
    assert abs(abs(p-y).mean()-r.loc[name,'mae'])<1e-10
    assert abs(np.sqrt(((p-y)**2).mean())-r.loc[name,'rmse'])<1e-10
    for group,b in [('all_correct',y==1),('at_least_one_error',y<1)]:
        rows.append(dict(model=name,group=group,n=b.sum(),mae=abs(p[b]-y[b]).mean(),rmse=np.sqrt(((p[b]-y[b])**2).mean())))
pd.DataFrame(rows).to_csv('subgroup.csv',index=False)