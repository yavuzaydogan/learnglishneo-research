import numpy as np,pandas as pd,pickle,json
from sklearn.metrics import mean_absolute_error,mean_squared_error
a=np.load('clean.npz')
k=a['part']==2
t,y,c,w=[a[n][k] for n in ['t','y','c','w']]
result=pd.read_csv('results.csv')
assert sum(k)==751661
checks={}
for row in result.itertuples():
    with open('models/'+row.name+'.pkl','rb') as f:m=pickle.load(f)
    if row.name=='Mean':p=np.repeat(m,len(t))
    elif row.name.startswith('HLR'):
        z=m[0] if len(m)==1 else m[0]+m[1]*np.log1p(c)+m[2]*np.log1p(w)
        p=0.5**(t/(2.**np.clip(z,-20,20)))
    else:
        x=[np.log1p(t),np.log1p(c),np.log1p(w),(c+1)/(c+w+2)]
        p=np.clip(m[1].intercept_+sum((v-mu)*b/s for v,mu,b,s in zip(x,m[0].mean_,m[1].coef_,m[0].scale_)),0,1)
    assert abs(mean_absolute_error(y,p)-row.mae)<1e-10
    assert abs(mean_squared_error(y,p)**.5-row.rmse)<1e-10
    checks[row.name]=dict(mean_prediction=p.mean(),error_over_half=float((abs(p-y)>.5).mean()))
checks['test_y_mean']=y.mean()
checks['test_y_one']=(y==1).mean()
print(checks)
json.dump(checks,open('verification.json','w'),indent=2)