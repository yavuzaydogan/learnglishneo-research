import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[key]='1'
import numpy as np,pandas as pd, scipy, sklearn,json,pickle
from time import perf_counter
from pathlib import Path
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
Path('models').mkdir(exist_ok=True)
print(sklearn.__version__,scipy.__version__,flush=True)
with np.load('clean.npz') as db: uid,part,t,y,c,w=[db[k] for k in ('uid','part','t','y','c','w')]
assert np.all(np.isfinite(t)) and np.all(np.isfinite(c+w+y))
tr,va,te=[np.flatnonzero(part==i) for i in range(3)]
assert sum(len(np.unique(uid[k])) for k in [tr,va,te])==len(np.unique(uid))
def features(name,k):
    if name=='Mean':return None
    d=np.log1p(t[k])
    if name=='Ridge0':return d[:,None]
    if name=='HLR0':return np.ones((len(k),1))
    a,b=np.log1p(c[k]),np.log1p(w[k])
    if name=='Ridge':return np.column_stack([d,a,b,(c[k]+1)/(c[k]+w[k]+2)])
    return np.column_stack([np.ones(len(k)),a,b])
def prob(z,days):
    return np.exp2(-days*np.exp2(-np.clip(z,-20,20)))
def fit(name,lam,X,days,target):
    if name=='Mean':return float(target.mean())
    if name.startswith('Ridge'):return make_pipeline(StandardScaler(), Ridge(alpha=lam,solver='cholesky')).fit(X,target)
    def loss(theta):
        z=X@theta
        q=days*np.exp2(-np.clip(z,-20,20))
        p=np.exp2(-q)
        err=p-target
        g=err*p*q*(np.log(2)**2)*(np.abs(z)<20)
        return err@err/len(z)+lam*(theta@theta),2*(X.T@g/len(z)+lam*theta)
    res=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':400})
    if not res.success:raise RuntimeError(res.message)
    return res.x
def predict(name,m,X,days):
    if name=='Mean':return np.full(len(days),m)
    if name.startswith('Ridge'):return m.predict(X).clip(0,1)
    return prob(X@m,days)
grid={'Mean':[None], 'Ridge':[.01,.1,1,10,100], 'HLR':[0,.0001,.001,.01]}
grid.update(Ridge0=grid['Ridge'],HLR0=grid['HLR'])
records=[];best={}
for name,params in grid.items():
    X=features(name,tr); V=features(name,va)
    days=t[tr]; target=y[tr]
    for lam in params:
        start=perf_counter()
        model=fit(name,lam,X,days,target)
        sec=perf_counter()-start
        score=np.mean(abs(predict(name,model,V,t[va])-y[va]))
        row=dict(name=name,penalty=lam,val_mae=float(score),fit_seconds=sec)
        print(row,flush=True);records.append(row)
        if name not in best or score<best[name][0]['val_mae']:best[name]=(row,model)
    del X,V
pd.DataFrame(records).to_csv('validation.csv',index=False)
errors={};rows=[];groups=[]
for name,(row,m) in best.items():
    saved=pickle.dumps(m,protocol=5)
    Path('models/'+name+'.pkl').write_bytes(saved)
    X=features(name,te); days=t[te]
    start=perf_counter()
    p=predict(name,m,X,days)
    sec=perf_counter()-start
    e=abs(p-y[te]);errors[name]=e
    assert np.all((p>=0)&(p<=1))
    rows.append(dict(**row,mae=e.mean(),rmse=np.sqrt(np.mean(e**2)),predict_seconds=sec,bytes=len(saved),grid_seconds=sum(r['fit_seconds'] for r in records if r['name']==name)))
    hist=c[te]+w[te]
    for label,mask in [('t<1',days<1),('1<=t<7',(days>=1)&(days<7)),('t>=7',days>=7),('history<5',hist<5),('history>=5',hist>=5)]:
        groups.append(dict(name=name,group=label,n=int(mask.sum()),mae=e[mask].mean(),rmse=np.sqrt(np.mean(e[mask]**2))))
print(pd.DataFrame(rows).to_string(),flush=True)
pd.DataFrame(rows).to_csv('results.csv',index=False)
pd.DataFrame(groups).to_csv('groups.csv',index=False)
_,u=np.unique(uid[te],return_inverse=True)
N=np.bincount(u)
pairs=[('Ridge','Mean'),('HLR','Mean'),('HLR','Ridge'),('Ridge0','Ridge'),('HLR0','HLR')]
sums=np.stack([np.bincount(u,weights=errors[a]-errors[b]) for a,b in pairs])
rng=np.random.default_rng(42)
boot=[]
for j in range(2000):
    idx=rng.integers(len(N),size=len(N))
    boot.append(sums[:,idx].sum(axis=1)/N[idx].sum())
out=pd.DataFrame(pairs,columns=['first','second'])
out['diff']=sums.sum(axis=1)/N.sum()
out['low'],out['high']=np.quantile(boot,[.025,.975],axis=0)
out.to_csv('paired.csv',index=False)
print(out.to_string(),flush=True)