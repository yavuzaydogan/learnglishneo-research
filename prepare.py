import pandas as pd, numpy as np, hashlib, json, pathlib,urllib.request,sys,platform
from datetime import datetime,timezone
path=pathlib.Path('data.gz')
if not path.exists(): urllib.request.urlretrieve('https://dataverse.harvard.edu/api/access/datafile/3091087',path)
with path.open('rb') as f:
    assert hashlib.file_digest(f,'md5').hexdigest()=='0a1cae5eb7ad4b0bd9c0de91d74fcced'
with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
info=dict(sha256=sha,download_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),n=0,en=0,invalid=0,mismatch=0,python=sys.version,platform=platform.platform(),pandas=pd.__version__,numpy=np.__version__)
chunks=[]
for x in pd.read_csv(path,chunksize=200000,keep_default_na=False,na_values=['']):
    info['n']+=len(x)
    a=x.loc[x.learning_language=='en'].copy()
    info['en']+=len(a)
    ok=a.p_recall.between(0,1)&a.delta.ge(0)&a.history_correct.ge(0)&a.history_seen.ge(a.history_correct)&a.session_seen.gt(0)&a.session_correct.between(0,a.session_seen)&a.user_id.notna()&a.lexeme_id.notna()&a.timestamp.notna()
    info['invalid']+=int((~ok).sum())
    a=a.loc[ok].copy()
    consistent=np.isclose(a.p_recall,a.session_correct/a.session_seen,atol=1e-6,rtol=0)
    info['mismatch']+=int((~consistent).sum())
    a=a.loc[consistent].copy()
    a['rowkey']=pd.util.hash_pandas_object(a,index=False)
    chunks.append(a[['rowkey','user_id','lexeme_id','timestamp','delta','p_recall','history_seen','history_correct']])
    if len(chunks)%10==0: print(info['n'],info['en'],flush=True)
a=pd.concat(chunks,ignore_index=True)
del chunks
info['duplicates']=int(a.rowkey.duplicated().sum())
a=a.drop_duplicates('rowkey')
info['same_key']=int(a.duplicated(['user_id','lexeme_id','timestamp']).sum())
info['lexemes']=int(a.lexeme_id.nunique())
users,uid=np.unique(a.user_id.to_numpy(),return_inverse=True)
perm=np.random.default_rng(42).permutation(len(users))
part=np.empty(len(users),dtype='int8')
for i,ids in enumerate(np.split(perm,[int(len(users)*.70),int(len(users)*.85)])):
    part[ids]=i
info.update(n_final=len(a), users=len(users),split_users=np.bincount(part).tolist(),split_rows=np.bincount(part[uid]).tolist())
print(info,flush=True)
json.dump(info,open('audit.json','w'),indent=2)
np.savez('clean.npz',uid=uid,part=part[uid],t=a.delta.to_numpy()/86400,y=a.p_recall.to_numpy(),c=a.history_correct.to_numpy(),w=(a.history_seen-a.history_correct).to_numpy())