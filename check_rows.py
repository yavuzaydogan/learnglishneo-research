import pandas as pd
parts=[]
for b in pd.read_csv('data.gz',chunksize=250000,keep_default_na=False):
    parts.append(b.loc[b.learning_language=='en'].copy())
df=pd.concat(parts,ignore_index=True)
del parts
print(len(df),df.duplicated().sum())
df=df.drop_duplicates()
assert len(df)==5014779
key=['user_id','lexeme_id','timestamp']
s=df[df.duplicated(key,keep=False)]
print(s.groupby(key).nunique().max())
print(df.delta.describe(),df.p_recall.describe())