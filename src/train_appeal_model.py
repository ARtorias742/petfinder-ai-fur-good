"""Train PawFund appeal model on PetFinder adoption starter table (CPU, fast)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from scipy.sparse import hstack, csr_matrix
import joblib

ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT.parent/'_data/petfinder/petfinder-mini.csv',low_memory=False)
df['AdoptionSpeed']=pd.to_numeric(df['AdoptionSpeed'],errors='coerce')
df=df[df['AdoptionSpeed'].isin([0,1,2,3,4])].copy()
for c in ['Type','Gender','Color1','Color2','MaturitySize','FurLength','Vaccinated','Sterilized','Health','Breed1']:
    df[c]=df[c].astype(str).fillna('Missing')
df['Description']=df['Description'].fillna('').astype(str)
df['Age']=pd.to_numeric(df['Age'],errors='coerce').fillna(df['Age'].median())
df['Fee']=pd.to_numeric(df['Fee'],errors='coerce').fillna(0)
print('rows',len(df),'target counts',df.AdoptionSpeed.value_counts().sort_index().to_dict())
X_text=df['Description'].values; y=df['AdoptionSpeed'].astype(int).values
cat_cols=['Type','Gender','Color1','Color2','MaturitySize','FurLength','Vaccinated','Sterilized','Health']
num_cols=['Age','Fee']
# sparse design: char+word tfidf + one hot cats + scaled nums
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
oof=np.zeros((len(df),5)); fold_metrics=[]
for f,(ti,vi) in enumerate(skf.split(df,y)):
    wv=TfidfVectorizer(ngram_range=(1,2),max_features=30000,sublinear_tf=True,min_df=2,stop_words='english')
    cv=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=30000,sublinear_tf=True,min_df=3)
    oh=OneHotEncoder(handle_unknown='ignore')
    sc=StandardScaler()
    Xtr=hstack([wv.fit_transform(X_text[ti]),cv.fit_transform(X_text[ti]),
                oh.fit_transform(df.iloc[ti][cat_cols]),
                csr_matrix(sc.fit_transform(df.iloc[ti][num_cols]))]).tocsr()
    Xva=hstack([wv.transform(X_text[vi]),cv.transform(X_text[vi]),
                oh.transform(df.iloc[vi][cat_cols]),
                csr_matrix(sc.transform(df.iloc[vi][num_cols]))]).tocsr()
    clf=LogisticRegression(C=1.0,max_iter=1000,class_weight='balanced')
    clf.fit(Xtr,y[ti]); p=clf.predict_proba(Xva); oof[vi]=p
    pred=p.argmax(1); acc=accuracy_score(y[vi],pred); qwk=cohen_kappa_score(y[vi],pred,weights='quadratic')
    fold_metrics.append({'fold':f,'acc':acc,'qwk':qwk,'macro_f1':f1_score(y[vi],pred,average='macro')})
    print('fold',f,'acc',round(acc,3),'qwk',round(qwk,3))
pred=oof.argmax(1)
metrics={'rows':int(len(df)),'accuracy':float(accuracy_score(y,pred)),'qwk':float(cohen_kappa_score(y,pred,weights='quadratic')),
         'macro_f1':float(f1_score(y,pred,average='macro')),'folds':fold_metrics}
print('OOF',metrics)
# fit final pipeline components
wv=TfidfVectorizer(ngram_range=(1,2),max_features=30000,sublinear_tf=True,min_df=2,stop_words='english')
cv=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=30000,sublinear_tf=True,min_df=3)
oh=OneHotEncoder(handle_unknown='ignore'); sc=StandardScaler()
X=hstack([wv.fit_transform(X_text),cv.fit_transform(X_text),oh.fit_transform(df[cat_cols]),csr_matrix(sc.fit_transform(df[num_cols]))]).tocsr()
clf=LogisticRegression(C=1.0,max_iter=1000,class_weight='balanced').fit(X,y)
art={'word_vec':wv,'char_vec':cv,'onehot':oh,'scaler':sc,'clf':clf,'cat_cols':cat_cols,'num_cols':num_cols}
appdir=ROOT/'app'; appdir.mkdir(exist_ok=True)
joblib.dump(art,appdir/'appeal_model.joblib',compress=3)
(ROOT/'working').mkdir(exist_ok=True)
(ROOT/'working/appeal_metrics.json').write_text(json.dumps(metrics,indent=2))
(ROOT/'working/oof_predictions.npy').write_bytes(oof.astype(np.float32).tobytes())
print('saved model', (appdir/'appeal_model.joblib').stat().st_size)
