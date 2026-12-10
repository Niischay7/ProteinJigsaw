import numpy as np,pandas as pd,sys,os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values;n=len(y);g=np.arange(n)*5//n
AA="ACDEFGHIKLMNPQRSTVWY"
def oh(S):
    X=np.zeros((len(S),340),np.float32)
    for i,s in enumerate(S):
        for j,c in enumerate(s):X[i,j*20+AA.index(c)]=1
    return X
O,OT=oh(tr.sequence.values),oh(te.sequence.values)
for tag in sys.argv[1].split(","):
    A=np.load(f"L_{tag}_train.npy").astype(np.float32);B=np.load(f"L_{tag}_test.npy").astype(np.float32)
    sel=[1,0,3]   # center5_L0, mean_L0, center5_L1
    X=np.hstack([O]+[A[:,k] for k in sel]);XT=np.hstack([OT]+[B[:,k] for k in sel])
    for C in(.0005,.002):
        mk=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1500));o=np.zeros(n)
        for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
        print(tag,C,round(auc(y,o),4),flush=True)
        np.save(f"oof_lr_{tag}_{C}.npy",o);np.save(f"test_lr_{tag}_{C}.npy",mk().fit(X,y).predict_proba(XT)[:,1])
