import numpy as np,pandas as pd,sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tag=sys.argv[1];y=pd.read_csv("train.csv").label.values;n=len(y);g=np.arange(n)*5//n
E=np.load(f"L_{tag}_train.npy").astype(np.float32);print(tag,E.shape,flush=True)
def cv(X,C):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=500)).fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return auc(y,o)
for k in range(E.shape[1]):
    nm=("mean","center5")[k%2]+f"_L{k//2}"
    print(nm,[round(cv(E[:,k],C),4) for C in(.001,.01)],flush=True)
