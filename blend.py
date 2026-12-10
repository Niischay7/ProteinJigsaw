import numpy as np,pandas as pd,sys
from scipy.stats import rankdata as r
from sklearn.metrics import roc_auc_score as auc
y=pd.read_csv("train.csv").label.values;te=pd.read_csv("test.csv")
names=sys.argv[1].split(",");wt=[float(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else [1]*len(names)
O=[np.load(f"oof_{k}.npy") for k in names];T=[np.load(f"test_{k}.npy") for k in names]
for k,o in zip(names,O):print(k,round(auc(y,o),4))
b=lambda L:sum(w*r(x)/len(x) for w,x in zip(wt,L))/sum(wt)
print("blend CV AUC",round(auc(y,b(O)),4))
pd.DataFrame({"id":te.id,"label":b(T)}).to_csv("submission_method.csv",index=False);print("saved submission_method.csv")
