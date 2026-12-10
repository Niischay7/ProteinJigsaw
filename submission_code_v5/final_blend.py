# Final step: 80% bagged-stacker + 20% learned-smoother, rank-averaged -> submission.csv
import numpy as np,pandas as pd
from scipy.stats import rankdata as r
from sklearn.metrics import roc_auc_score as auc
y=pd.read_csv("train.csv").label.values;te=pd.read_csv("test.csv")
st,ss=np.load("oof_stack_final4.npy"),np.load("oof_ss_s35.npy");tst,tss=np.load("test_stack_final4.npy"),np.load("test_ss_s35.npy")
b=lambda a,c,w:(1-w)*r(a)/len(a)+w*r(c)/len(c)
print("stacker CV AUC",round(auc(y,st),4),"| blend CV AUC",round(auc(y,b(st,ss,.2)),4))
pd.DataFrame({"id":te.id,"label":b(tst,tss,.2)}).to_csv("submission.csv",index=False);print("wrote submission.csv")
