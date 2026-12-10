import numpy as np,pandas as pd,sys,os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
import sys;sys.path.insert(0,'.')
from seqgraph import graph,layout
tags=sys.argv[1].split(",");out=sys.argv[2]
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values;n=len(y);g=np.arange(n)*5//n
AA="ACDEFGHIKLMNPQRSTVWY"
def oh(S):
    X=np.zeros((len(S),340),np.float32)
    for i,s in enumerate(S):
        for j,c in enumerate(s):X[i,j*20+AA.index(c)]=1
    return X
ld=lambda t,f:np.load(f"esm_{f}.npy" if t=="esm" else f"esm_{t}_{f}.npy")
O=oh(tr.sequence.values);OT=oh(te.sequence.values)
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
if os.path.exists("base_"+out+".npz"):
    Z=np.load("base_"+out+".npz");LO,LT=Z["LO"],Z["LT"]
else:
    cols=[];colsT=[]
    for t in tags:
        E,ET=ld(t,"train"),ld(t,"test");X=np.hstack([O,E]);XT=np.hstack([OT,ET])
        mk=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.003,max_iter=2000));o=np.zeros(n)
        for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
        print(t,round(auc(y,o),4),flush=True);cols.append(lg(o));colsT.append(lg(mk().fit(X,y).predict_proba(XT)[:,1]))
    LO,LT=np.column_stack(cols),np.column_stack(colsT);np.savez("base_"+out+".npz",LO=LO,LT=LT)
print("base mean auc",round(auc(y,LO.mean(1)),4),flush=True)
adj=graph(tr.sequence.values);adjT=graph(te.sequence.values);comp,pos=layout(adj);compT,posT=layout(adjT)
print("components",comp.max()+1,compT.max()+1,"max size",np.bincount(comp).max(),np.bincount(compT).max(),flush=True)
def feats(P,comp,pos):
    N=len(P);df=pd.DataFrame({"c":comp,"p":pos});gp=df.groupby("c")["p"]
    mn=gp.transform("min").values;mx=gp.transform("max").values;sz=gp.transform("size").values;p0=pos-mn;span=mx-mn
    cols=[p0,span,mx-pos,sz,np.where(span>0,p0/np.maximum(span,1),.5)]
    idx=pd.Series(range(N)).groupby(comp).apply(list);sm={bw:np.zeros((N,P.shape[1])) for bw in(1,2,4,8)}
    left=np.zeros((N,P.shape[1]));right=np.zeros((N,P.shape[1]));cm=np.zeros((N,P.shape[1]));cx=np.zeros((N,P.shape[1]));cn=np.zeros((N,P.shape[1]))
    for ids in idx:
        ids=np.array(ids);pp=pos[ids];D=pp[:,None]-pp[None,:]
        for bw in sm:
            W=np.exp(-.5*(D/bw)**2);sm[bw][ids]=(W@P[ids])/W.sum(1,keepdims=True)
        for M,o in(((D>0)&(D<=6),left),((D<0)&(D>=-6),right)):
            W=M.astype(float);cnt=W.sum(1,keepdims=True);o[ids]=np.where(cnt>0,(W@P[ids])/np.maximum(cnt,1),P[ids])
        cm[ids]=P[ids].mean(0);cx[ids]=P[ids].max(0);cn[ids]=P[ids].min(0)
    return np.hstack([np.column_stack(cols)]+[sm[b] for b in sm]+[left,right,cm,cx,cn,P])
cfgs=[dict(max_depth=3,learning_rate=.05,max_iter=200,l2_regularization=1),dict(max_depth=4,learning_rate=.04,max_iter=250,l2_regularization=3,max_features=.5),
      dict(max_depth=2,learning_rate=.06,max_iter=300,l2_regularization=1,max_features=.7),dict(max_depth=5,learning_rate=.03,max_iter=250,l2_regularization=5,max_features=.4,min_samples_leaf=40),
      dict(max_depth=3,learning_rate=.05,max_iter=200,l2_regularization=2,max_features=.6)]
from scipy.stats import rankdata
def run(X,XT):
    o=np.zeros(n);pt=np.zeros(len(XT));parts=[]
    for ci,c in enumerate(cfgs):
        oc=np.zeros(n)
        for a,b in GroupKFold(5).split(X,y,g):oc[b]=H(random_state=ci,**c).fit(X[a],y[a]).predict_proba(X[b])[:,1]
        print("  cfg",ci,round(auc(y,oc),4),flush=True);o+=rankdata(oc)/n;pt+=rankdata(H(random_state=ci,**c).fit(X,y).predict_proba(XT)[:,1])/len(XT)
    return o/len(cfgs),pt/len(cfgs)
X=feats(LO,comp,pos);XT=feats(LT,compT,posT);cur=run(X,XT);print("stage1",round(auc(y,cur[0]),4),flush=True)
pd.DataFrame({"id":te.id,"label":cur[1]}).to_csv(f"submission_{out}_bag_s1.csv",index=False);cur1=cur;np.save(f"oof_stack_{out}.npy",cur[0]);np.save(f"test_stack_{out}.npy",cur[1])
sz=pd.Series(comp).map(pd.Series(comp).value_counts()).values
for st in():
    l,lt=lg(cur[0])[:,None],lg(cur[1])[:,None]
    cur=run(np.hstack([X,feats(l,comp,pos)]),np.hstack([XT,feats(lt,compT,posT)]));print("stage",st,round(auc(y,cur[0]),4),flush=True)
for lo,hi in((1,1),(2,2),(3,5),(6,15),(16,999)):
    m=(sz>=lo)&(sz<=hi);print(f" size {lo}-{hi} rows {m.sum()} auc {auc(y[m],cur[0][m]):.4f}")
pd.DataFrame({"id":te.id,"label":cur[1]}).to_csv(f"submission_{out}_bag.csv",index=False);print("saved",out)
