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
R=24
def local(adj):
    N=len(adj);out=[]
    for i in range(N):
        offs={i:0};q=[i]
        for u in q:
            for v,k in adj[u]:
                if v not in offs and abs(offs[u]+k)<=R:offs[v]=offs[u]+k;q.append(v)
        out.append((np.array(list(offs.keys())),np.array(list(offs.values()))))
    return out
def feats(P,loc,comp):
    N=len(P);d=P.shape[1];bws=(1,2,4,8,16);sm=np.zeros((len(bws),N,d));left=np.zeros((N,d));right=np.zeros((N,d));mx=np.zeros((N,d));mn=np.zeros((N,d));ex=np.zeros((N,5))
    for i,(ids,o) in enumerate(loc):
        Pi=P[ids]
        for b,bw in enumerate(bws):
            w=np.exp(-.5*(o/bw)**2);sm[b,i]=(w[:,None]*Pi).sum(0)/w.sum()
        for M,ou in(((o<0)&(o>=-6),left),((o>0)&(o<=6),right)):
            ou[i]=Pi[M].mean(0) if M.any() else P[i]
        mx[i]=Pi.max(0);mn[i]=Pi.min(0);ex[i]=[len(ids),o.min(),o.max(),(o!=0).sum(),np.bincount(comp)[comp[i]] if False else 0]
    csz=pd.Series(comp).map(pd.Series(comp).value_counts()).values.clip(max=60)
    ex[:,4]=csz
    return np.hstack([ex]+[sm[b] for b in range(len(bws))]+[left,right,mx,mn,P])
locT=None
mk=lambda:H(max_iter=200,learning_rate=.05,max_depth=3,l2_regularization=1)
def run(X,XT):
    o=np.zeros(n)
    for a,b in GroupKFold(5).split(X,y,g):o[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
    return o,mk().fit(X,y).predict_proba(XT)[:,1]
loc=local(adj);locT=local(adjT);X=feats(LO,loc,comp);XT=feats(LT,locT,compT);cur=run(X,XT);print("stage1",round(auc(y,cur[0]),4),flush=True);pd.DataFrame({"id":te.id,"label":cur[1]}).to_csv(f"submission_{out}_Ls1.csv",index=False);np.save(f"oof_{out}_Ls1.npy",cur[0]);sys.exit()
sz=pd.Series(comp).map(pd.Series(comp).value_counts()).values
for st in(2,):
    l,lt=lg(cur[0])[:,None],lg(cur[1])[:,None]
    cur=run(np.hstack([X,feats(l,loc,comp)]),np.hstack([XT,feats(lt,locT,compT)]));print("stage",st,round(auc(y,cur[0]),4),flush=True)
for lo,hi in((1,1),(2,2),(3,5),(6,15),(16,999)):
    m=(sz>=lo)&(sz<=hi);print(f" size {lo}-{hi} rows {m.sum()} auc {auc(y[m],cur[0][m]):.4f}")
pd.DataFrame({"id":te.id,"label":cur[1]}).to_csv(f"submission_{out}.csv",index=False);print("saved",out)
