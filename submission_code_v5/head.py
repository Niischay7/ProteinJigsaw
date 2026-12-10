import torch,torch.nn as nn,numpy as np,pandas as pd,sys
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
tags=sys.argv[1].split(",");out=sys.argv[2];EP=int(sys.argv[3]) if len(sys.argv)>3 else 12;seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values.astype(np.float32);n=len(y);g=np.arange(n)*5//n;dev="mps"
AA="ACDEFGHIKLMNPQRSTVWY";ix=lambda S:torch.tensor([[AA.index(c) for c in s] for s in S])
def load(f):
    P=[torch.from_numpy(np.load(f"P_{t}_{f}.npy")) for t in tags]       # each N,17,3,d fp16
    return P
Ptr,Pte=load("train"),load("test");Itr,Ite=ix(tr.sequence.values),ix(te.sequence.values)
class Head(nn.Module):
    def __init__(s,dims):
        super().__init__()
        s.ln=nn.ModuleList([nn.LayerNorm(3*d) for d in dims]);s.pr=nn.ModuleList([nn.Linear(3*d,96) for d in dims])
        s.aa=nn.Embedding(20,16);s.pos=nn.Parameter(torch.zeros(17,96));s.drop=nn.Dropout(.3)
        s.conv=nn.Conv1d(96*len(dims)+16,128,5,padding=2)
        s.mlp=nn.Sequential(nn.Dropout(.3),nn.Linear(17*128,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,1))
    def forward(s,Ps,I):
        z=[s.drop(torch.nn.functional.gelu(p(l(x.flatten(2).float())))) for x,l,p in zip(Ps,s.ln,s.pr)]
        h=torch.cat(z,-1)+0*s.pos.mean();h=torch.cat([h,s.aa(I)],-1)
        h=torch.nn.functional.gelu(s.conv(h.transpose(1,2)))
        return s.mlp(h.flatten(1)).squeeze(-1)
def fit_pred(tri,pred_sets):
    torch.manual_seed(seed);np.random.seed(seed)
    m=Head([p.shape[-1] for p in Ptr]).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=.05)
    steps=EP*(len(tri)//128);sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=2e-3,total_steps=steps,pct_start=.15)
    for ep in range(EP):
        m.train();p=np.random.permutation(tri)
        for i in range(0,len(p)-127,128):
            b=torch.tensor(p[i:i+128]);loss=nn.functional.binary_cross_entropy_with_logits(m([x[b].to(dev) for x in Ptr],Itr[b].to(dev)),torch.tensor(y[b.numpy()]).to(dev))
            opt.zero_grad();loss.backward();opt.step();sch.step()
    m.eval();outs=[]
    with torch.no_grad():
        for Ps,I,idx in pred_sets:
            o=[]
            for i in range(0,len(idx),512):
                b=torch.tensor(idx[i:i+512]);o.append(torch.sigmoid(m([x[b].to(dev) for x in Ps],I[b].to(dev))).cpu().numpy())
            outs.append(np.concatenate(o))
    return outs
oof=np.zeros(n)
for f,(a,b) in enumerate(GroupKFold(5).split(np.zeros(n),y,g)):
    oof[b]=fit_pred(a,[(Ptr,Itr,b)])[0];print("fold",f,round(auc(y[b],oof[b]),4),flush=True)
print("CV AUC",round(auc(y,oof),4),flush=True)
pt=fit_pred(np.arange(n),[(Pte,Ite,np.arange(len(te)))])[0]
np.save(f"oof_head_{out}.npy",oof);np.save(f"test_head_{out}.npy",pt);print("saved")
