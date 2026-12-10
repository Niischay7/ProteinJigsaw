import numpy as np,pandas as pd,torch,torch.nn as nn,sys,time
from sklearn.metrics import roc_auc_score as auc
tag,out=sys.argv[1],sys.argv[2];EP=int(sys.argv[3]);seed=int(sys.argv[4]) if len(sys.argv)>4 else 0;dev="mps"
AA="ACDEFGHIKLMNPQRSTVWY"
tr=pd.read_csv("train.csv");y=tr.label.values.astype(np.float32);n=len(y)
def load(f):
    R=torch.from_numpy(np.load(f"seg_{tag}_{f}_R.npy"));Z=np.load(f"seg_{tag}_{f}_meta.npz");return R,Z["comp"],Z["start"],Z["off"],Z["lens"],Z["seqs"]
Z=np.load("base_final4.npz");Ltr,Lte=Z["LO"].astype(np.float32),Z["LT"].astype(np.float32);K=Ltr.shape[1]
Rtr,ctr,str_,otr,ltr,qtr=load("train");Rte,cte,ste,ote,lte,qte=load("test")
Ctr=len(ltr);members=[[] for _ in range(Ctr)]
for i,c in enumerate(ctr):members[c].append(i)
chunk=np.arange(n)*5//n;cfold=np.array([chunk[min(m)] for m in members]);rowfold=cfold[ctr]
Cte=len(lte);memte=[[] for _ in range(Cte)]
for i,c in enumerate(cte):memte[c].append(i)
D=Rtr.shape[1]
class Net(nn.Module):
    def __init__(s,h=128):
        super().__init__();s.ln=nn.LayerNorm(D);s.inp=nn.Linear(D,h);s.aa=nn.Embedding(21,h);s.drop=nn.Dropout(.25)
        s.convs=nn.ModuleList([nn.Conv1d(h,h,3,padding=d,dilation=d) for d in(1,2,4,8)]);s.norms=nn.ModuleList([nn.LayerNorm(h) for _ in range(4)])
        s.ex=nn.Linear(2*K+1,h);s.out=nn.Linear(h,1);s.wpos=nn.Parameter(torch.zeros(17));s.b=nn.Parameter(torch.zeros(1))
    def forward(s,X,A,mask,bidx,starts,E):
        h=s.drop(torch.nn.functional.gelu(s.inp(s.ln(X))))+s.aa(A)+s.ex(E)
        for c,nm in zip(s.convs,s.norms):
            h=h+s.drop(torch.nn.functional.gelu(nm(c(h.transpose(1,2)).transpose(1,2))))*mask[...,None]
        z=s.out(h).squeeze(-1)                                   # B,L residue logits
        idx=starts[:,None]+torch.arange(17,device=z.device)[None]
        zs=z[bidx[:,None],idx]                                   # rows,17
        return (zs*torch.softmax(s.wpos,0)[None]*17).mean(1)+s.b
def batch(cs,R,off,lens,seqs,mem,start,LG):
    L=int(max(lens[c] for c in cs));B=len(cs);X=torch.zeros(B,L,D);A=torch.full((B,L),20,dtype=torch.long);M=torch.zeros(B,L);E=torch.zeros(B,L,2*K+1);bi=[];st=[];rows=[]
    for k,c in enumerate(cs):
        l=int(lens[c]);X[k,:l]=R[off[c]:off[c+1]].float();A[k,:l]=torch.tensor([AA.index(ch) for ch in seqs[c]]);M[k,:l]=1
        for r in mem[c]:
            p=int(start[r]);bi.append(k);st.append(p);rows.append(r)
            E[k,p:p+17,:K]+=torch.from_numpy(LG[r]);E[k,p:p+17,2*K]+=1;E[k,p+8,K:2*K]+=torch.from_numpy(LG[r])
        cnt=E[k,:l,2*K:].clamp(min=1);E[k,:l,:K]/=cnt;E[k,:l,2*K]=torch.log1p(E[k,:l,2*K])
    return X.to(dev),A.to(dev),M.to(dev),torch.tensor(bi).to(dev),torch.tensor(st).to(dev),np.array(rows),E.to(dev)
def bucketed(cs,bs,rng):
    cs=rng.permutation(cs);out=[]
    for i in range(0,len(cs),bs*8):
        ch=sorted(cs[i:i+bs*8],key=lambda c:ltr[c]);out+=[ch[j:j+bs] for j in range(0,len(ch),bs)]
    rng.shuffle(out);return out
def fit(train_c,pred_sets):
    torch.manual_seed(seed);rng=np.random.RandomState(seed);m=Net().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=.05)
    nb=len(bucketed(train_c,24,rng));sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=2e-3,total_steps=EP*nb+5,pct_start=.15)
    for ep in range(EP):
        m.train()
        for cs in bucketed(train_c,24,rng):
            X,A,M,bi,st,rows,E=batch(cs,Rtr,otr,ltr,qtr,members,str_,Ltr)
            loss=nn.functional.binary_cross_entropy_with_logits(m(X,A,M,bi,st,E),torch.tensor(y[rows]).to(dev));opt.zero_grad();loss.backward();opt.step();sch.step()
    m.eval();res=[]
    with torch.no_grad():
        for (cs_list,R,off,lens,seqs,mem,start,N,LG) in pred_sets:
            o=np.zeros(N)
            for i in range(0,len(cs_list),32):
                cs=cs_list[i:i+32];X,A,M,bi,st,rows,E=batch(cs,R,off,lens,seqs,mem,start,LG);o[rows]=torch.sigmoid(m(X,A,M,bi,st,E)).cpu().numpy()
            res.append(o)
    return res
oof=np.zeros(n);t0=time.time()
for f in range(5):
    tc=np.where(cfold!=f)[0];vc=np.where(cfold==f)[0]
    oof_f=fit(tc,[(vc,Rtr,otr,ltr,qtr,members,str_,n,Ltr)])[0];vm=rowfold==f;oof[vm]=oof_f[vm]
    print("fold",f,round(auc(y[vm],oof[vm]),4),f"{time.time()-t0:.0f}s",flush=True)
print("CV AUC",round(auc(y,oof),4),flush=True)
pt=fit(np.arange(Ctr),[(np.arange(Cte),Rte,ote,lte,qte,memte,ste,len(cte),Lte)])[0]
np.save(f"oof_ss_{out}.npy",oof);np.save(f"test_ss_{out}.npy",pt);print("saved",flush=True)
