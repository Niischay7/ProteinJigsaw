import numpy as np,pandas as pd,torch,torch.nn as nn,sys,time
from transformers import AutoTokenizer,AutoModel
from sklearn.metrics import roc_auc_score as auc
name,tag,out,EP,LR,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]);dev="mps"
tr=pd.read_csv("train.csv");y=tr.label.values.astype(np.float32);n=len(y)
def load(f):
    Z=np.load(f"seg_{tag}_{f}_meta.npz");return Z["comp"],Z["start"],Z["lens"],list(Z["seqs"])
ctr,str_,ltr,qtr=load("train");cte,ste,lte,qte=load("test");tok=AutoTokenizer.from_pretrained(name)
def members(c,C):
    m=[[] for _ in range(C)]
    for i,x in enumerate(c):m[x].append(i)
    return m
mtr=members(ctr,len(ltr));mte=members(cte,len(lte));chunk=np.arange(n)*5//n;cfold=np.array([chunk[min(m)] for m in mtr]);rowfold=cfold[ctr]
class Net(nn.Module):
    def __init__(s,h=128):
        super().__init__();s.b=AutoModel.from_pretrained(name);d=s.b.config.hidden_size;s.ln=nn.LayerNorm(d);s.inp=nn.Linear(d,h);s.drop=nn.Dropout(.2)
        s.convs=nn.ModuleList([nn.Conv1d(h,h,3,padding=k,dilation=k) for k in(1,2,4,8)]);s.norms=nn.ModuleList([nn.LayerNorm(h) for _ in range(4)])
        s.out=nn.Linear(h,1);s.wpos=nn.Parameter(torch.zeros(17));s.bias=nn.Parameter(torch.zeros(1))
    def forward(s,ids,att,bi,st):
        H=s.b(input_ids=ids,attention_mask=att).last_hidden_state[:,1:-1]
        mask=att[:,1:-1].float()[...,None];h=s.drop(torch.nn.functional.gelu(s.inp(s.ln(H))))
        for c,nm in zip(s.convs,s.norms):h=h+s.drop(torch.nn.functional.gelu(nm(c(h.transpose(1,2)).transpose(1,2))))*mask
        z=s.out(h).squeeze(-1);idx=st[:,None]+torch.arange(17,device=z.device)[None];zs=z[bi[:,None],idx]
        return (zs*torch.softmax(s.wpos,0)[None]*17).mean(1)+s.bias
def batch(cs,seqs,mem,start):
    t=tok([seqs[c] for c in cs],return_tensors="pt",padding=True);bi=[];st=[];rows=[]
    for k,c in enumerate(cs):
        for r in mem[c]:bi.append(k);st.append(int(start[r]));rows.append(r)
    return t["input_ids"].to(dev),t["attention_mask"].to(dev),torch.tensor(bi).to(dev),torch.tensor(st).to(dev),np.array(rows)
def bucketed(cs,bs,rng):
    cs=rng.permutation(cs);o=[]
    for i in range(0,len(cs),bs*8):
        ch=sorted(cs[i:i+bs*8],key=lambda c:ltr[c]);o+=[ch[j:j+bs] for j in range(0,len(ch),bs)]
    rng.shuffle(o);return o
BS=24
def fit(train_c,pred):
    torch.manual_seed(seed);rng=np.random.RandomState(seed);m=Net().to(dev)
    hp=[p for k,p in m.named_parameters() if not k.startswith("b.")]
    opt=torch.optim.AdamW([{"params":m.b.parameters(),"lr":LR},{"params":hp,"lr":1e-3}],weight_decay=.01)
    nb=len(bucketed(train_c,BS,rng));sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[LR,2e-3],total_steps=EP*nb+5,pct_start=.1)
    for ep in range(EP):
        m.train()
        for cs in bucketed(train_c,BS,rng):
            ids,att,bi,st,rows=batch(cs,qtr,mtr,str_);loss=nn.functional.binary_cross_entropy_with_logits(m(ids,att,bi,st),torch.tensor(y[rows]).to(dev))
            opt.zero_grad();loss.backward();opt.step();sch.step()
    m.eval();res=[]
    with torch.no_grad():
        for (cl,seqs,mem,start,N) in pred:
            o=np.zeros(N)
            for i in range(0,len(cl),32):
                ids,att,bi,st,rows=batch(cl[i:i+32],seqs,mem,start);o[rows]=torch.sigmoid(m(ids,att,bi,st)).cpu().numpy()
            res.append(o)
    return res
oof=np.zeros(n);t0=time.time()
for f in range(5):
    tc=np.where(cfold!=f)[0];vc=np.where(cfold==f)[0];o=fit(tc,[(vc,qtr,mtr,str_,n)])[0];vm=rowfold==f;oof[vm]=o[vm]
    print("fold",f,round(auc(y[vm],oof[vm]),4),f"{time.time()-t0:.0f}s",flush=True)
print("CV AUC",round(auc(y,oof),4),flush=True)
pt=fit(np.arange(len(ltr)),[(np.arange(len(lte)),qte,mte,ste,len(cte))])[0]
np.save(f"oof_fs_{out}.npy",oof);np.save(f"test_fs_{out}.npy",pt);print("saved",flush=True)
