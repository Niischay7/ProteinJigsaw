import torch,numpy as np,pandas as pd,sys,time,torch.nn as nn
from transformers import AutoTokenizer,AutoModel
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
name,tag,EP,LR,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]);dev="mps"
tr=pd.read_csv("train.csv");te=pd.read_csv("test.csv");y=tr.label.values.astype(np.float32);n=len(y);g=np.arange(n)*5//n
tok=AutoTokenizer.from_pretrained(name);enc=lambda s:tok(list(s),return_tensors="pt",padding=True)["input_ids"]
ids=enc(tr.sequence.values);idt=enc(te.sequence.values)
class M(nn.Module):
    def __init__(s):
        super().__init__();s.b=AutoModel.from_pretrained(name);d=s.b.config.hidden_size
        s.h=nn.Sequential(nn.Dropout(.2),nn.Linear(19*d,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,1))
    def forward(s,x):return s.h(s.b(input_ids=x,attention_mask=(x!=tok.pad_token_id).long()).last_hidden_state[:,:19].flatten(1)).squeeze(-1)
def run(tri,pred):
    torch.manual_seed(seed);np.random.seed(seed);m=M().to(dev)
    opt=torch.optim.AdamW([{"params":m.b.parameters(),"lr":LR},{"params":m.h.parameters(),"lr":1e-3}],weight_decay=.01)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[LR,1e-3],total_steps=EP*(len(tri)//32),pct_start=.1)
    for ep in range(EP):
        m.train();p=np.random.permutation(tri)
        for i in range(0,len(p)-31,32):
            b=p[i:i+32];loss=nn.functional.binary_cross_entropy_with_logits(m(ids[b].to(dev)),torch.tensor(y[b]).to(dev))
            opt.zero_grad();loss.backward();opt.step();sch.step()
    m.eval();o=[]
    with torch.no_grad():
        for I in pred:o.append(np.concatenate([torch.sigmoid(m(I[i:i+256].to(dev))).cpu().numpy() for i in range(0,len(I),256)]))
    return o
oof=np.zeros(n);t0=time.time()
for f,(a,b) in enumerate(GroupKFold(5).split(np.zeros(n),y,g)):
    oof[b]=run(a,[ids[b]])[0];print("fold",f,round(auc(y[b],oof[b]),4),f"{time.time()-t0:.0f}s",flush=True)
print("CV AUC",round(auc(y,oof),4),flush=True);np.save(f"oof_ft_{tag}.npy",oof)
np.save(f"test_ft_{tag}.npy",run(np.arange(n),[idt])[0]);print("saved",flush=True)
