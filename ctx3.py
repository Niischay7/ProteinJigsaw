import numpy as np,pandas as pd,torch,sys
from transformers import AutoTokenizer,AutoModel
from graphlib import graph,layout
name,tag=sys.argv[1],sys.argv[2]
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to("mps")
def embed(S):
    S=list(S);comp,pos=layout(graph(S));N=len(S);out=np.zeros((N,m.config.hidden_size),np.float32);segs=[]
    for c in range(comp.max()+1):
        ids=np.where(comp==c)[0];p0=pos[ids].min();ln=pos[ids].max()-p0+17;ch=[None]*ln
        for i in ids:
            for t,a in enumerate(S[i]):
                if ch[pos[i]-p0+t] is None:ch[pos[i]-p0+t]=a
        segs.append((ids,p0,"".join(a or "A" for a in ch)))
    segs.sort(key=lambda x:len(x[2]))
    for b in range(0,len(segs),64):
        B=segs[b:b+64];t=tok([x[2] for x in B],return_tensors="pt",padding=True).to("mps")
        with torch.no_grad():h=m(**t).last_hidden_state.cpu().numpy()
        for (ids,p0,sq),hh in zip(B,h):
            for i in ids:o=pos[i]-p0;out[i]=hh[1+o:1+o+17].mean(0)
    return out,comp.max()+1
for f in("train","test"):
    e,nc=embed(pd.read_csv(f+".csv").sequence.values);np.save(f"esm_{tag}_{f}.npy",e);print(f,"components",nc,flush=True)
