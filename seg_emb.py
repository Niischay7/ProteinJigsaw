import numpy as np,pandas as pd,torch,sys
sys.path.insert(0,'.')
from transformers import AutoTokenizer,AutoModel
from seqgraph import graph,layout
name,tag=sys.argv[1],sys.argv[2];dev="mps"
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to(dev);nl=m.config.num_hidden_layers;LY=[max(1,round(nl*.25)),nl]
def build(S):
    S=list(S);comp,pos=layout(graph(S));C=comp.max()+1;segs=[]
    for c in range(C):
        ids=np.where(comp==c)[0];p0=pos[ids].min();ln=pos[ids].max()-p0+17;ch=[None]*ln
        for i in ids:
            for t,a in enumerate(S[i]):
                if ch[pos[i]-p0+t] is None:ch[pos[i]-p0+t]=a
        segs.append("".join(a or "A" for a in ch))
    start=pos-np.array([pos[comp==comp[i]].min() for i in range(len(S))]) if False else None
    p0s=np.array([pos[comp==c].min() for c in range(C)]);start=pos-p0s[comp]
    return comp,start,segs
for f in("train","test"):
    comp,start,segs=build(pd.read_csv(f+".csv").sequence.values);C=len(segs);lens=np.array([len(s) for s in segs]);off=np.concatenate([[0],np.cumsum(lens)])
    R=np.zeros((off[-1],len(LY)*m.config.hidden_size),np.float16);order=np.argsort(lens)
    i=0
    while i<C:
        bs=64 if lens[order[i]]<=60 else (16 if lens[order[i]]<=200 else 4);B=order[i:i+bs];i+=bs
        t=tok([segs[c] for c in B],return_tensors="pt",padding=True,truncation=True,max_length=1022).to(dev)
        with torch.no_grad():hs=m(**t,output_hidden_states=True).hidden_states
        H=torch.cat([hs[l] for l in LY],-1).float().cpu().numpy()
        for k,c in enumerate(B):R[off[c]:off[c+1]]=H[k,1:1+lens[c]]
    assert np.isfinite(R.astype(np.float32)).all()
    np.save(f"seg_{tag}_{f}_R.npy",R);np.savez(f"seg_{tag}_{f}_meta.npz",comp=comp,start=start,off=off,lens=lens,seqs=np.array(segs));print(f,"segments",C,"residues",off[-1],"max len",lens.max(),flush=True)
