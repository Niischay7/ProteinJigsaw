import torch,numpy as np,pandas as pd,sys
from transformers import AutoTokenizer,AutoModel
name,tag=sys.argv[1],sys.argv[2]
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to("mps")
nl=m.config.num_hidden_layers;LY=sorted(set(max(1,round(nl*f)) for f in(.25,.4,.55,.7,.85,1.0)));print(tag,"layers",LY,flush=True)
def emb(seqs):
    out=[]
    for i in range(0,len(seqs),128):
        b=tok(list(seqs[i:i+128]),return_tensors="pt",padding=True).to("mps")
        with torch.no_grad():hs=m(**b,output_hidden_states=True).hidden_states
        f=[]
        for l in LY:
            h=hs[l][:,1:-1];f+=[h.mean(1),h[:,6:11].mean(1)]   # whole-window mean, central-5 mean
        out.append(torch.stack(f,1).half().cpu().numpy())
    return np.concatenate(out)
for f in("train","test"):
    np.save(f"L_{tag}_{f}.npy",emb(pd.read_csv(f+".csv").sequence.values));print(f,flush=True)
