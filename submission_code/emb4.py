import torch,numpy as np,pandas as pd,sys
from transformers import AutoTokenizer,AutoModel
name,tag=sys.argv[1],sys.argv[2]
tok=AutoTokenizer.from_pretrained(name);m=AutoModel.from_pretrained(name).eval().to("mps")
nl=m.config.num_hidden_layers;LY=[max(1,round(nl*.25)),round(nl*.55),nl]
def emb(seqs):
    out=[]
    for i in range(0,len(seqs),128):
        b=tok(list(seqs[i:i+128]),return_tensors="pt",padding=True).to("mps")
        with torch.no_grad():hs=m(**b,output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[l][:,1:-1] for l in LY],2).half().cpu().numpy())   # N,17,3,d
    return np.concatenate(out)
for f in("train","test"):
    np.save(f"P_{tag}_{f}.npy",emb(pd.read_csv(f+".csv").sequence.values));print(f,flush=True)
