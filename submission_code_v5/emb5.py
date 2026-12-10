import torch,numpy as np,pandas as pd,sys
from transformers import AutoTokenizer,T5EncoderModel
name,tag,kind=sys.argv[1],sys.argv[2],sys.argv[3]
dev="mps";bs=int(sys.argv[4]) if len(sys.argv)>4 else 64
from huggingface_hub import hf_hub_download
if kind=="prot":
    import sentencepiece as spm
    sp=spm.SentencePieceProcessor(model_file=hf_hub_download(name,"spiece.model"));M={c:sp.piece_to_id("▁"+c) for c in "ACDEFGHIKLMNPQRSTVWY"}
else:
    v=AutoTokenizer.from_pretrained(name).get_vocab();M={c:v[c] for c in "ACDEFGHIKLMNPQRSTVWY"}
print("vocab ids",M,flush=True)
class B(dict):
    def to(s,d):return {k:x.to(d) for k,x in s.items()}
def prep(ss):
    ids=torch.tensor([[M[c] for c in s]+[1] for s in ss]);return B(input_ids=ids,attention_mask=torch.ones_like(ids))
m=T5EncoderModel.from_pretrained(name,torch_dtype=torch.float32).eval().to(dev)
nl=m.config.num_layers;LY=sorted(set(max(1,round(nl*f)) for f in(.25,.4,.55,.7,.85,1.0)));P_LY=[max(1,round(nl*.25)),round(nl*.55),nl];print(tag,"layers",nl,LY,P_LY,flush=True)
def emb(seqs):
    Lo,Po=[],[]
    for i in range(0,len(seqs),bs):
        b=prep(seqs[i:i+bs]).to(dev)
        with torch.no_grad():hs=m(**b,output_hidden_states=True).hidden_states
        f=[]
        for l in LY:h=hs[l][:,:17];f+=[h.mean(1),h[:,6:11].mean(1)]
        Lo.append(torch.stack(f,1).cpu().numpy())
        Pt=torch.stack([hs[l][:,:17] for l in P_LY],2);Pt=(Pt-Pt.mean(-1,keepdim=True))/(Pt.std(-1,keepdim=True)+1e-6);Po.append(Pt.half().cpu().numpy())
    return np.concatenate(Lo),np.concatenate(Po)
for f in("train","test"):
    S=list(pd.read_csv(f+".csv").sequence.values);L,P=emb(S)
    assert np.isfinite(L).all() and np.isfinite(P.astype(np.float32)).all(),"non-finite embeddings"
    np.save(f"L_{tag}_{f}.npy",L);np.save(f"P_{tag}_{f}.npy",P);print(f,L.shape,P.shape,flush=True)
