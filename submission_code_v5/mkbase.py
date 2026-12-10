import numpy as np,sys
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
G={"ft":["ft_f35","ft_f35s1","ft_f150"],"head":["head_h35","head_h150","head_h35_150"],"lr":["lr_m35_0.0005","lr_m150_0.0005","lr_m650_0.0005"],"ankh":["head_hankh","lr_ankh_0.0005"]}
for extra in sys.argv[2:]:
    nm,ks=extra.split("=");G[nm]=ks.split("+")
LO=np.column_stack([np.mean([lg(np.load(f"oof_{k}.npy")) for k in ks],0) for ks in G.values()])
LT=np.column_stack([np.mean([lg(np.load(f"test_{k}.npy")) for k in ks],0) for ks in G.values()])
np.savez(f"base_{sys.argv[1]}.npz",LO=LO,LT=LT);print(list(G),LO.shape,LT.shape)
