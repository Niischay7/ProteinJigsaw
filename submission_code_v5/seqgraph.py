import numpy as np
from collections import deque
MAXS=8
def shift(a,b):
    for k in range(1,MAXS+1):
        if a[k:]==b[:-k]:return k
        if b[k:]==a[:-k]:return -k
    return 0
def graph(S,K=9):
    S=list(S);N=len(S);idx={}
    for i,s in enumerate(S):
        for j in range(len(s)-K+1):idx.setdefault(s[j:j+K],set()).add(i)
    adj=[[] for _ in range(N)];seen=set()
    for i,s in enumerate(S):
        c=set()
        for j in range(len(s)-K+1):c|=idx[s[j:j+K]]
        for j in c:
            if j<=i or (i,j) in seen:continue
            seen.add((i,j));k=shift(S[i],S[j])
            if k:adj[i].append((j,k));adj[j].append((i,-k))
    return adj
def layout(adj):
    N=len(adj);comp=-np.ones(N,int);pos=np.zeros(N,int);c=0
    for s in range(N):
        if comp[s]>=0:continue
        comp[s]=c;q=deque([s])
        while q:
            u=q.popleft()
            for v,k in adj[u]:
                if comp[v]<0:comp[v]=c;pos[v]=pos[u]+k;q.append(v)
        c+=1
    return comp,pos
