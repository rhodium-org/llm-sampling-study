import torch
from common import r_c_optimist
P=[torch.load(f"rc_{s}.pt") for s in range(4)]
cat=lambda k,s:torch.cat([torch.stack(p[k][s]) if k=="hist" else torch.tensor(p[k][s]) for p in P])
gap=torch.cat([torch.tensor(p["gap"]) for p in P]); easy=gap>gap.median(); n=len(gap)
rk=lambda x:x.float().argsort().argsort().float()
print("positions",n); print("coords block tests  q  | i   r_c votes>= | survivors mean/median easy/hard | lost: r_c  fixed-same-size | corr(gap,surv)")
for (b,T,q) in P[0]["hist"]:
    H,w=cat("hist",(b,T,q)),cat("win",(b,T,q)); R=cat("rank",b*T); seen=set()
    for i in (0,1,2,4,8,16,64,1e9):
        rc=r_c_optimist(q,i); k=int(rc*T+1e-9)+1        # strictly more than r_c
        if k in seen: continue
        seen.add(k); s=H[:,k:].sum(1).float(); K=s.mean()
        if K>30000: continue
        c=torch.corrcoef(torch.stack([rk(gap),rk(s)]))[0,1] if s.std()>0 else 0
        print(f"{b*T:4d} {b:3d} {T:3d} {q:5.2f} | {i:<6g} {rc:.3f} {k:3d} | {K:8.0f} {s.median():7.0f} {s[easy].mean():7.0f}/{s[~easy].mean():<7.0f} | {(w<k).sum():4d} {(R>=K).sum():4d} | {c:.2f}")
