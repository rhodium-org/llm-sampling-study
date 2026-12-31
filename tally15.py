import json,random
S=json.load(open("judge15/scores.json"));K=json.load(open("judge15_key.json"));assert len(S)==32 and [s["item"] for s in S]==list(range(1,33))
print("ref quality",sum(s["ref_quality"] for s in S)/32); D={}
for s,k in zip(S,K):
    for l,v in zip("ABCDE",k): D.setdefault(v,[]).append(s[l])
random.seed(0); ci=lambda z:[round(sorted(sum(random.choices(z,k=32))/32 for _ in range(4000))[i],2) for i in(100,3900)]
for v in ("q2_k.-1","f16.0.10","f16.0.15","q3_k.-1","q4_k.-1"):
    m,q=zip(*D[v]); print(f"{v:9s} meaning {[m.count(i) for i in(2,1,0)]} {sum(m)/32:.2f} | quality {[q.count(i) for i in(2,1,0)]} {sum(q)/32:.2f}")
for a,b in (("f16.0.10","q2_k.-1"),("f16.0.15","q3_k.-1"),("f16.0.10","q3_k.-1"),("q4_k.-1","f16.0.15")):
    for i,n in enumerate(("meaning","quality")): d=[x[i]-y[i] for x,y in zip(D[a],D[b])]; print(a,"-",b,n,round(sum(d)/32,2),ci(d))
