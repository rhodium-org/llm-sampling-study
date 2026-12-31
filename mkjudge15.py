import json, os, random
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("model-15"); random.seed(11); P=json.load(open("prompts.json"))
V=["q2_k.-1","f16.0.10","f16.0.15","q3_k.-1","q4_k.-1"]
rd=lambda v:[tok.decode(list(map(int,l.split()))[:120],skip_special_tokens=True).strip() for l in open(f"gen15/{v}").read().strip("\n").split("\n")]
R=rd("f16.-1"); D={v:rd(v) for v in V}; assert all(len(x)==len(P) for x in [R,*D.values()]); key=[]; t=""
for i,p in enumerate(P):
    o=V[:]; random.shuffle(o); key.append(o); t+=f"\n\n######## ITEM {i+1}\n\n[PROMPT]\n{p}\n\n[REFERENCE]\n{R[i]}\n"
    for l,v in zip("ABCDE",o): t+=f"\n[{l}]\n{D[v][i]}\n"
os.makedirs("judge15",exist_ok=True); open("judge15/sheet.txt","w").write(t); json.dump(key,open("judge15_key.json","w"))
print({v:sum(a==b for a,b in zip(D[v],R)) for v in V},"identical of",len(P),len(t))
