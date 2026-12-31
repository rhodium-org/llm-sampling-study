import json, random
random.seed(7); V=["res3bit","plain3bit","gate70","q4","elim64"]
import os; P=json.load(open("prompts.json")); R=json.load(open("rep_full.json"))
D={v:json.load(open(f"rep_{v}.json")) for v in V}; key=[]; t=""
for i,p in enumerate(P):
    o=V[:]; random.shuffle(o); key.append(o); t+=f"\n\n######## ITEM {i+1}\n\n[PROMPT]\n{p}\n\n[REFERENCE]\n{R[i]}\n"
    for l,v in zip("ABCDE",o): t+=f"\n[{l}]\n{D[v][i]}\n"
import os
os.makedirs("judge",exist_ok=True); open("judge/sheet.txt","w").write(t); json.dump(key,open("judge_key.json","w"))
print({v:sum(a==b for a,b in zip(D[v],R)) for v in V},"word-for-word identical of",len(P)); print(len(t))
