import json
S = json.load(open("judgelong/scores.json")); K = json.load(open("judgelong_key.json")); assert [s["item"] for s in S] == list(range(1, 9)); D = {}
N = sum(s["n_facts"] for s in S); print("reference facts", sum(s["ref"]["facts"] for s in S), "/", N, "quality", sum(s["ref"]["quality"] for s in S) / 8)
for s, k in zip(S, K):
    for l, v in zip("ABCDEF", k): D.setdefault(v, []).append(s[l])
for v in ("exact", "0.001", "0.001s", "0.01", "0.01s", "0.05s"):
    m = [x["meaning"] for x in D[v]]; print(f"{v:7s} meaning same/differs/broken {[m.count(i) for i in (2, 1, 0)]}  facts {sum(x['facts'] for x in D[v])}/{N}  quality {sum(x['quality'] for x in D[v]) / 8:.2f}  per item {m}")
