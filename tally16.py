import json, random
S = json.load(open("judge16/scores.json")); K = json.load(open("judge16_key.json")); assert [s["item"] for s in S] == list(range(1, 17)); D = {}
N = sum(s["n_facts"] for s in S); print("reference facts", sum(s["ref"]["facts"] for s in S), "/", N, "quality", sum(s["ref"]["quality"] for s in S) / 16)
for i, (s, k) in enumerate(zip(S, K)):
    for l, v in zip("ABCDEF", k): D.setdefault(v, {})[i] = s[l]
for v in ("exact", "q8 exact", "0.0001", "0.0001s", "0.001", "0.001s"):
    x = D[v]; nf = sum(S[i]["n_facts"] for i in x); m = [y["meaning"] for y in x.values()]
    print(f"{v:9s} n={len(x)} meaning {[m.count(i) for i in (2, 1, 0)]} facts {sum(y['facts'] for y in x.values())}/{nf} quality {sum(y['quality'] for y in x.values()) / len(x):.2f} {m} | first 8: {[m[:8].count(i) for i in (2, 1, 0)]}")
print("duplicate scored the same:", sum(D["dup"][i] == D["0.0001s"][i] for i in D["dup"]), "/", len(D["dup"]))
random.seed(0)
for a, b in (("0.001s", "0.001"), ("0.0001s", "exact"), ("0.001s", "exact")):
    for f in ("facts", "quality"): d = [D[a][i][f] - D[b][i][f] for i in range(16)]; z = sorted(sum(random.choices(d, k=16)) / 16 for _ in range(4000)); print(a, "-", b, f, round(sum(d) / 16, 2), "95%", round(z[100], 2), round(z[3900], 2))
