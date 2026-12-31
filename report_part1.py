"""One table from the results of run_part1.sh: sampling inside the layers, choosing the output token, the response of the winner."""
import glob, json
rd = lambda p: [json.load(open(f)) for f in sorted(glob.glob(p))]
print("Agreement with the full model's token when only a share of the terms of the last MLP matrix is summed, all 24 layers at once")
A = ["topk", "importance", "uniform", "hadamard"]; T = {a: {r["f"]: (r["agree"], d["n"]) for d in rd(f"out_layers_{a}_*.json") for r in d["rows"]} for a in A}
print("| Terms | Largest | Random, by importance | Random, uniform | Hadamard, then uniform |\n|---|---|---|---|---|")
for f in sorted(T["topk"]): print(f"| {f:.0%} | " + " | ".join(f"{T[a][f][0]:.0%}" if f in T[a] else "-" for a in A) + " |")
print("positions:", sorted({n for a in A for _, n in T[a].values()}))
print("\nChoosing the output token\n| Method | Agreement | Multiply-adds of the output layer |\n|---|---|---|")
H = {}
for d in rd("out_importance_halving*.json"):
    for h in d["halving"]: x = H.setdefault(h["m0"], [0, 0, 0]); x[0] += round(h["agree"] * h["n"]); x[1] += h["n"]; x[2] += h["cost"] * h["n"]
for m, (a, n, c) in sorted(H.items()): print(f"| elimination in rounds, first {m} values | {a}/{n} | {c / n:.1%} |")
for a in ("importance", "hadamard", "uniform"):
    for d in rd(f"out_{a}_search*.json"):
        for s in d["search"]: print(f"| stochastic search, {a}, {s['m']} values per test, r_b = {s['q']} | {s['agree']:.0%}, converged {s['converged']:.0%} | {s['cost']:.0%} |")
print("\nResponse of the full model's token to a sampled test")
for a in ("importance", "hadamard", "uniform"):
    for d in rd(f"out_{a}_response.json"):
        print(a); [print("  ", json.dumps(r)) for r in d["response"]]
