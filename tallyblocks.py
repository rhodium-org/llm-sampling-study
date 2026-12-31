"""Scores of the blind reading of guided blocks by two readers, and 95% intervals over the chats for the difference to replies that differ in rounding only (t7)."""
import json, random; random.seed(0); NAME = {"t7": "exact, other rounding", "b0.25": "guided blocks, 25%", "b0.125": "guided blocks, 12.5%", "0.001s": "0.1% cut, sampled", "exact": "exact, hidden copy", "again": "guided blocks, 25%, hidden copy"}
def table(title, rows):                                     # rows: per item {version: [score of reader 1, of reader 2]}
    print(f"\n{title}\n| Attention | Meaning same / differs / broken | Points | Quality (0-2) |\n|---|---|---|---|")
    for v in ("exact", "t7", "b0.25", "b0.125", "0.001s"):
        x = [s for r in rows for s in r[v]]; m = [s["meaning"] for s in x]; k = len(rows[0][v]); print(f"| {NAME[v]} | " + " / ".join(f"{m.count(i) / k:g}" for i in (2, 1, 0)) + f" | {sum(s['facts'] for s in x) / k:g} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} |")
    for v in ("b0.25", "b0.125", "0.001s"):
        for f in ("meaning", "facts", "quality"): d = [sum(a[f] - b[f] for a, b in zip(r[v], r["t7"])) / len(r[v]) for r in rows]; z = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(4000)); print(f"  {NAME[v]} against other rounding, {f}: {sum(d) / len(d):+.2f}, 95% {z[100]:+.2f} to {z[3900]:+.2f}")
R = {}
for name in ("facts", "docs"):
    K = json.load(open(f"judgeblocks_{name}_key.json")); S = [json.load(open(f"judgeblocks/{name}_reader{j}.json")) for j in (1, 2)]; same = twin = n = 0
    for s in S: assert [x["item"] for x in s] == list(range(1, len(K) + 1)), name
    for i, (g, c, o) in enumerate(K):
        r = dict(n=S[0][i]["n_facts"]); R.setdefault(g if name == "docs" or g == "longc" else "short", []).append(r)
        for l, v in zip("ABCDEF", o): r[v] = [s[i][l] for s in S]; same += S[0][i][l]["meaning"] == S[1][i][l]["meaning"]; n += 1
        twin += sum(a == b for a, b in zip(r["b0.25"], r["again"]))
    print(f"{name}: readers agree on the meaning of {same} of {n} replies; a reply shown twice scored alike {twin} of {2 * len(K)} times")
table("16 chats of 5000 to 7400 tokens", R["short"]); table("4 chats of 24000 to 30000 tokens", R["longc"]); table("6 questions about a whole document", R["longd"])
