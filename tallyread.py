"""Scores of the blind reading after reading in different ways, by two readers; 95% intervals over the chats for the difference to replies that differ in
rounding only (batch)."""
import json, random; random.seed(0); NAME = {"all": "everything, hidden copy", "batch": "everything, other rounding", "far0": "start and newest only", "far1024": "and 1024 far tokens", "far4096": "and 4096 far tokens"}
K = json.load(open("reading_key.json")); S = [json.load(open(f"reading/reader{j}.json")) for j in (1, 2)]; R = {}; same = twin = n = 0
for s in S: assert [x["item"] for x in s] == list(range(1, len(K) + 1))
for i, (g, c, o) in enumerate(K):
    r = dict(n=S[0][i]["n_facts"]); R.setdefault(g, []).append(r); R.setdefault("sum", []).append(r)
    for l, v in zip("ABCDEF", o): r[v] = [s[i][l] for s in S]; same += S[0][i][l]["meaning"] == S[1][i][l]["meaning"]; n += 1
    twin += sum(a == b for a, b in zip(r["far1024"], r["again"]))
print(f"readers agree on the meaning of {same} of {n} replies; a reply shown twice scored alike {twin} of {2 * len(K)} times")
for g, t in (("longe", "8 chats, hidden facts"), ("longf", "4 questions about everything that was read"), ("longc", "4 chats, facts at the start"), ("sum", "all 16")):
    rows = R[g]; print(f"\n{t}\n| Read | Meaning same / differs / broken | Points | Quality (0-2) |\n|---|---|---|---|")
    for v in NAME: x = [s for r in rows for s in r[v]]; m = [s["meaning"] for s in x]; print(f"| {NAME[v]} | " + " / ".join(f"{m.count(i) / 2:g}" for i in (2, 1, 0)) + f" | {sum(s['facts'] for s in x) / 2:g} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} |")
    for v in ("far0", "far1024", "far4096"):
        for f in ("facts", "quality"): d = [sum(a[f] - b[f] for a, b in zip(r[v], r["batch"])) / 2 for r in rows]; z = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(4000)); print(f"  {NAME[v]} against other rounding, {f} per chat: {sum(d) / len(d):+.2f}, 95% {z[100]:+.2f} to {z[3900]:+.2f}")
