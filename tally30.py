"""Scores of the blind reading of the 16 chats of 12000 to 30000 tokens by two readers, two different models: long/t30_reader1.json, long/t30_reader2.json.
95% intervals over the chats for the difference to replies that differ in rounding only (batch) and to 1024 far tokens at random.
usage: tally30.py, or for another set of sheets: tally30.py both. At the end the decision of REQ-0025 of the study's graph."""
import json, random, sys; random.seed(0); name = sys.argv[1] if len(sys.argv) > 1 else "t30"; K = json.load(open(f"long/{name}_key.json")); S = [json.load(open(f"long/{name}_reader{j}.json")) for j in (1, 2)]; I = []; same = {"meaning": 0, "facts": 0, "quality": 0}; n = 0; twin = [0, 0]
NAME = {"all": "everything, hidden copy", "batch": "everything, other rounding", "far1024": "1024 far tokens at random", "lim1024": "the same, weights up to 16", "word1024": "half of them by rare words", "word4096": "4096, half of them by rare words"}
PAIRS = (("far1024", "batch"), ("lim1024", "batch"), ("word1024", "batch"), ("word4096", "batch"), ("lim1024", "far1024"), ("word1024", "far1024")); twice = "word1024"
if name != "t30":
    NAME = {"all/exact": "everything / normal, hidden copy", "batch/exact": "everything, other rounding / normal", "all/b0.25": "everything / 25% guided blocks", "word4096/exact": "4096 far tokens / normal", "word4096/b0.25": "4096 far tokens / 25% guided blocks"}
    PAIRS = [(w, "batch/exact") for w in list(NAME)[2:]]; twice = "word4096/b0.25"
for s in S: assert [x["item"] for x in s] == list(range(1, len(K) + 1))
for i, k in enumerate(K):
    a, b = [{w: S[j][i][l] for l, w in zip("ABCDEFG", k["order"][j])} for j in (0, 1)]; assert S[0][i]["n_facts"] == S[1][i]["n_facts"], i + 1; r = dict(set=k["set"], n=S[0][i]["n_facts"]); I.append(r)
    for j, x in enumerate((a, b)): twin[j] += x["again"] == x[twice]
    for w in a:
        r[w] = [a[w], b[w]]; n += 1
        for f in same: same[f] += a[w][f] == b[w][f]
print(f"the two models give the same meaning score to {same['meaning']} of {n} replies, the same number of points to {same['facts']}, the same quality to {same['quality']}; a reply shown twice scored alike by reader 1 in {twin[0]}, by reader 2 in {twin[1]} of {len(K)} items")
for title, rows in (("all 16 chats", I), ("8 chats, hidden facts", [r for r in I if r["set"] == "longe"]), ("4 questions about everything that was read", [r for r in I if r["set"] == "longf"]), ("4 chats, facts at the start", [r for r in I if r["set"] == "longc"])):
    print(f"\n{title}\n| Far tokens | Meaning same / differs / broken | Points | Quality (0-2) | reader 1 | reader 2 |\n|---|---|---|---|---|---|")
    for w in NAME:
        x = [s for r in rows for s in r[w]]; m = [s["meaning"] for s in x]; each = [f"{sum(r[w][j]['facts'] for r in rows)}, {sum(r[w][j]['quality'] for r in rows) / len(rows):.2f}" for j in (0, 1)]
        print(f"| {NAME[w]} | " + " / ".join(f"{m.count(v) / 2:g}" for v in (2, 1, 0)) + f" | {sum(s['facts'] for s in x) / 2:g} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} | {each[0]} | {each[1]} |")
print()
for w, base in PAIRS:
    out = []
    for f in ("meaning", "facts", "quality"): d = [sum(a[f] - b[f] for a, b in zip(r[w], r[base])) / 2 for r in I]; z = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(4000)); out.append(f"{f} {sum(d) / len(d):+.2f} ({z[100]:+.2f} to {z[3900]:+.2f})")
    print(f"{NAME[w]} against {NAME[base]}: " + ", ".join(out))
if name != "t30":
    P = lambda w: sum(s["facts"] for r in I for s in r[w]) / 2; print(); what = {"all/b0.25": "answering with 25% guided blocks", "word4096/exact": "reading with 4096 far tokens", "word4096/b0.25": "both together"}
    for w, t in what.items(): print(f"{t} at 12000 to 30000 tokens: {'yes' if P(w) >= .9 * P('batch/exact') else 'NO'} ({P(w):g} points, other rounding {P('batch/exact'):g})")
