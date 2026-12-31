"""Scores of the blind reading of replies to long texts. usage: tally120.py NAME TEXT,TEXT...     reads long/NAME_key.json and long/NAME_reader{1,2}_TEXT.json
95% intervals over the texts and questions for the difference to replies that differ in rounding only (batch/exact), drawn text by text."""
import json, random, sys; random.seed(0); name, texts = sys.argv[1], sys.argv[2].split(","); K = json.load(open(f"long/{name}_key.json")); I = []; same = n = 0
for t in texts:
    S = [json.load(open(f"long/{name}_reader{j}_{t}.json")) for j in (1, 2)]
    for s in S: assert [x["item"] for x in s] == list(range(1, len(K[t]) + 1)), (t, "items")
    for i, k in enumerate(K[t]):
        r = dict(text=t, kind=k["kind"], n=S[0][i]["n_facts"]); assert S[1][i]["n_facts"] == r["n"], (t, i, "facts")
        for l, w in zip("ABCDEFGHIJKL", k["order"]): r[w] = [s[i][l] for s in S]; n += 1; same += S[0][i][l]["meaning"] == S[1][i][l]["meaning"]
        I.append(r)
W = [w for w in I[0] if w not in ("text", "kind", "n", "again")]; print(f"readers agree on the meaning of {same} of {n} replies")
def table(rows, title):
    print(f"\n{title}\n| Way of reading / answering | Meaning same / differs / broken | Points | Quality (0-2) |\n|---|---|---|---|")
    for w in W:
        x = [s for r in rows for s in r[w]]; m = [s["meaning"] for s in x]
        print(f"| {w} | " + " / ".join(f"{m.count(v) / 2:g}" for v in (2, 1, 0)) + f" | {sum(s['facts'] for s in x) / 2:g} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} |")
for size in sorted({t.split("_")[0] for t in texts}): table([r for r in I if r["text"].startswith(size + "_")], f"{size[1:]}000 tokens, {sum(t.startswith(size + '_') for t in texts)} texts")
for kind in ("notes", "thing", "start", "content", "whole"): table([r for r in I if r["kind"] == kind], f"question: {kind}")
if "batch/exact" in W:
    print()
    for w in W:
        if w == "batch/exact": continue
        for f in ("facts", "quality"):
            d = {t: [sum(a[f] - b[f] for a, b in zip(r[w], r["batch/exact"])) / 2 for r in I if r["text"] == t] for t in texts}; z = []
            for _ in range(4000): x = [v for t in random.choices(texts, k=len(texts)) for v in random.choices(d[t], k=len(d[t]))]; z.append(sum(x) / len(x))
            z.sort(); a = [v for t in texts for v in d[t]]; print(f"{w} against other rounding, {f} per question: {sum(a) / len(a):+.2f}, 95% {z[100]:+.2f} to {z[3900]:+.2f}")
