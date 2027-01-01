"""Scores of the blind reading of replies to long texts by two readers, two different models. usage: tally120.py NAME TEXT,TEXT...
Reads long/NAME_key.json and long/NAME_reader1_TEXT.json, long/NAME_reader2_TEXT.json. The intervals (95%) are for the difference to replies that differ in
rounding only (batch/exact); texts are drawn first, then questions, because the questions about one text share one reading. At the end the decisions of REQ-0024 and
REQ-0025 of the study's graph, which were written before the scores they are about."""
import json, random, sys; random.seed(0); name, texts = sys.argv[1], sys.argv[2].split(","); K = json.load(open(f"long/{name}_key.json")); I = []; same = {"meaning": 0, "facts": 0, "quality": 0}; n = 0; twin = [0, 0]
for t in texts:
    S = [json.load(open(f"long/{name}_reader{j}_{t}.json")) for j in (1, 2)]
    for s in S: assert [x["item"] for x in s] == list(range(1, len(K[t]) + 1)), (t, "items")
    for i, k in enumerate(K[t]):
        r = dict(text=t, kind=k["kind"], n=S[0][i]["n_facts"]); assert S[1][i]["n_facts"] == r["n"], (t, i, "facts"); a, b = [{w: S[j][i][l] for l, w in zip("ABCDEFGHIJKL", k["order"][j])} for j in (0, 1)]; last = [w for w in a if w not in ("again", "all/exact")]
        for w in a:
            r[w] = [a[w], b[w]]; n += 1
            for f in same: same[f] += a[w][f] == b[w][f]
        I.append(r)
        for j, x in enumerate((a, b)): twin[j] += any(x["again"] == x[w] for w in last)
W = [w for w in I[0] if w not in ("text", "kind", "n", "again")]; W.sort(key=lambda w: (w != "all/exact", w != "batch/exact", w)); NAME = {"all/exact": "everything / normal, hidden copy", "batch/exact": "everything, other rounding / normal"}
print(f"the two models give the same meaning score to {same['meaning']} of {n} replies, the same number of points to {same['facts']}, the same quality to {same['quality']}")
def table(rows, title):
    print(f"\n{title}\n| Read / answered | Meaning same / differs / broken | Points | Quality (0-2) | by reader 1 | by reader 2 |\n|---|---|---|---|---|---|")
    for w in W:
        x = [s for r in rows for s in r[w]]; m = [s["meaning"] for s in x]; each = [f"{sum(r[w][j]['facts'] for r in rows)}, {sum(r[w][j]['quality'] for r in rows) / len(rows):.2f}" for j in (0, 1)]
        print(f"| {NAME.get(w, w)} | " + " / ".join(f"{m.count(v) / 2:g}" for v in (2, 1, 0)) + f" | {sum(s['facts'] for s in x) / 2:g} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} | {each[0]} | {each[1]} |")
for size in sorted({t.split("_")[0] for t in texts}): table([r for r in I if r["text"].startswith(size + "_")], f"{size[1:]}000 tokens, {sum(t.startswith(size + '_') for t in texts)} texts")
for kind in ("notes", "thing", "start", "content", "whole"): table([r for r in I if r["kind"] == kind], f"question: {kind}")
if "batch/exact" in W:
    print()
    for size in sorted({t.split("_")[0] for t in texts}):
        T = [t for t in texts if t.startswith(size + "_")]
        for w in W:
            if w in ("batch/exact", "all/exact"): continue
            out = []
            for f in ("facts", "quality"):
                d = {t: [sum(a[f] - b[f] for a, b in zip(r[w], r["batch/exact"])) / 2 for r in I if r["text"] == t] for t in T}; z = []
                for _ in range(4000): x = [v for t in random.choices(T, k=len(T)) for v in random.choices(d[t], k=len(d[t]))]; z.append(sum(x) / len(x))
                z.sort(); a = [v for t in T for v in d[t]]; out.append(f"{f} {sum(a) / len(a):+.2f} ({z[100]:+.2f} to {z[3900]:+.2f})")
            print(f"{size[1:]}000 tokens, {w} against other rounding, per question: " + ", ".join(out))
    print(); P = lambda w, size="": sum(s["facts"] for r in I if r["text"].startswith(size) for s in r[w]) / 2; sizes = sorted({t.split("_")[0] for t in texts}); ok = lambda x: "yes" if x else "NO"
    if "word1024/exact" in W and "far1024/exact" in W: print(f"the new choice of far tokens replaces the published one: {ok(P('word1024/exact') >= P('far1024/exact'))} ({P('word1024/exact'):g} against {P('far1024/exact'):g} points)")
    for w, what in (("word4096/exact", "reading with 4096 far tokens"), ("all/b0.25", "answering with 25% guided blocks"), ("word4096/b0.25", "both together")):
        if w in W: print(f"{what} at these lengths: {ok(all(P(w, z) >= .9 * P('batch/exact', z) for z in sizes))} (" + ", ".join(f"{z[1:]}000 tokens: {P(w, z):g} points, other rounding {P('batch/exact', z):g}" for z in sizes) + ")")
