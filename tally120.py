"""Scores of the blind reading of replies to long texts by two readers, two different models. usage: tally120.py NAME TEXT,TEXT... [NAME TEXT,TEXT...]
Reads long/NAME_key.json and long/NAME_reader1_TEXT.json, long/NAME_reader2_TEXT.json; a table shows the ways that all its texts have. The intervals (95%) are
for the difference to replies that differ in rounding only (batch/exact), in points, quality and the share with the same meaning; texts are drawn first, then questions, because the questions about one text share one
reading. At the end the decisions of REQ-0024, REQ-0025 and REQ-0026 of the study's graph, which were written before the scores they are about."""
import itertools, json, random, sys; random.seed(0); I = []; same = {"meaning": 0, "facts": 0, "quality": 0}; n = 0; REF, YARD = "all/exact", "batch/exact"
for name, texts in zip(sys.argv[1::2], sys.argv[2::2]):
    K = json.load(open(f"long/{name}_key.json"))
    for t in texts.split(","):
        S = [json.load(open(f"long/{name}_reader{j}_{t}.json")) for j in (1, 2)]
        for s in S: assert [x["item"] for x in s] == list(range(1, len(K[t]) + 1)), (t, "items")
        for i, k in enumerate(K[t]):
            assert S[0][i]["n_facts"] == S[1][i]["n_facts"], (t, i + 1, "facts"); a, b = [{w: S[j][i][l] for l, w in zip("ABCDEFGHIJKL", k["order"][j])} for j in (0, 1)]
            I.append(dict(text=t, size=t.split("_")[0], kind=k["kind"], n=S[0][i]["n_facts"], got={w: [a[w], b[w]] for w in a if w != "again"}))
            for w in a:
                n += 1
                for f in same: same[f] += a[w][f] == b[w][f]
NAME = {REF: "everything / normal, hidden copy", YARD: "everything, other rounding / normal", "all/b0.25": "everything / 25% guided blocks", "far1024/exact": "1024 far tokens at random / normal",
        "word1024/exact": "1024, half by rare words / normal", "word4096/exact": "4096, half by rare words / normal", "word4096/b0.25": "4096, half by rare words / 25% guided blocks",
        "all/b0.25w": "everything / 25% guided blocks with words", "word4096/b0.25w": "4096, half by rare words / 25% guided blocks with words"}
for r in I: assert set(r["got"]) <= set(NAME), ("a way without a name", set(r["got"]) - set(NAME))
def ways(rows): return [w for w in NAME if all(w in r["got"] for r in rows)]
def points(rows, w): return sum(s["facts"] for r in rows for s in r["got"][w]) / 2
def table(rows, title):
    print(f"\n{title}\n| Read / answered | Meaning same / differs / broken | Points | Quality (0-2) | by reader 1 | by reader 2 |\n|---|---|---|---|---|---|")
    for w in ways(rows):
        x = [s for r in rows for s in r["got"][w]]; m = [s["meaning"] for s in x]; each = [f"{sum(r['got'][w][j]['facts'] for r in rows)}, {sum(r['got'][w][j]['quality'] for r in rows) / len(rows):.2f}" for j in (0, 1)]
        print(f"| {NAME[w]} | " + " / ".join(f"{m.count(v) / 2:g}" for v in (2, 1, 0)) + f" | {points(rows, w):g} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} | {each[0]} | {each[1]} |")
def texts(rows): return sorted({r["text"] for r in rows})
def count(rows): return f"{len(texts(rows))} text" + "s" * (len(texts(rows)) > 1)
print(f"the two models give the same meaning score to {same['meaning']} of {n} replies, the same number of points to {same['facts']}, the same quality to {same['quality']}")
sizes = sorted({r["size"] for r in I}); part = [r for r in I if "far1024/exact" in r["got"]]
for z in sizes:
    rows = [r for r in I if r["size"] == z]; table(rows, f"{z[1:]}000 tokens, {count(rows)}"); some = [r for r in rows if r in part]
    if 0 < len(some) < len(rows): table(some, f"{z[1:]}000 tokens, the {count(some)} that were also read with 1024 far tokens")
for kind in ("notes", "thing", "start", "content", "whole"): table([r for r in I if r["kind"] == kind], f"question: {kind}")
print()
for z in sizes:
    rows = [r for r in I if r["size"] == z]
    for w in NAME:
        have = [r for r in rows if w in r["got"]]; T = texts(have)
        if w in (REF, YARD) or not have: continue
        out = []
        for f in ("facts", "quality"):
            d = {t: [sum(a[f] - b[f] for a, b in zip(r["got"][w], r["got"][YARD])) / 2 for r in have if r["text"] == t] for t in T}; x = []
            for _ in range(4000): v = [u for t in random.choices(T, k=len(T)) for u in random.choices(d[t], k=len(d[t]))]; x.append(sum(v) / len(v))
            x.sort(); v = [u for t in T for u in d[t]]; out.append(f"{f} {sum(v) / len(v):+.2f} ({x[100]:+.2f} to {x[3900]:+.2f})")
        print(f"{z[1:]}000 tokens, {count(have)}, {NAME[w]}, against other rounding, per question: " + ", ".join(out))
def flips(v): return sum(abs(sum(s * x for s, x in zip(c, v))) >= abs(sum(v)) for c in itertools.product((1, -1), repeat=len(v))) / 2 ** len(v)  # the sign of every text's difference could have been the other one
print("\nreplies with the same meaning as the normal one, in percent of all, against other rounding over the same texts of all lengths; p from an exact sign-flip test over the texts:"); R = random.Random(0)
for w in NAME:
    have = [r for r in I if w in r["got"]]; T = texts(have); x = []; kept = lambda r, w: sum(s["meaning"] == 2 for s in r["got"][w]) * 50
    if w in (REF, YARD) or not have: continue
    d = {t: [kept(r, w) - kept(r, YARD) for r in have if r["text"] == t] for t in T}
    for _ in range(4000): v = [u for t in R.choices(T, k=len(T)) for u in R.choices(d[t], k=len(d[t]))]; x.append(sum(v) / len(v))
    x.sort(); a, b = [sum(kept(r, y) for r in have) / len(have) for y in (w, YARD)]; p = [flips([sum((r["got"][w][j]["meaning"] == 2) - (r["got"][YARD][j]["meaning"] == 2) for j in js for r in have if r["text"] == t) for t in T]) for js in ((0, 1), (0,), (1,))]
    print(f"{NAME[w]}: {a:.0f} against {b:.0f}, {a - b:+.0f} ({x[100]:+.0f} to {x[3900]:+.0f}), {count(have)}; p {p[0]:.3f}, reader 1 alone {p[1]:.3f}, reader 2 alone {p[2]:.3f}")
print(); yes = lambda x: "yes" if x else "NO"
if part: a, b = points(part, "word1024/exact"), points(part, "far1024/exact"); print(f"the new choice of far tokens replaces the published one: {yes(a >= b)} ({a:g} against {b:g} points, {', '.join(texts(part))})")
for w, what in (("word4096/exact", "reading with 4096 far tokens"), ("all/b0.25", "answering with 25% guided blocks"), ("word4096/b0.25", "both together")):
    got = [(z, points(r, w), points(r, YARD), count(r)) for z in sizes for r in [[r for r in I if r["size"] == z]]]
    print(f"{what}: " + "; ".join(f"{z[1:]}000 tokens {yes(a >= .9 * b)}, {a:g} points, other rounding {b:g}, {c}" for z, a, b, c in got))
led = [r for r in I if "word4096/b0.25w" in r["got"]]
if led: a, b = points(led, "word4096/b0.25w"), points(led, "word4096/b0.25"); print(f"words also lead the reply, both methods together: {yes(a >= b)} on long texts ({a:g} against {b:g} points, {', '.join(texts(led))})")
