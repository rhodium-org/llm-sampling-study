"""How often does a reply keep the meaning of the normal one, and its facts, beside replies that differ in rounding only? All blind scores of a method in one test, both engines together.
A chat or a text is one case, however many questions, readers and engines it has; p is exact: the sign of every case's difference could have been the other one. The intervals (95%) draw the cases.
Two readers, Claude Opus 5.6 and Claude Sonnet 5.6. The scores of ferrous-llm come from the tag ferrous-v1 of this repository. Not planned before the scores were known (study REQ-0028).
usage: tally_engines.py > long/engines_tally.txt"""
import json, random, subprocess; R = random.Random(0); S = []; A = "ABCDEFGHIJKL"; SHORT, MIDDLE, LONG = "up to 7400 tokens", "12000 to 30000 tokens", "60000 and 120000 tokens"
here = lambda f: json.load(open(f)); ferrous = lambda f: json.loads(subprocess.run(["git", "show", f"ferrous-v1:engines/ferrous-llm/judge/{f}.json"], capture_output=True, text=True, check=True).stdout)
def add(engine, size, reader, sheet, orders, ways, yard, cases):           # ways: name here -> name on the sheet
    assert [s["item"] for s in sheet] == list(range(1, len(orders) + 1)) and len(cases) == len(orders)
    for s, o, c in zip(sheet, orders, cases):
        v = {w: s[l] for l, w in zip(A, o)}
        for way, w in ways.items(): S.append(dict(engine=engine, size=size(c), reader=reader, case=c, way=way, n=s["n_facts"], got=v[w], yard=v[yard]))
of = lambda c: SHORT if c[0] in ("long", "longb", "longd") else MIDDLE if c[0] != "text" else LONG
for name in ("facts", "docs"):                                              # 26 chats, the same in both engines
    K = here(f"judgeblocks_{name}_key.json")
    for j, r in ((1, "Opus"), (3, "Sonnet")): add("llama.cpp", of, r, here(f"judgeblocks/{name}_reader{j}.json"), [k[2] for k in K], {"blocks": "b0.25"}, "t7", [tuple(k[:2]) for k in K])
    for j, r in ((1, "Opus"), (2, "Sonnet")): K2 = ferrous(f"{name}_{j}_key"); add("ferrous-llm", of, r, ferrous(f"{name}_reader{j}"), [k[2] for k in K2], {"blocks": "b0.25"}, "shared", [tuple(k[:2]) for k in K2])
for j, r in ((1, "Opus"), (2, "Sonnet")):                                   # 16 long texts, the same in both engines, and 12 longer ones with five questions each
    W = {"blocks": "all/b0.25", "far": "word4096/exact", "both": "word4096/b0.25"}; K = here("long/both_key.json"); add("llama.cpp", of, r, here(f"long/both_reader{j}.json"), [k["order"][j - 1] for k in K], W, "batch/exact", [(k["set"], k["chat"]) for k in K])
    far = "shared+far4096+max16+words"; K = ferrous(f"reading_{j}_key"); add("ferrous-llm", of, r, ferrous(f"reading_reader{j}"), [k[2] for k in K], {"blocks": "shared/b0.25", "far": far, "both": far + "/b0.25"}, "shared", [tuple(k[:2]) for k in K])
    for name in ("unseen", "more"):
        for t, K in here(f"long/{name}_key.json").items(): add("llama.cpp", of, r, here(f"long/{name}_reader{j}_{t}.json"), [k["order"][j - 1] for k in K], W, "batch/exact", [("text", t)] * len(K))
def exact(d):                                                               # d: whole numbers, one per case
    ways = {0: 1}
    for x in d:
        new = {}
        for s, n in ways.items(): new[s + x] = new.get(s + x, 0) + n; new[s - x] = new.get(s - x, 0) + n
        ways = new
    return sum(n for s, n in ways.items() if abs(s) >= abs(sum(d))) / sum(ways.values())
def test(x, f, per):                                                        # f: score -> whole number, per: row -> what the share is of
    d, n = {}, {}
    for s in x: c = s["case"]; d[c] = d.get(c, 0) + f(s["got"]) - f(s["yard"]); n[c] = n.get(c, 0) + per(s)
    c = list(d); z = sorted((lambda y: 100 * sum(d[k] for k in y) / sum(n[k] for k in y))(R.choices(c, k=len(c))) for _ in range(4000)); return 100 * sum(d.values()) / sum(n.values()), z[100], z[3900], exact(list(d.values())), len(c)
same, broken, facts = lambda g: int(g["meaning"] == 2), lambda g: int(g["meaning"] == 0), lambda g: g["facts"]; one = lambda s: 1; listed = lambda s: s["n"]
count = {(e, w): sum(s["engine"] == e and s["way"] == w for s in S) for e in ("llama.cpp", "ferrous-llm") for w in ("blocks", "far", "both")}
assert count == {("llama.cpp", "blocks"): 204, ("llama.cpp", "far"): 152, ("llama.cpp", "both"): 152, ("ferrous-llm", "blocks"): 84, ("ferrous-llm", "far"): 32, ("ferrous-llm", "both"): 32}, count
assert all(sum(s["reader"] == r and s["way"] == w for s in S) * 2 == sum(s["way"] == w for s in S) for r in ("Opus", "Sonnet") for w in ("blocks", "far", "both"))
B = [s for s in S if s["way"] == "blocks"]; none = test([{**s, "got": s["yard"]} for s in B], same, one); lost = test([{**s, "got": {**s["got"], "meaning": 0}} for s in B], same, one); assert none[0] == 0 and none[3] == 1 and lost[3] < .001
for way, title in (("blocks", "Answered with 25% guided blocks"), ("far", "Read with 4096 far tokens, half of them by rare words"), ("both", "Both together")):
    X = [s for s in S if s["way"] == way]; parts = [("all replies", X)] + [(e, [s for s in X if s["engine"] == e]) for e in ("llama.cpp", "ferrous-llm")] + [(z, [s for s in X if s["size"] == z]) for z in (SHORT, MIDDLE, LONG)] + [(f"{r} alone", [s for s in X if s["reader"] == r]) for r in ("Opus", "Sonnet")]
    print(f"{title}\n\n| | Replies | Cases | Same meaning as the normal reply | with other rounding | Difference in 100 replies | p | Broken, and with other rounding | Facts, difference in 100 | p |\n|---|---|---|---|---|---|---|---|---|---|")
    for name, x in parts:
        if not x: continue
        k = 1 if name.endswith("alone") else 2; m, lo, hi, p, c = test(x, same, one); fm, flo, fhi, fp, _ = test(x, facts, listed); g = lambda f, w: f"{sum(f(s[w]) for s in x) / k:g}"
        print(f"| {name} | {len(x) // k} | {c} | {g(same, 'got')} | {g(same, 'yard')} | {m:+.1f} ({lo:+.1f} to {hi:+.1f}) | {p:.3f} | {g(broken, 'got')}, {g(broken, 'yard')} | {fm:+.1f} ({flo:+.1f} to {fhi:+.1f}) | {fp:.3f} |")
    print()
