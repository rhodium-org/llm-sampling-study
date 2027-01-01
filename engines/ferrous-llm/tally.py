"""Scores of the blind reading. usage: tally.py > judge/tally.txt. Intervals: 95%, over the chats, for the difference to replies that differ from those of the
original engine in rounding only (shared)."""
import itertools, json, os, random
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge"); random.seed(0)
NAME = {"normal": "original, hidden copy", "shared": "everything, other rounding", "b0.25": "guided blocks, 25%", "b0.125": "guided blocks, 12.5%", "shared+far0": "start and newest only", "shared+far1024": "and 1024 at random",
        "shared+far1024+max16": "and 1024 at random, at most 16 times", "shared+far1024+max16+words": "and 1024, half by rare words", "shared+far4096+max16+words": "and 4096, half by rare words", "shared/b0.25": "everything, answered with guided blocks, 25%", "shared+far4096+max16+words/b0.25": "4096, half by rare words, and guided blocks, 25%"}
def table(title, rows, versions):                           # rows: per item {version: [score of reader 1, of reader 2]}
    n = len(rows[0]["shared"]); print(f"\n{title}\n\n| Version | Meaning same / differs / broken | Points of {sum(r['n'] for r in rows)} | Quality (0-2) |\n|---|---|---|---|")
    ref = [s for r in rows for s in r["ref"]]; print(f"| the reference itself | | {sum(s['facts'] for s in ref) / n:g} | {sum(s['quality'] for s in ref) / len(ref):.2f} |")
    for v in versions:
        x = [s for r in rows for s in r[v]]; m = [s["meaning"] for s in x]
        print(f"| {NAME[v]} | " + " / ".join(f"{m.count(i) / n:g}" for i in (2, 1, 0)) + f" | {sum(s['facts'] for s in x) / n:g} | {sum(s['quality'] for s in x) / len(x):.2f} |")
    print()
    for v in versions[2:]:
        for f in ("meaning", "facts", "quality"):
            d = [sum(a[f] - b[f] for a, b in zip(r[v], r["shared"])) / n for r in rows]; z = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(4000))
            print(f"- {NAME[v]} against other rounding, {f} per chat: {sum(d) / len(d):+.2f}, {z[100]:+.2f} to {z[3900]:+.2f}")
for sheet, twice, groups in (("facts", "b0.25", {"long": "16 chats of 5000 to 7400 tokens", "longb": "16 chats of 5000 to 7400 tokens", "longc": "4 chats of 24000 to 30000 tokens"}), ("docs", "b0.25", {"longd": "6 questions about a whole document"}),
                             ("reading", "shared+far4096+max16+words", {"longe": "8 chats, facts hidden in the text", "longf": "4 questions about everything that was read", "longc": "4 chats, facts at the start"})):
    if not all(os.path.exists(f"{J}/{sheet}_reader{j}.json") for j in (1, 2)): continue
    KS, R = [[json.load(open(f"{J}/{sheet}_{x}.json")) for x in y] for y in (("1_key", "2_key"), ("reader1", "reader2"))]; K = KS[0]; rows, same, twin, count = {}, 0, 0, 0
    for r, k in zip(R, KS): assert [x["item"] for x in r] == list(range(1, len(k) + 1)) and [x[:2] for x in k] == [x[:2] for x in K], sheet
    for i, (s, c, order) in enumerate(K):
        row = dict(n=R[0][i]["n_facts"], ref=[r[i]["ref"] for r in R]); rows.setdefault(groups[s], []).append(row)
        for v in order: x = row[v] = [r[i]["ABCDEFGHIJ"[k[i][2].index(v)]] for r, k in zip(R, KS)]; same += x[0]["meaning"] == x[1]["meaning"]; count += 1
        twin += sum(a == b for a, b in zip(row[twice], row["again"]))
    versions = ["normal", "shared"] + [v for v in NAME if v in K[0][2] and v not in ("normal", "shared")]
    print(f"\n## {sheet}\n\nThe readers agree on the meaning of {same} of {count} replies. A reply shown twice was scored alike {twin} of {2 * len(K)} times.")
    for title, r in rows.items(): table(title, r, versions)
    every = [x for r in rows.values() for x in r]
    if len(rows) > 1: table("All together", every, versions)
    if sheet == "reading":                                  # REQ-0034 to REQ-0036 of the fork, written down before these replies existed
        print("\nReplies that say the same as the reply of the original, of 16, by reader, and p of the difference to other rounding: an exact test that flips the signs of the\nchats. Seven comparisons, not corrected for their number.\n")
        def p(d):
            d = [x for x in d if x]; return sum(abs(sum(x if b else -x for x, b in zip(d, c))) >= abs(sum(d)) for c in itertools.product((0, 1), repeat=len(d))) / 2 ** len(d)
        same = lambda v, j=None: [sum(s["meaning"] == 2 for s in (r[v] if j is None else r[v][j:j + 1])) for r in every]
        for v in versions[1:]: print(f"- {NAME[v]}: {sum(same(v, 0))} and {sum(same(v, 1))}" + ("" if v == "shared" else f", p {max(p([a - b for a, b in zip(same(v), same('shared'))]), .001):.3f}".replace("p 0.001", "p at most 0.001")))
        facts, kept = [{v: f([s for r in every for s in r[v]]) / 2 for v in versions} for f in (lambda x: sum(s["facts"] for s in x), lambda x: sum(s["meaning"] == 2 for s in x))]; other = "shared"
        for new, what in (("shared+far4096+max16+words", "4096 far tokens, half of them by rare words,"), ("shared/b0.25", "Replies with a quarter of the past"), ("shared+far4096+max16+words/b0.25", "Both together")):
            if new in versions: print(f"\n{what} are recommended for texts of 12000 to 30000 tokens: {'yes' if facts[new] >= .9 * facts[other] and kept[new] >= .75 * kept[other] else 'no'}."
              f" Facts: {facts[new]:g} points, other rounding {facts[other]:g}, the limit is nine tenths. Meaning kept: {kept[new]:g} chats, other rounding {kept[other]:g}, the limit is three quarters.")
