"""Do two different language models judge alike? Readers 1 and 2 of the blind readings are both Claude Opus 5.6, reader 3 is Claude Sonnet 5.6 with the same sheets
and the same instructions. For every sheet: how often reader 3 agrees with reader 1, beside how often reader 2 does, and the scores by reader 3 alone."""
import json, random; random.seed(0)
A = {"t7": "exact, other rounding", "b0.25": "guided blocks, 25%", "b0.125": "guided blocks, 12.5%", "0.001s": "0.1% cut, sampled", "exact": "exact, hidden copy", "again": "guided blocks, 25%, hidden copy"}
B = {"all": "everything, hidden copy", "batch": "everything, other rounding", "far0": "start and newest only", "far1024": "and 1024 far tokens", "far4096": "and 4096 far tokens", "again": "and 1024 far tokens, hidden copy"}
def sheet(title, key, files, NAME, yard, groups):
    K = json.load(open(key)); S = [json.load(open(f)) for f in files]; R = {}
    for s in S: assert [x["item"] for x in s] == list(range(1, len(K) + 1)), title
    print(f"\n## {title}\n")
    for j, who in ((1, "reader 2, the same model"), (2, "reader 3, the other model")):
        z = {f: 0 for f in ("meaning", "facts", "quality")}; n = 0
        for i in range(len(K)):
            for l in "ABCDEF":
                n += 1
                for f in z: z[f] += S[0][i][l][f] == S[j][i][l][f]
        print(f"reader 1 and {who}: same meaning score for {z['meaning']} of {n} replies, same number of facts for {z['facts']}, same quality for {z['quality']}")
    twin = 0
    for i, (g, c, o) in enumerate(K):
        r = {v: S[2][i][l] for l, v in zip("ABCDEF", o)}; r["n"] = S[2][i]["n_facts"]; R.setdefault(groups(g), []).append(r); a = [v for v in o if v == "again"]; twin += r["again"] == r["b0.25" if "b0.25" in r else "far1024"]
    print(f"reader 3 scores a reply that is shown twice alike in {twin} of {len(K)} items")
    for g, rows in R.items():
        print(f"\nReader 3, {g}\n| | Meaning same / differs / broken | Points | Quality (0-2) |\n|---|---|---|---|")
        for v in NAME:
            if v == "again": continue
            x = [r[v] for r in rows]; m = [s["meaning"] for s in x]; print(f"| {NAME[v]} | " + " / ".join(str(m.count(q)) for q in (2, 1, 0)) + f" | {sum(s['facts'] for s in x)} of {sum(r['n'] for r in rows)} | {sum(s['quality'] for s in x) / len(x):.2f} |")
        for v in NAME:
            if v in ("again", yard, "exact", "all"): continue
            out = []
            for f in ("facts", "quality"): d = [r[v][f] - r[yard][f] for r in rows]; z = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(4000)); out.append(f"{f} {sum(d) / len(d):+.2f} ({z[100]:+.2f} to {z[3900]:+.2f})")
            print(f"  {NAME[v]} against other rounding: " + ", ".join(out))
sheet("Facts from a chat", "judgeblocks_facts_key.json", [f"judgeblocks/facts_reader{j}.json" for j in (1, 2, 3)], A, "t7", lambda g: "4 chats of 24000 to 30000 tokens" if g == "longc" else "16 chats of 5000 to 7400 tokens")
sheet("Questions about a whole document", "judgeblocks_docs_key.json", [f"judgeblocks/docs_reader{j}.json" for j in (1, 2, 3)], A, "t7", lambda g: "6 questions")
sheet("Reading long texts in different ways", "reading_key.json", [f"reading/reader{j}.json" for j in (1, 2, 3)], B, "batch", lambda g: {"longe": "8 chats, hidden facts", "longf": "4 questions about everything that was read", "longc": "4 chats, facts at the start"}[g])
