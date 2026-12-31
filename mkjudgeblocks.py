"""Sheets for the blind reading of guided blocks, from replies/*.txt. judgeblocks/facts.txt: 16 chats of 5000 to 7400 tokens and 4 of 24000 to
30000 whose question needs facts from the first message. judgeblocks/docs.txt: 6 questions about a whole document. Every item has the exact reply
as reference and, shuffled and unlabelled: the exact attention with another number of threads (only the rounding differs), guided blocks with a
quarter and an eighth read, the 0.1% cut with sampling, the exact reply again, and the reply of the quarter again."""
import json, os, random; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model-15"); random.seed(31); os.makedirs("judgeblocks", exist_ok=True); C = ["t7", "b0.25", "b0.125", "0.001s"]
def rd(f):
    D, A = {}, {}
    for l in open(f):
        h, r = l.split("|"); c, i, _, ms, a, n = h.split(); D[c, int(i)] = tok.decode(list(map(int, r.split())), skip_special_tokens=True).strip(); A[c, int(i)] = (int(a), int(n))
    return D, A
def sheet(name, sets, what):
    key, t, item = [], "", 0; same = {c: [0, 0, 0] for c in ["b1"] + C}
    for s in sets:
        D, A = rd(f"replies/{s}.txt")
        for i, m in enumerate(json.load(open(f"{s}.json"))):
            item += 1; o = C + ["exact", "again"]; D["again", i] = D["b0.25", i]; random.shuffle(o); key.append([s, i, o])
            for c in same: a, n = A[c, i]; same[c][0] += a; same[c][1] += n; same[c][2] += D[c, i] == D["exact", i]
            t += f"\n\n######## ITEM {item}\n\n[SAID AT THE START]\n{m['fact']}\n\n[QUESTION, after a long document]\n{m['q']}\n\n[{what}]\n{'; '.join(m['need'])}\n\n[REFERENCE]\n{D['exact', i]}\n"
            for l, v in zip("ABCDEF", o): t += f"\n[{l}]\n{D[v, i]}\n"
    open(f"judgeblocks/{name}.txt", "w").write(t); json.dump(key, open(f"judgeblocks_{name}_key.json", "w"))
    for c, (a, n, w) in same.items(): print(f"{name} {c:7s} same token {a}/{n} = {a / n:.1%}, identical replies {w}/{item}")
    print(name, item, "items,", len(t), "characters")
sheet("facts", ["long", "longb", "longc"], "FACTS A RIGHT ANSWER NEEDS")
sheet("docs", ["longd"], "POINTS A COMPLETE ANSWER COVERS")
