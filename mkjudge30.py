"""Sheets for the blind reading of the 16 chats of 12000 to 30000 tokens, now also read with limited weights and with rare words. The replies after normal reading,
with other rounding and with 1024 far tokens at random are those of the first reading test (reading/replies.txt), the new ones are in long/replies.txt (t30 ...).
Two readers, two different models, each with a sheet in an order of its own: long/t30_sheet1.txt, long/t30_sheet2.txt; the keys are in long/t30_key.json."""
import json, os, random, re; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER", "Qwen/Qwen2.5-1.5B-Instruct")); R = {}; W = ["batch", "far1024", "lim1024", "word1024", "word4096"]
for f, head in (("reading/replies.txt", ""), ("long/replies.txt", "t30 ")):
    for l in open(f):
        m = re.match(head + r"(long[efc]) (\w+) exact (\d+) .*\|(.*)", l)
        if m:
            t = tok.decode([int(x) for x in m[4].split()], skip_special_tokens=True).strip(); k = (m[1], m[2], int(m[3]))
            if k in R and R[k] != t: print("a different reply than in the first test:", k)
            R.setdefault(k, t)
key = []; chats = [(s, i, m) for s in ("longe", "longf", "longc") for i, m in enumerate(json.load(open(s + ".json")))]; key = [dict(set=s, chat=i, order=[]) for s, i, m in chats]
for reader in (1, 2):
    out, rng = "", random.Random(f"t30 {reader}")
    for n, (s, i, m) in enumerate(chats):
        o = W + ["all", "again"]; rng.shuffle(o); key[n]["order"].append(o); g = lambda w: R[s, "word1024" if w == "again" else w, i]
        out += f"\n\n######## ITEM {n + 1}\n\n[WHAT THE LONG TEXT SAID]\n{m['fact']}\n\n[QUESTION, after the long text]\n{m['q']}\n\n[WHAT A RIGHT ANSWER NEEDS]\n{'; '.join(m['need'])}\n\n[REFERENCE]\n{g('all')}\n"
        for l, w in zip("ABCDEFG", o): out += f"\n[{l}]\n{g(w)}\n"
    open(f"long/t30_sheet{reader}.txt", "w").write(out)
json.dump(key, open("long/t30_key.json", "w"), indent=1); print(len(key), "items,", len(out), "characters")
