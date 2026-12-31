"""Sheet for the blind reading of replies after reading long chats in different ways, from reading/replies.txt (gpu/read_replies.sh). 8 chats with four hidden
facts, 4 questions about everything that was read, 4 chats with facts at the start. Every item: the reply after reading everything as reference and, shuffled
and unlabelled: the same with other rounding, --read-far 0, 1024 and 4096, the reference again, and the reply of 1024 again."""
import json, random, re; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model-15"); random.seed(47); R = {}; W = ["batch", "far0", "far1024", "far4096"]
for l in open("reading/replies.txt"):
    m = re.match(r"(\w+) (\w+) exact (\d+) .*\|(.*)", l)
    if m: R[m[1], m[2], int(m[3])] = tok.decode([int(x) for x in m[4].split()], skip_special_tokens=True).strip()
key, t, item = [], "", 0
for s in ("longe", "longf", "longc"):
    for i, m in enumerate(json.load(open(s + ".json"))):
        item += 1; o = W + ["all", "again"]; random.shuffle(o); key.append([s, i, o]); g = lambda w: R[s, "far1024" if w == "again" else w, i]
        t += f"\n\n######## ITEM {item}\n\n[WHAT THE LONG TEXT SAID]\n{m['fact']}\n\n[QUESTION, after the long text]\n{m['q']}\n\n[WHAT A RIGHT ANSWER NEEDS]\n{'; '.join(m['need'])}\n\n[REFERENCE]\n{g('all')}\n"
        for l, w in zip("ABCDEF", o): t += f"\n[{l}]\n{g(w)}\n"
open("reading/sheet.txt", "w").write(t); json.dump(key, open("reading_key.json", "w")); print(item, "items,", len(t), "characters")
