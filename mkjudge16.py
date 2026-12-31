import json, os, random; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model-15"); random.seed(9); M = json.load(open("long.json")) + json.load(open("longb.json")); D = {}; A = {}
def rd(f, off, pre=""):
    for l in open(f):
        h, r = l.split("|"); c, i, _, _, a, n = h.split(); k = (pre + c, int(i) + off); t = tok.decode(list(map(int, r.split())), skip_special_tokens=True).strip()
        assert k not in D or D[k] == t, k; D[k] = t; A[k] = (int(a), int(n))
rd("attn/f16.txt", 0); rd("attn/f16b.txt", 0); rd("attn/longb.txt", 8); rd("attn/q8.txt", 0, "q8 ")
V = ["exact", "0.0001", "0.0001s", "0.001", "0.001s"]; key = []; t = ""
for c in V: a, n = map(sum, zip(*[A[c, i] for i in range(16)])); print(f"{c:8s} same token {a}/{n} = {a/n:.1%}  identical replies {sum(D[c, i] == D['exact', i] for i in range(16))}/16")
print("8-bit memory, exact: identical replies", sum(D["q8 exact", i] == D["exact", i] for i in range(8)), "/ 8")
for i, m in enumerate(M):
    o = V + (["q8 exact"] if i < 8 else ["dup"]); D["dup", i] = D["0.0001s", i]; random.shuffle(o); key.append(o)
    t += f"\n\n######## ITEM {i+1}\n\n[SAID AT THE START]\n{m['fact']}\n\n[QUESTION, after a long unrelated document]\n{m['q']}\n\n[FACTS A RIGHT ANSWER NEEDS]\n{'; '.join(m['need'])}\n\n[REFERENCE]\n{D['exact', i]}\n"
    for l, v in zip("ABCDEF", o): t += f"\n[{l}]\n{D[v, i]}\n"
os.makedirs("judge16", exist_ok=True); open("judge16/sheet.txt", "w").write(t); json.dump(key, open("judge16_key.json", "w")); print(len(t), "facts", sum(len(m["need"]) for m in M))
