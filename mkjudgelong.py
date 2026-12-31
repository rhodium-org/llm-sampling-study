import json, os, random; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model-15"); random.seed(5); M = json.load(open("long.json")); V = ["0.001", "0.001s", "0.01", "0.01s", "0.05s"]; D = {}; A = {}
for l in open("attn/f16.txt"):
    h, r = l.split("|"); c, i, _, _, a, n = h.split(); D[c, int(i)] = tok.decode(list(map(int, r.split())), skip_special_tokens=True).strip(); A.setdefault(c, []).append((int(a), int(n)))
assert len(D) == 48
for c in ["exact"] + V: a, n = map(sum, zip(*A[c])); print(c, f"same token {a}/{n} = {a/n:.1%}", "identical replies", sum(D[c, i] == D["exact", i] for i in range(8)))
key = []; t = ""
for i, m in enumerate(M):
    o = ["exact"] + V; random.shuffle(o); key.append(o)
    t += f"\n\n######## ITEM {i+1}\n\n[SAID AT THE START]\n{m['fact']}\n\n[QUESTION, after a long unrelated document]\n{m['q']}\n\n[FACTS A RIGHT ANSWER NEEDS]\n{'; '.join(m['need'])}\n\n[REFERENCE]\n{D['exact', i]}\n"
    for l, v in zip("ABCDEF", o): t += f"\n[{l}]\n{D[v, i]}\n"
os.makedirs("judgelong", exist_ok=True); open("judgelong/sheet.txt", "w").write(t); json.dump(key, open("judgelong_key.json", "w")); print(len(t))
