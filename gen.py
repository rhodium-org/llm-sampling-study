"""Complete greedy replies in torch, optionally skipping MLP neurons. usage: gen.py prompts out threads [method share]"""
import sys; from chat import *
P = json.load(open(sys.argv[1])); m, tok = load(int(sys.argv[3]))
if len(sys.argv) > 4:
    if ":" in sys.argv[4]: from res_patch import patch_res; patch_res(m, sys.argv[4])
    else: from mlp_patch import patch_all; patch_all(m, sys.argv[4], float(sys.argv[5]))
out = [None] * len(P); order = sorted(range(len(P)), key=lambda i: len(P[i]))
with torch.no_grad():
    for i in range(0, len(P), 16):
        b = order[i:i + 16]; e = tok([template(tok, P[j]) for j in b], return_tensors="pt", padding=True)
        g = m.generate(**e, max_new_tokens=160, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
        for j, t in zip(b, tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)): out[j] = t
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
