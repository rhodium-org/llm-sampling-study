"""MLP inputs, and queries, keys and values of a long conversation, from the real model.
usage: capture.py model_dir tokens.txt [size,size,...]   tokens.txt: a count, then token ids (the first line is used).
Writes d/ for the whole line; with sizes one folder d<size>/ for the newest token of each prefix of that many tokens."""
import os, sys, torch, numpy as np, transformers.models.qwen2.modeling_qwen2 as Q; from transformers import AutoModelForCausalLM, DynamicCache
torch.set_num_threads(int(os.environ.get("THREADS", 4))); L = [3, 10, 17, 24]
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32).eval(); X = {}; calls = []; rot = Q.apply_rotary_pos_emb
ids = torch.tensor([[int(t) for t in open(sys.argv[2]).readline().split()[1:]]]); sizes = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [ids.shape[1]]
assert sizes == sorted(sizes) and sizes[-1] <= ids.shape[1], f"only {ids.shape[1]} tokens"
def spy(q, k, *a, **kw): r = rot(q, k, *a, **kw); calls.append(r[0][0, :, -1].numpy().copy()); return r
for l in L:
    for p in ("gate_proj", "up_proj", "down_proj"): getattr(m.model.layers[l].mlp, p).register_forward_pre_hook(lambda mod, a, k=f"{l}.{p}": X.__setitem__(k, a[0][0, -1].numpy().copy()))
c = DynamicCache(); at = 0
with torch.no_grad():
    for n in sizes:
        d = f"d{n}" if len(sys.argv) > 3 else "d"; os.makedirs(d, exist_ok=True)
        while at < n - 1: e = min(at + 512, n - 1); m.model(ids[:, at:e], past_key_values=c); at = e
        calls.clear(); Q.apply_rotary_pos_emb = spy; m.model(ids[:, n - 1:n], past_key_values=c); Q.apply_rotary_pos_emb = rot; at = n
        np.savez(f"{d}/x.npz", **X)
        for l in L:
            k, v = c.layers[l].keys, c.layers[l].values; assert k.shape[2] == n
            k[0].numpy().astype(np.float16).tofile(f"{d}/{l}.k"); v[0].numpy().astype(np.float16).tofile(f"{d}/{l}.v"); calls[l].astype(np.float32).tofile(f"{d}/{l}.q")
        print("cells", n, tuple(k.shape), calls[0].shape, flush=True)
