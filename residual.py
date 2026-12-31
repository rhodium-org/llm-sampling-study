"""Idea 2: coarse weights computed fully + a sampled part of (accurate - coarse) in all three MLP matrices.
Compared by bits read per weight = coarse bits + share * 4. usage: residual.py arm:bits:share ..."""
import sys; from chat import *; from res_patch import quant, wrap
m, tok = load(2); torch.manual_seed(0); S = reply_ids(tok, "prompts.json", "rep_full.json")[::2]
def run(): return torch.cat([m(i).logits[0, k - 1:-1].argmax(-1) for i, k in S])
with torch.no_grad():
    ref = run()
    for spec in sys.argv[1:]:
        arm, b, f = spec.split(":"); b, f = int(b), float(f)
        for l in m.model.layers:
            for p in (l.mlp.gate_proj, l.mlp.up_proj, l.mlp.down_proj): wrap(p, arm, b, f)
        print(f"{b + 4 * f:.2f} bits read  {arm:6s} base {b} share {f:.2f} agree {(run() == ref).float().mean():.3f}", flush=True)
