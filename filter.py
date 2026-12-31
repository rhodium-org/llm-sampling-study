"""Quick filter: next-token agreement with the full model along its own replies. usage: filter.py method share..."""
import sys; from chat import *; from mlp_patch import *
m, tok = load(8 if sys.argv[1] == "calibrate" else 2)
if sys.argv[1] == "calibrate": calibrate(m, reply_ids(tok, "prompts_calib.json", "rep_calib.json")); sys.exit()
S = reply_ids(tok, "prompts.json", "rep_full.json")[::2]
def run(): return torch.cat([m(i).logits[0, k - 1:-1].argmax(-1) for i, k in S])
with torch.no_grad():
    ref = run()
    for f in map(float, sys.argv[2:]):
        patch_all(m, sys.argv[1], f); print(f"{f} {sys.argv[1]:9s} cost {cost(sys.argv[1], f):.2f} agree {(run() == ref).float().mean():.3f} n {len(ref)}", flush=True)
