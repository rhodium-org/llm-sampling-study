"""The original idea: in every MLP of every layer, sum only a sampled share of the terms."""
import json, sys, torch
from common import *
arm, only = sys.argv[1], [float(x) for x in sys.argv[2:]]; model, tok = load(1); ids = batches(tok); torch.manual_seed(0); cur = {"f": 1.}
def hook(i, mlp):
    W = mlp.down_proj.weight.detach(); norm = W.norm(dim=0)
    if arm == "hadamard":
        signs = torch.randint(0, 2, (8192,)) * 2. - 1; WR = rotate(W, signs)
    def pre(_, args):
        a = args[0]; f = cur["f"]
        if f >= 1: return None
        if arm in ("uniform",): return (a * (torch.rand_like(a) < f) / f,)
        s = a.abs() * norm
        if arm == "topk":
            return (a * (s >= s.topk(int(f * a.shape[-1]), -1).values[..., -1:]),)
        c = f * a.shape[-1] / s.sum(-1, keepdim=True); pi = (c * s).clamp(max=1)
        for _ in range(8): pi = (pi * f * a.shape[-1] / pi.sum(-1, keepdim=True)).clamp(max=1)
        return (a * (torch.rand_like(a) < pi) / pi.clamp(min=1e-9),)
    if arm != "hadamard": return mlp.down_proj.register_forward_pre_hook(pre)
    def post(_, args, y):
        if cur["f"] >= 1: return y
        b = rotate(args[0], signs); f = cur["f"] * args[0].shape[-1] / 8192   # same number of terms as the others
        return (b * (torch.rand_like(b) < f) / f) @ WR.T
    return mlp.down_proj.register_forward_hook(post)
for i, l in enumerate(model.model.layers): hook(i, l.mlp)
def run(f):
    cur["f"] = f
    with torch.no_grad(): return model(ids).logits[:, 32:].reshape(-1, model.config.vocab_size).log_softmax(-1)
ref = run(1.); best = ref.argmax(-1); res = []
half = torch.arange(len(ref)) % 2 == 0
for f in only or (.02, .05, .1, .2, .3, .5, .7, .9):
    lp = run(f); t = lp.topk(2, -1); ok = t.indices[:, 0] == best; gap = t.values[:, 0] - t.values[:, 1]
    row = dict(f=f, agree=ok.float().mean().item(), kl=(ref.exp() * (ref - lp)).sum(-1).mean().item())
    for target in (.95, .99):       # confidence dial: threshold set on even positions, judged on odd ones
        o = gap[half].argsort(descending=True); acc = ok[half][o].float().cumsum(0) / torch.arange(1, half.sum() + 1)
        good = (acc >= target).nonzero(); thr = gap[half][o][good[-1, 0]] if len(good) else torch.tensor(float("inf"))
        a = gap[~half] >= thr
        row[f"accept@{target}"] = a.float().mean().item(); row[f"agree_accepted@{target}"] = ok[~half][a].float().mean().item() if a.any() else None
    res.append(row)
json.dump(dict(arm=arm, n=len(ref), rows=res), open(f"out_layers_{arm}{'_'.join(map(str, [''] + only))}.json", "w"), indent=1)
