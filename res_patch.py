"""Coarse weights plus the part of the correction that matters most for this input."""
import torch
def quant(W, b, g=32):
    r, c = W.shape; X = torch.nn.functional.pad(W, (0, (-c) % g)).view(r, -1, g); n = 2 ** (b - 1); best = None
    mx = X.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    for s in torch.linspace(.4, 1, 9):
        st = mx * s / (n - .5); Q = ((X / st - .5).round() + .5).clamp(-n + .5, n - .5) * st; e = ((Q - X) ** 2).sum(-1, keepdim=True)
        if best is None: best, be = Q, e
        else: best = torch.where(e < be, Q, best); be = torch.minimum(e, be)
    return best.reshape(r, -1)[:, :c]
def wrap(l, arm, bits, f):
    W = l.weight.detach(); B = quant(W, bits); R = quant(W - B, 4) if f else None; nr = R.norm(dim=0) if f else None
    def fwd(x):
        y = x @ B.T
        if not f: return y
        s = x.abs() * nr; k = f * x.shape[-1]
        if arm == "top": return y + (x * (s >= s.topk(int(k), -1).values[..., -1:])) @ R.T
        pi = (k * s / s.sum(-1, keepdim=True)).clamp(max=1)
        for _ in range(4): pi = (pi * k / pi.sum(-1, keepdim=True)).clamp(max=1)
        return y + (x * (torch.rand_like(x) < pi) / pi.clamp(min=1e-9)) @ R.T
    l.forward = fwd
def patch_res(m, spec):
    arm, b, f = spec.split(":")
    with torch.no_grad():
        for l in m.model.layers:
            for p in (l.mlp.gate_proj, l.mlp.up_proj, l.mlp.down_proj): wrap(p, arm, int(b), float(f))
