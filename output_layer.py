"""Token choice as stochastic search. Location = token, F = its logit, subfunction = a block of m
coordinates. Micro-test: does the block's score put the token in the top q of random rivals? So r_b = q."""
import json, sys, torch
from common import *
part, stage = sys.argv[1:3]; torch.set_num_threads(1); torch.manual_seed(0); g = torch.Generator().manual_seed(1)
D = torch.load("capture.pt"); h, W = D["h"], D["W"]; V, d = W.shape
pos = torch.randperm(len(h), generator=g)[slice(int(stage[7:]) * 120, int(stage[7:]) * 120 + 120) if stage.startswith("halving") else slice(100)]; h = h[pos]
top = (h @ W.T).topk(50, -1); win = top.indices[:, 0]; sd = W.std(0)
signs = torch.randint(0, 2, (1024,), generator=g) * 2. - 1
WR = rotate(W, signs) if part == "hadamard" else W
hR = rotate(h, signs) if part == "hadamard" else h
def probs(x): return torch.ones_like(x) / x.numel() if part != "importance" else x.abs() * sd / (x.abs() * sd).sum()
out = {"part": part, "response": [], "search": []}
QS, MS, T = (.5, .1, .01), (1, 4, 16, 64, 256), 128
for m in MS if stage == 'response' else ():
    hit = torch.zeros(len(h), len(QS), 50)
    for k in range(len(h)):
        p = probs(hR[k]); S = torch.multinomial(p, m * T, True).view(T, m)
        rows = torch.randint(V, (2048,)); c = (hR[k] / p)[S]                    # T,m
        bg = torch.einsum("rtm,tm->tr", WR[rows][:, S], c); cand = torch.einsum("rtm,tm->tr", WR[top.indices[k]][:, S], c)
        for a, q in enumerate(QS): hit[k, a] = (cand > bg.quantile(1 - q, dim=1, keepdim=True)).float().mean(0)
    for a, q in enumerate(QS):
        w = hit[:, a, 0]
        out["response"].append(dict(m=m, q=q, r_c=r_c(q), winner_r=w.mean().item(), winner_above_rc=(w > r_c(q)).float().mean().item(),
            winner_is_max_r=(hit[:, a].argmax(1) == 0).float().mean().item()))
def search(k, m, q, N=4096, iters=300):
    p = probs(hR[k]); full = V * d; ops = 0; L = torch.randint(V, (N,))
    for it in range(iters):
        S = torch.multinomial(p, m, True); c = (hR[k] / p)[S]   # block shared by an iteration's cells
        thr = (WR[torch.randint(V, (512,))[:, None], S] @ c).quantile(1 - q); ops += (N + 512) * m
        act = WR[L[:, None], S] @ c > thr; j = torch.randint(N, (N,))
        L = torch.where(act, L, torch.where(act[j], L[j], torch.randint(V, (N,))))
        u, n = L.unique(return_counts=True)
        if n.max() > N * .5: break
    t = u[n.argmax()].item(); lp = (h[k] @ W.T).log_softmax(-1)
    return t == win[k].item(), (lp[t] - lp[win[k]]).exp().item(), ops / full, it < iters - 1
CFG = ((16, .01), (64, .01), (256, .01), (64, .1))
for m, q in CFG[int(stage[6:]):][:1] if stage.startswith('search') else ():
    r = torch.tensor([search(k, m, q) for k in range(40)], dtype=torch.float).mean(0)
    out["search"].append(dict(m=m, q=q, agree=r[0].item(), rel_prob=r[1].item(), cost=r[2].item(), converged=r[3].item()))
if stage.startswith("halving"):                                 # non-SDS comparison: eliminate losers in rounds
    out["halving"] = []
    for m0 in (32, 64):
        ok = cost = 0
        for k in range(len(h)):
            order = (h[k].abs() * sd).argsort(descending=True); keep = torch.arange(V); used, m, s = 0, m0, torch.zeros(V)
            while used < d:
                J = order[used:m]; s = s + W[keep][:, J] @ h[k][J] if len(keep) < V else W[:, J] @ h[k][J]
                cost += len(keep) * len(J); used = m
                if used >= d: break
                i = s.topk(max(len(keep) // 16, 16)).indices; keep, s = keep[i], s[i]; m = min(m * 2, d)
            ok += keep[s.argmax()].item() == win[k].item()
        out["halving"].append(dict(m0=m0, n=len(h), agree=ok / len(h), cost=cost / len(h) / (V * d)))
json.dump(out, open(f"out_{part}_{stage}.json", "w"), indent=1)
