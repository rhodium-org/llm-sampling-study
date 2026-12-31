"""Refinement tree on the vocabulary: a binary tree of token groups, searched from the top keeping the best `beam` groups per level.
Cost = dot products of full width, against one per token for the full output layer. Also the exact version with bounds."""
import torch; torch.set_num_threads(4); torch.manual_seed(0)
d = torch.load("capture.pt"); W, H = d["W"], d["h"]; n = len(W); full = (H @ W.T); win = full.argmax(1)
order = torch.arange(n); bounds = [(0, n)]; levels = []; LEAF = 16
def split(ix):
    X = W[ix]; c = X[torch.randint(len(X), (2,))]
    for _ in range(6):
        g = X @ (c[0] - c[1]) - (c[0] @ c[0] - c[1] @ c[1]) / 2; o = g.argsort(descending=True); k = len(X) // 2   # balanced
        c = torch.stack((X[o[:k]].mean(0), X[o[k:]].mean(0)))
    return ix[o[:k]], ix[o[k:]]
groups = [order]
while len(groups[0]) > LEAF:
    groups = [h for g in groups for h in split(g)]
    C = torch.stack([W[g].mean(0) for g in groups]); R = torch.stack([(W[g] - c).norm(dim=1).max() for g, c in zip(groups, C)])
    levels.append((C, R)); print("level", len(levels), "groups", len(groups), flush=True)
L = len(levels); leaf = groups; mx = max(len(g) for g in leaf); pad = torch.stack([torch.cat((g, g[-1:].expand(mx - len(g)))) for g in leaf])
for beam in (4, 16, 64, 256, 1024, 2048):
    hit = 0; cost = 0
    for h, w in zip(H, win):
        cur = torch.tensor([0, 1])
        for l, (C, R) in enumerate(levels):
            s = C[cur] @ h; cost += len(cur)
            if len(cur) > beam: cur = cur[s.topk(beam).indices]
            if l < L - 1: cur = torch.cat((2 * cur, 2 * cur + 1))
        t = pad[cur].flatten(); cost += len(t); hit += int((t == w).any())
    print(f"beam {beam:5d}  dot products {cost/len(H):8.0f} = {cost/len(H)/n:6.1%} of full  winner found {hit}/{len(H)}", flush=True)
C, R = levels[-1]; ub = H @ C.T + H.norm(dim=1, keepdim=True) * R; best = full.max(1, keepdim=True).values
print(f"exact with bounds: at least {(ub >= best).float().mean():.1%} of the smallest groups cannot be ruled out")
