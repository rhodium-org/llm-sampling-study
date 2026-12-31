"""Refinement tree on MLP weights: collapse n columns to n/2 recursively, then evaluate only part of the tree for each input.
Cost = columns evaluated. Error = |y - y_exact| / |y_exact| on activations from complete replies.
Arms: level (one whole level, no refinement), adaptive (split the node with the largest error for THIS input),
topk (no tree: the largest |x|*|column|), rankk (best possible fixed collapse to k columns, fitted on other inputs)."""
import sys, heapq; from chat import *
torch.manual_seed(0)

def build(C, by="direction"):
    """C [n, d] columns. Returns per level: proto [m, d], and for every leaf its node and coefficient."""
    n = len(C); node = torch.arange(n); coef = C.norm(dim=1).clamp(min=1e-12); P = C / coef[:, None]; wt = coef ** 2
    out = [(P, node.clone(), coef.clone())]; sims = []
    while len(P) > 1:
        S = (P @ P.T); A = S.abs(); A.fill_diagonal_(-1); m = len(P); used = torch.zeros(m, dtype=torch.bool); pairs = []
        k = min(32, m - 1); v, ix = A.topk(k, 1); o = v.flatten().argsort(descending=True) if by == "direction" else torch.empty(0)
        if by == "magnitude":
            z = wt.argsort().tolist(); pairs = list(zip(z[::2], z[1::2]))
            for i, j in pairs: used[i] = used[j] = True
        for t in o.tolist():
            i, j = t // k, int(ix[t // k, t % k])
            if not used[i] and not used[j]: used[i] = used[j] = True; pairs.append((i, j))
        rest = (~used).nonzero().flatten().tolist()
        while len(rest) > 1: pairs.append((rest.pop(), rest.pop()))
        a = torch.tensor([p[0] for p in pairs]); b = torch.tensor([p[1] for p in pairs]); c = S[a, b]; sims.append(c.abs().mean().item())
        # top direction of the two weighted unit vectors
        wa, wb = wt[a], wt[b]; th = 0.5 * torch.atan2(2 * (wa * wb).sqrt() * c, wa - wb)
        Q = (th.cos() * wa.sqrt())[:, None] * P[a] + (th.sin() * wb.sqrt())[:, None] * P[b]
        if rest: Q = torch.cat((Q, P[rest]))
        Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-12)
        par = torch.zeros(m, dtype=torch.long); par[a] = torch.arange(len(pairs)); par[b] = torch.arange(len(pairs))
        w2 = torch.zeros(len(Q)); w2.index_add_(0, par[torch.cat((a, b))], torch.cat((wa, wb)))
        if rest: par[rest[0]] = len(pairs); w2[len(pairs)] = wt[rest[0]]
        node = par[node]; P, wt = Q, w2; coef = (C * P[node]).sum(1); out.append((P, node.clone(), coef.clone()))
    return out, sims

def test(name, C, X, Xfit, by="direction"):
    n = len(C); T, sims = build(C, by); Y = X @ C; ny = Y.norm(dim=1); err = lambda Z: ((Z - Y).norm(dim=1) / ny).mean().item()
    cn = C.norm(dim=1); L = len(T); r2 = [((C - c[:, None] * P[nd]) ** 2).sum(1) for P, nd, c in T]
    B = [n // 2, n // 4, n // 8, n // 16, 64, L]
    res = {k: [] for k in ("level", "adaptive", "topk", "rankk")}
    U, s, Vt = torch.linalg.svd(Xfit @ C, full_matrices=False)          # best output subspace for typical inputs
    val = {}
    for b in B:
        l = next(i for i, t in enumerate(T) if len(t[0]) <= b); P, nd, c = T[l]
        z = torch.zeros(len(X), len(P)).index_add_(1, nd, X * c); res["level"].append(err(z @ P))
        S = X.abs() * cn; m = S >= S.topk(b, 1).values[:, -1:]; res["topk"].append(err((X * m) @ C))
        V = Vt[:b]; res["rankk"].append(err(Y @ V.T @ V))
    Z = [torch.zeros(len(X), len(P)).index_add_(1, nd, X * c) for P, nd, c in T]
    E = [torch.zeros(len(X), len(P)).index_add_(1, nd, X ** 2 * r) for (P, nd, c), r in zip(T, r2)]
    kids = [[[] for _ in range(len(P))] for P, _, _ in T]
    for l in range(1, L):
        seen = {}
        for ch, pa in zip(T[l - 1][1].tolist(), T[l][1].tolist()): seen[ch] = pa
        for ch, pa in seen.items(): kids[l][pa].append(ch)
    A = {b: torch.zeros_like(Y) for b in B}
    for q in range(len(X)):
        El = [e[q].tolist() for e in E]; h = [(-El[-1][0], L - 1, 0)]; cnt = 1; done = []
        for b in sorted(B):
            while cnt < b and h:
                e, l, i = heapq.heappop(h)
                if l == 0: done.append((l, i)); continue
                for c in kids[l][i]: heapq.heappush(h, (-El[l - 1][c], l - 1, c))
                cnt += len(kids[l][i]) - 1
            fr = done + [(l, i) for _, l, i in h]
            for l in range(L):
                ix = [i for ll, i in fr if ll == l]
                if ix: A[b][q] += Z[l][q, ix] @ T[l][0][ix]
    res["adaptive"] = [err(A[b]) for b in B]
    print(f"\n{name} n={n}  mean |cos| of merged pairs, first levels: " + " ".join(f"{s:.2f}" for s in sims[:4]))
    print("columns   " + " ".join(f"{b:7d}" for b in B))
    for k, v in res.items(): print(f"{k:9s} " + " ".join(f"{x:7.3f}" for x in v), flush=True)

m, tok = load(4); R = reply_ids(tok, "prompts.json", "rep_full.json"); cap = {}
want = [(int(a.split(":")[0]), a.split(":")[1]) for a in sys.argv[1:]]
for l, p in want: getattr(m.model.layers[l].mlp, p).register_forward_pre_hook(lambda mod, a, k=(l, p): cap.setdefault(k, []).append(a[0][0].detach()))
with torch.no_grad():
    for i, k in R: m.model(i)
    for l, p in want:
        X = cap[l, p]; te = torch.cat(X[::2]); fit = torch.cat(X[1::2]); te = te[torch.randperm(len(te))[:32]]
        C = getattr(m.model.layers[l].mlp, p).weight.detach().T.contiguous(); test(f"layer {l} {p}", C, te, fit[torch.randperm(len(fit))[:6000]])
        if p == "down_proj": test(f"layer {l} {p} paired by MAGNITUDE", C, te, fit[:6000], "magnitude")
        # each output groups its own weights by value: every input is still read, only multiplications are saved
        Y = te @ C; print("own grouping per output, by value:", end=" ")
        o = C.sort(0); xs = te[:, o.indices.T]                                # [q, out, n]
        for g in (2, 4, 16, 64, 256):
            e = torch.linspace(0, len(C), g + 1).long(); v = torch.stack([o.values[a:b].mean(0) for a, b in zip(e, e[1:])], 1)
            z = torch.stack([xs[..., a:b].sum(-1) for a, b in zip(e, e[1:])], -1); print(f"{g} values {(((z * v).sum(-1) - Y).norm(dim=1) / Y.norm(dim=1)).mean():.3f}", end="  ")
        print(flush=True)
        if (l, p) == want[0]: test(f"layer {l} {p} RANDOM weights, same column sizes", torch.randn_like(C) / C.shape[1] ** .5 * C.norm(dim=1, keepdim=True), te, fit[:6000])
