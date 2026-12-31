"""Far text as summaries, on recorded attention (llm-sampling-study REQ-0020). usage: summary.py prefix...   As rules.py, and in addition every block
between has the mean of its keys and of its values, read by every token (that is 1/32 of the cells between, charged as such).
 sum        every block between counts as 32 cells with the mean key and value
 sum*       the same, times one factor per head and group that makes up for the averaging, from the blocks that are read
 sum+X      what is read by rule X corrects its summary: summary + (exact - summary)/probability
 sum>X      what is read by rule X counts itself, all other blocks count as sum*: nothing is weighted"""
import glob, os, sys, numpy as np
from need import load, attention
from rules import choose, A, LOCAL, W, G
M = int(os.environ.get("M", 1024)); RULES = os.environ.get("RULES", "none octaves before best sum sum* sum+octaves sum+before sum>before sum>best").split()
if __name__ == "__main__":
    print("| Tokens before | Rule | Cells between that are read | Error, mean | 95% |\n|---|---|---|---|---|")
    for p in sys.argv[1:]:
        p0 = int(p.split(".")[-1]); R = {r: [] for r in RULES}; cost = {}
        for f in sorted(glob.glob(p + ".*")):
            layer = int(f.split(".")[-1]); q, k, v, _ = load(f); H, nq, d = q.shape; kv = k.shape[1]; g = H // kv
            for c in range(kv):
                Kc, Vc = k[:, c].astype(np.float32), v[:, c].astype(np.float32)
                for a in range(128, nq - G + 1, 192):
                    Q = q[c * g:(c + 1) * g, a - G:a + G]; lo, hi = A, max(A, (p0 + a - LOCAL) // W * W); nb = (hi - lo) // W
                    s = np.einsum("hqd,nd->hqn", Q, Kc, optimize=True) / d ** .5; s[:, np.arange(len(Kc))[None, :] > (p0 + a - G + np.arange(2 * G))[:, None]] = -np.inf; m = s.max(2, keepdims=True); E = np.exp(s - m)
                    P = E / E.sum(2, keepdims=True); T = E[:, G:].reshape(g * G, -1); X = P[:, G:].reshape(g * G, -1); o = X @ Vc; no = np.linalg.norm(o, axis=1)
                    prev = P[:, :G, lo:hi].reshape(g * G, nb, W).sum(2); Bs = X[:, lo:hi].reshape(g * G, nb, W).sum(2); rng = lambda: np.random.default_rng(layer * 1000 + a + c)
                    kb, vb = Kc[lo:hi].reshape(nb, W, d).mean(1), Vc[lo:hi].reshape(nb, W, d).mean(1); sb = np.exp(np.einsum("hqd,nd->hqn", Q[:, G:], kb, optimize=True).reshape(g * G, nb) / d ** .5 - m[:, G:].reshape(g * G, 1)) * W   # mass of a block by its summary
                    eb = T[:, lo:hi].reshape(g * G, nb, W).sum(2); near = np.r_[0:lo, hi:T.shape[1]]; n0, z0 = T[:, near] @ Vc[near], T[:, near].sum(1); ev = np.einsum("qbw,bwd->qbd", T[:, lo:hi].reshape(g * G, nb, W), Vc[lo:hi].reshape(nb, W, d), optimize=True)
                    for r in RULES:
                        rule = r.split("+")[-1].split(">")[-1] if r[:3] != "sum" or len(r) > 4 else "before"; ms = M // W - (nb // W if r[:3] == "sum" else 0); w = choose(rule, Bs, prev, nb, max(ms, 1), layer, rng())
                        if r[:3] != "sum": num, z = n0 + np.einsum("qbd,b->qd", ev, w), z0 + eb @ w
                        elif r == "sum": num, z = n0 + sb @ vb, z0 + sb.sum(1)
                        elif "+" in r: num, z = n0 + sb @ vb + np.einsum("qbd,b->qd", ev, w) - (sb * w) @ vb, z0 + sb.sum(1) + eb @ w - sb @ w
                        else:
                            got = w > 0; fac = (eb[:, got].sum() / max(sb[:, got].sum(), 1e-30)) if got.any() else 1.; rest = sb * fac * (~got) if r != "sum*" else sb * fac
                            num, z = n0 + rest @ vb, z0 + rest.sum(1)
                            if r != "sum*": num, z = num + np.einsum("qbd,b->qd", ev, got * 1.), z + eb @ (got * 1.)
                        R[r].append(np.linalg.norm(num / np.maximum(z, 1e-6)[:, None] - o, axis=1) / no); cost[r] = nb if r in ("sum", "sum*") else 0 if r == "none" else M
        for r, e in R.items(): e = np.concatenate(e); print(f"| {p0} | {r} | {cost[r]} | {e.mean():.3f} | {np.quantile(e, .95):.3f} |", flush=True)
