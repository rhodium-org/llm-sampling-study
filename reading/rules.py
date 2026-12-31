"""Rules for what a group of tokens looks at while a text is read, on recorded attention (llm-sampling-study REQ-0020). usage: rules.py prefix...
All rules read the first A cells and everything from LOCAL cells before the group on; they differ in what they do with the cells between, for
which they may read MID cells per key head and group (the heads that share keys share the choice), whatever the length. Groups of G tokens.
 none       nothing (Star Attention looks like this: first block and own block)
 next       the MID cells before the local ones: a longer local window
 butterfly  one stretch of MID cells 2^s*MID further back, s changes with the layer
 octaves    one block or more at random from every doubling of the distance, each counts 1/probability
 random     blocks at random from all between, each counts 1/probability
 before     by what the group before looked at (its true attention), with a chance for every block, 1/probability
 pilot      by what 4 of the G tokens look at (they read everything between, which is charged), 1/probability
 best       the best blocks, known in advance, nothing weighted
Error: |o' - o| / |o| of a head's result, mean and 95th percentile; found: share of the keys between with 5% of a token's attention that were read."""
import glob, os, sys, numpy as np
from need import load, attention
A, LOCAL, W, G = 256, 1024, 32, int(os.environ.get("G", 64)); MIDS = eval(os.environ.get("MID", "(512, 1024, 2048)"))
RULES = os.environ.get("RULES", "none next butterfly octaves random before pilot best").split()
def draw(rng, u, m):                                          # m blocks with probability in proportion to u, at most 1: chosen, weights
    u = np.maximum(u, 1e-12); m = min(m, len(u)); sure = np.zeros(len(u), bool)
    while True:
        r = m - sure.sum(); p = np.where(sure, 1., u * r / max(u[~sure].sum(), 1e-300) if r > 0 else 0.); new = (p > 1) & ~sure
        if not new.any(): break
        sure |= new
    c = np.cumsum(p) + rng.random(); got = np.floor(c + 1e-9) > np.floor(np.r_[c[0] - p[0], c[:-1]] + 1e-9); return got, np.where(got, 1 / np.maximum(p, 1e-12), 0.)
def choose(rule, B, prev, nb, m, layer, rng):                 # B: queries, blocks between (true attention); prev: the same of the group before
    w = np.zeros(nb)
    if m >= nb or nb == 0: return np.ones(nb)
    if rule == "none": return w
    if rule == "next": w[-m:] = 1; return w
    if rule == "butterfly":
        S = max(1, int(np.ceil(np.log2(nb / m)))); s = layer // 4 % S; end = nb - (m << s) + m if s else nb; end = max(m, end - m) if s else nb; w[max(0, end - m):end] = 1; return w
    if rule == "random": return draw(rng, np.ones(nb), m)[1]
    if rule == "octaves":                                     # distance in blocks from the local window: [0, L), [L, 2L), [2L, 4L) ...
        d = nb - 1 - np.arange(nb); o = np.floor(np.log2(np.maximum(d * W / LOCAL, .5) * 2)).astype(int); u = 1 / np.bincount(o)[o]; return draw(rng, u, m)[1]
    if rule == "best":
        i = np.argsort(-B.max(0))[:m]; w[i] = 1; return w
    if rule == "pilot":
        t = rng.choice(B.shape[1] if False else len(B), 4 * (len(B) // G), replace=False); m -= int(np.ceil(nb * 4 / G)); u = B[t].max(0) if m > 0 else None
        if m <= 0: return w
        return draw(rng, u + .3 / nb, m)[1]
    if rule == "before": u = prev.max(0); u = np.maximum(u, .5 * np.r_[u[1:], 0]); u = np.maximum(u, .5 * np.r_[0, u[:-1]]); return draw(rng, u + .3 / nb, m)[1]
if __name__ == "__main__":
    print("| Tokens before | Cells between that are read | Rule | Error, mean | 95% | Found |\n|---|---|---|---|---|---|")
    for p in sys.argv[1:]:
        p0 = int(p.split(".")[-1]); R = {(m, r): [[], 0, 0] for m in MIDS for r in RULES}
        for f in sorted(glob.glob(p + ".*")):
            layer = int(f.split(".")[-1]); q, k, v, _ = load(f); H, nq, d = q.shape; kv = k.shape[1]; g = H // kv
            for c in range(kv):
                for a in range(128, nq - G + 1, 128):
                    P = attention(q[c * g:(c + 1) * g, a - G:a + G], k[:, c], p0 + a - G); V = v[:, c].astype(np.float32); lo, hi = A, max(A, (p0 + a - LOCAL) // W * W); nb = (hi - lo) // W
                    T = P[:, G:].reshape(g * G, -1); o = T @ V; no = np.linalg.norm(o, axis=1); B = T[:, lo:hi].reshape(g * G, nb, W); need = B >= .05; Bs = B.sum(2); prev = P[:, :G, lo:hi].reshape(g * G, nb, W).sum(2)
                    oB = None
                    for (m, r), acc in R.items():
                        w = choose(r, Bs, prev, nb, m // W, layer, np.random.default_rng(layer * 1000 + a + c)); x = T.copy(); x[:, lo:hi] = (B * w[None, :, None]).reshape(g * G, -1); x /= x.sum(1, keepdims=True)
                        acc[0].append(np.linalg.norm(x @ V - o, axis=1) / no); acc[1] += (need & (w > 0)[None, :, None]).sum(); acc[2] += need.sum()
        for (m, r), (e, a, b) in R.items(): e = np.concatenate(e); print(f"| {p0} | {m if r != 'none' else 0} | {r} | {e.mean():.3f} | {np.quantile(e, .95):.3f} | {a / max(b, 1):.0%} |", flush=True)
