"""Does a weight of 1/probability help or harm when blocks are drawn rarely? The rules octaves and before of rules.py on recorded attention, with
the weight of a block limited (llm-sampling-study REQ-0020). usage: weights.py prefix:MID,MID...   e.g. reading/rec/c1.29000:256,1024
MID: cells between start and newest that may be read. 256 of 29000 are as rare as 1024 of 120000."""
import glob, sys, numpy as np
from rules import choose, A, LOCAL, W
from need import load, attention
G = 64; CAPS = [1, 4, 16, 64, 1e9]
for p, mids in [(a.rsplit(":", 1)[0], [int(x) for x in a.rsplit(":", 1)[1].split(",")]) for a in sys.argv[1:]]:
    p0 = int(p.split(".")[-1]); R = {}; top = {}
    for f in sorted(glob.glob(p + ".*")):
        layer = int(f.split(".")[-1]); q, k, v, _ = load(f); H, nq, d = q.shape; kv = k.shape[1]; g = H // kv
        for c in range(kv):
            for a in range(128, nq - G + 1, 128):
                P = attention(q[c * g:(c + 1) * g, a - G:a + G], k[:, c], p0 + a - G); V = v[:, c].astype(np.float32); lo, hi = A, max(A, (p0 + a - LOCAL) // W * W); nb = (hi - lo) // W
                T = P[:, G:].reshape(g * G, -1); o = T @ V; no = np.linalg.norm(o, axis=1); B = T[:, lo:hi].reshape(g * G, nb, W); prev = P[:, :G, lo:hi].reshape(g * G, nb, W).sum(2)
                near = T.copy(); near[:, lo:hi] = 0; on, mn = near @ V, near.sum(1)
                for m in mids:
                    for r in ("none", "octaves", "before"):
                        w = choose(r, B.sum(2), prev, nb, m // W, layer, np.random.default_rng(layer * 1000 + a + c)); i = np.flatnonzero(w); top.setdefault((m, r), []).append(w.max())
                        for cap in (CAPS if r != "none" else [1]):
                            u = np.minimum(w[i], cap); M = (B[:, i] * u[None, :, None]).reshape(g * G, -1); idx = (lo + i[:, None] * W + np.arange(W)).ravel()
                            x = (on + M @ V[idx]) / (mn + M.sum(1))[:, None]; R.setdefault((m, r, cap), []).append(np.linalg.norm(x - o, axis=1) / no)
    print(f"\n{p0} tokens before | far | rule | weight at most | mean | root mean square | 95% | 99.9% | largest weight drawn")
    for (m, r, cap), e in R.items(): e = np.concatenate(e); print(f"{p0} | {m if r != 'none' else 0} | {r} | {cap if cap < 1e9 else 'none':>4} | {e.mean():.3f} | {np.sqrt((e**2).mean()):.3f} | {np.quantile(e, .95):.3f} | {np.quantile(e, .999):.2f} | {np.mean(top[m, r]):.0f}", flush=True)
