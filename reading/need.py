"""How much of the past does a group of tokens need while a text is read, and does that grow with the length? (llm-sampling-study REQ-0020)
usage: need.py recording-prefix...   e.g. reading/rec/c1.29000      recordings: record.cpp
For every key head, groups of 1, 16, 64 and 256 consecutive tokens with the 6 heads that share the keys: the smallest number of blocks of 32 cells,
the newest 64 cells left out, that together hold all but EPS of every single query's attention, found greedily (so an upper bound of the best).
Also the share of the attention that falls on the first 256 cells, on the newest 1024, and in between."""
import glob, sys, numpy as np
W, EPS, NEW = 32, .1, 64
def load(f):
    h = np.fromfile(f, np.int32, 5); nq, n, H, kv, d = map(int, h); o = 20
    q = np.fromfile(f, np.float32, H * nq * d, offset=o).reshape(H, nq, d); o += H * nq * d * 4
    k = np.fromfile(f, np.float16, n * kv * d, offset=o).reshape(n, kv, d); o += n * kv * d * 2
    v = np.fromfile(f, np.float16, n * kv * d, offset=o).reshape(n, kv, d); o += n * kv * d * 2
    return q, k, v, np.fromfile(f, np.float32, nq * H * d, offset=o).reshape(nq, H, d)
def attention(q, k, p0):                                     # q: heads, queries, d; k: cells, d -> heads, queries, cells
    s = np.einsum("hqd,nd->hqn", q, k.astype(np.float32), optimize=True) / q.shape[2] ** .5
    s[:, np.arange(k.shape[0])[None, :] > p0 + np.arange(q.shape[1])[:, None]] = -np.inf; s -= s.max(2, keepdims=True); np.exp(s, s); s /= s.sum(2, keepdims=True); return s
def greedy(B, left):                                         # B: queries, blocks; blocks until every query misses at most EPS
    miss = B.sum(1) - EPS; n = 0; B = B.copy()
    while (miss > 0).any():
        i = np.minimum(B, np.maximum(miss, 0)[:, None]).sum(0).argmax(); miss -= B[:, i]; B[:, i] = 0; n += 1
    return n
if __name__ == "__main__":
    print("tokens before | layer | needed blocks per group of 1 / 16 / 64 / 256 tokens (6 heads), of so many | attention on first 256, newest 1024, between")
    for p in sys.argv[1:]:
        p0, tot = int(p.split(".")[-1]), []
        for f in sorted(glob.glob(p + ".*"), key=lambda f: int(f.split(".")[-1])):
            q, k, v, _ = load(f); H, nq, d = q.shape; kv = k.shape[1]; g = H // kv; Q = slice(nq - 256, nq); r = []; z = []
            for c in range(kv):
                A = attention(q[c * g:(c + 1) * g, Q], k[:, c], p0 + nq - 256); old = (p0 + nq - 256 - NEW) // W * W
                B = A[:, :, :old].reshape(g, 256, -1, W).sum(3); z.append([A[:, :, :256].sum(2).mean(), A[:, :, old - 1024 + NEW:].sum(2).mean()])
                r.append([np.mean([greedy(B[:, a:a + G].reshape(g * min(G, 256), -1), 0) for a in range(0, 256, max(G, 64) if G > 1 else 37)]) for G in (1, 16, 64, 256)])
            r = np.mean(r, 0); z = np.mean(z, 0); tot.append(np.r_[r, z]); print(f"{p0:6d} | {f.split('.')[-1]:>2} | " + " / ".join(f"{x:5.1f}" for x in r) + f" of {old // W} | {z[0]:.0%} {z[1]:.0%} {max(0, 1 - z.sum()):.0%}", flush=True)
        t = np.mean(tot, 0); print(f"{p0:6d} | mean | " + " / ".join(f"{x:5.1f}" for x in t[:4]) + f" of {old // W} | {t[4]:.0%} {t[5]:.0%} {max(0, 1 - t[4] - t[5]):.0%}")
