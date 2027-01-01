"""How many of the newest words should lead a batch of 16 tokens back to where they were said before? In llama.cpp the words of the whole batch do,
which has 512 tokens. On attention recorded there (reading/record.cpp, Qwen2.5-1.5B, chat 1 of longc.txt) the lists of this engine are made for groups
of 16 tokens, for several windows, and two things are measured: the error of a head's result, |o' - o| / |o|, and the share of the far keys that got at
least 5% of a token's attention and were read. usage: window.py LENGTHS FAR PREFIX CHATS.txt CHAT, e.g. window.py 7000,14000,29000 1024,4096 rec/c1 longc.txt 1"""
import glob, math, sys, numpy as np
FIRST, NEWEST, W, G = 256, 1024, 32, 16

def load(f):
    h = np.fromfile(f, np.int32, 5); nq, n, H, kv, d = map(int, h); o = 20
    q = np.fromfile(f, np.float32, H * nq * d, offset=o).reshape(H, nq, d); o += H * nq * d * 4
    k = np.fromfile(f, np.float16, n * kv * d, offset=o).reshape(n, kv, d); o += n * kv * d * 2
    return q, k, np.fromfile(f, np.float16, n * kv * d, offset=o).reshape(n, kv, d)

def attention(q, k, p0):                                      # heads, tokens, cells; token i is cell p0 + i and sees nothing after itself
    s = np.einsum("hqd,nd->hqn", q, k.astype(np.float32), optimize=True) / q.shape[2] ** .5
    s[:, np.arange(k.shape[0])[None, :] > p0 + np.arange(q.shape[1])[:, None]] = -np.inf
    s -= s.max(2, keepdims=True); np.exp(s, s); s /= s.sum(2, keepdims=True); return s

def draw(rng, u, m):                                          # m blocks with a chance in proportion to u, at most 1: one over the chance, 0 = not drawn
    sure = np.zeros(len(u), bool); m = min(m, int((u > 0).sum()))
    while True:
        r = m - sure.sum(); p = np.where(sure, 1., u * r / max(u[~sure].sum(), 1e-300) if r > 0 else 0.); new = (p > 1) & ~sure
        if not new.any(): break
        sure |= new
    c = np.cumsum(p) + rng.random(); got = np.floor(c + 1e-9) > np.floor(np.r_[c[0] - p[0], c[:-1]] + 1e-9); return np.where(got, 1 / np.maximum(p, 1e-12), 0.)

def by_words(ids, where, window, lo, hi, n):                  # as llama_attn_words::find: the n blocks that hold the rarest of the newest words
    score = np.zeros(hi - lo)
    for t in set(ids[-window:]):
        b = where[t]; b = b[(b >= lo) & (b < hi)]
        if len(b): score[b - lo] += math.log((hi - lo) / len(b)) ** 4
    i = np.flatnonzero(score > 0); i = i[np.lexsort((-i, -score[i]))][:n]; return np.sort(i)

def weights(nb, far, limit, sure, rng):                       # of the blocks between, 0 = not read
    d = nb - 1 - np.arange(nb); octave = np.array([int(x * W // NEWEST).bit_length() for x in d]); u = 1 / np.bincount(octave)[octave]
    w = np.zeros(nb); u[sure] = 0; m = far // W - len(sure)
    if m > 0 and (u > 0).any(): w = np.minimum(draw(rng, u, m), limit)
    w[sure] = 1; return w

if __name__ == "__main__":
    lengths, fars, prefix = [int(x) for x in sys.argv[1].split(",")], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    ids = [int(x) for x in open(sys.argv[4]).read().split("\n")[int(sys.argv[5])].split()[1:]]
    ways = [("nothing between", 0, 0, 0), ("random", 0, 1e9, 0), ("random, limit 16", 0, 16, 0)] + [(f"half by {w} words, limit 16", w, 16, .5) for w in (16, 32, 64, 128, 256, 512)]
    print("| Tokens before | Far tokens | Way | Error, mean | 95% | Far keys found |\n|---|---|---|---|---|---|")
    for p0 in lengths:
        R = {(far, x[0]): [[], 0, 0] for far in fars for x in ways}
        for f in sorted(glob.glob(f"{prefix}.{p0}.*")):
            layer = int(f.split(".")[-1]); q, k, v = load(f); H, nq, _ = q.shape; kv = k.shape[1]; g = H // kv
            if layer == 0:                                    # the text belongs to the recording if equal words have equal values
                x = v.reshape(len(v), -1).astype(np.float32); seen = {}; a = [(i, seen[t]) for i, t in enumerate(ids[:len(v)]) if seen.setdefault(t, i) != i]; i, j = np.array(a).T
                e = np.linalg.norm(x[i] - x[j], axis=1) / np.linalg.norm(x[i], axis=1); assert np.quantile(e, .99) < .1, "another text"; print(f"# {p0}: values of repeated words differ by {np.median(e):.4f}", file=sys.stderr)
            for c in range(kv):
                for a in range(0, nq - G + 1, 64):
                    n = p0 + a + G; P = attention(q[c * g:(c + 1) * g, a:a + G], k[:n, c], p0 + a); V = v[:n, c].astype(np.float32)
                    nb = (n - G - NEWEST - FIRST) // W; lo, hi = FIRST, FIRST + nb * W
                    T = P.reshape(g * G, -1); o = T @ V; no = np.linalg.norm(o, axis=1); B = T[:, lo:hi].reshape(g * G, nb, W); need = B >= .05
                    near = T.copy(); near[:, lo:hi] = 0; on, mn = near @ V, near.sum(1)
                    where = {}
                    for t in set(ids[max(0, n - 512):n]): where[t] = np.unique(np.flatnonzero(np.array(ids[:n]) == t) // W)
                    for far in fars:
                        for name, window, limit, share in ways:
                            if limit == 0: w = np.zeros(nb)
                            else:
                                sure = by_words(ids[:n], where, window, lo // W, hi // W, int(share * far / W)) if window else np.zeros(0, int)
                                w = weights(nb, far, limit, sure, np.random.default_rng(layer * 1000 + a + c))
                            b = np.flatnonzero(w); M = (B[:, b] * w[b][None, :, None]).reshape(g * G, -1); idx = (lo + b[:, None] * W + np.arange(W)).ravel()
                            x = (on + (M @ V[idx] if len(b) else 0)) / (mn + M.sum(1))[:, None]; r = R[far, name]
                            r[0].append(np.linalg.norm(x - o, axis=1) / no); r[1] += (need & (w > 0)[None, :, None]).sum(); r[2] += need.sum()
        for (far, name), (e, got, all) in R.items():
            e = np.concatenate(e); print(f"| {p0} | {far if name != 'nothing between' else 0} | {name} | {e.mean():.3f} | {np.quantile(e, .95):.3f} | {got / max(all, 1):.0%} |", flush=True)
