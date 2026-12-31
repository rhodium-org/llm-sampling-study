"""llm-sampling-study REQ-0007, REQ-0008. Can a search that follows the attention from token to token replace scoring every key?
usage: track.py out.json recording.npz...   |   track.py --report out.json...

Two questions, both on recorded queries and keys, cost in multiply-adds and bytes (never a speed):
 1. novelty: how much of the attention falls on keys that were NOT near the previous tokens' important keys?
 2. methods: at an equal budget, how much of the attention does each method find?
The first FIRST and last LAST keys are always scored exactly, by every method, and are left out of all results."""
import json, sys, numpy as np
FIRST, LAST = 4, 32
STEPS, EVERY = 60, 4                     # reply tokens per conversation; methods run on every 4th layer
IMPORTANT, NEEDLE = 0.001, 0.05          # attention weight that makes a key important / a needle
BUDGETS = [0.06, 0.12, 0.25]       # share of the multiply-adds of scoring every key
ROUNDS, COORDS = 6, 16                   # of the search
METHODS = ["oracle", "eliminate", "random", "follow", "cold", "warm", "warm+near", "warm+near+heads"]
SEARCH = {"cold": (0, 0, 0), "warm": (1, 0, 0), "warm+near": (1, 1, 0), "warm+near+heads": (1, 1, 1)}

def weights(q, k):
    """q: head, dim. k: kv head, position, dim. -> head, position"""
    g = len(q) // len(k); s = np.concatenate([q[i * g:(i + 1) * g] @ k[i].T for i in range(len(k))]) / q.shape[1] ** .5
    s -= s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)

def exact_top(q, k, cand, m):
    """score cand exactly, return them best first"""
    return cand[np.argsort(-(k[cand] @ q))][:m]

def lines(coords): return len(np.unique(np.asarray(coords) // 32)) * 64     # bytes read from one 16-bit key

def search(rng, q, k, lo, hi, B, start, near, pool, std):
    """Stochastic search for one head. Returns (keys to score exactly, multiply-adds, bytes).
    Test: is the partial score above the population's median? The coordinates of a round are drawn by importance and
    shared, so scores compare. A failed agent asks a random agent: passed -> copy its key (or a neighbour), else redraw."""
    d = len(q); m = max(1, int(B / 2)); A = max(4, int(B / 2 * d / (ROUNDS * COORDS)))
    x = rng.integers(lo, hi, A)
    if start is not None and len(start):
        if near: start = np.stack([start, start + 1], 1).ravel()          # the target may have moved on by one
        s = start[(start >= lo) & (start < hi)][:3 * A // 4]; x[:len(s)] = s
    w = np.abs(q) * std + 1e-12; perm = rng.choice(d, ROUNDS * COORDS, replace=False, p=w / w.sum())
    seen, mac, byt = {}, 0, 0
    for r in range(ROUNDS):
        J = perm[r * COORDS:(r + 1) * COORDS]; u, inv = np.unique(x, return_inverse=True)
        su = k[np.ix_(u, J)] @ q[J]; mac += len(u) * COORDS; byt += len(u) * lines(J)
        s = su[inv]; good = s > np.median(s)
        z = (su - su.mean()) / (su.std() + 1e-9)
        for i, v in zip(u.tolist(), z.tolist()):
            n, t = seen.get(i, (0, 0.)); seen[i] = (n + 1, t + v)
        if r == ROUNDS - 1: break
        ask = rng.integers(0, A, A); src, ok = x[ask], good[ask]
        if pool is not None and len(pool):                   # half of the questions go to the other heads
            other = rng.random(A) < .5; src = np.where(other, rng.choice(pool, A), src); ok = ok | other
        if near: src = src + rng.choice([0, 0, 1, 1, -1, 2], A)
        x = np.where(good, x, np.where(ok, np.clip(src, lo, hi - 1), rng.integers(lo, hi, A)))
    pos = np.fromiter(seen, int); val = np.array([t / n ** .5 for n, t in seen.values()])
    return pos[np.argsort(-val)[:m]], mac, byt

def one(rng, name, q, k, p, lo, hi, B, prev, pool, std):
    """the keys a method finds for one head within B keys' worth of arithmetic -> (keys, multiply-adds, bytes)"""
    d = len(q); full = lambda c: (len(c) * d, len(c) * d * 2)
    if name == "oracle": c = lo + np.argsort(-p[lo:hi])[:int(B)]; return (c, *full(c))
    if name == "random": c = rng.choice(np.arange(lo, hi), min(int(B), hi - lo), replace=False); return (c, *full(c))
    if name == "eliminate":                                  # a few coordinates of every key, stored together
        N = max(1, int(B / 2 * d / (hi - lo))); J = np.argsort(-np.abs(q) * std)[:N]
        m = max(1, int(B - (hi - lo) * N / d)); s = k[lo:hi][:, J] @ q[J]; c = lo + np.argsort(-s)[:m]
        a, b = full(c); return c, a + (hi - lo) * N, b + (hi - lo) * N * 2
    if name == "follow":                                     # no agents: last token's best keys, their neighbours, random rest
        c = np.empty(0, int)
        if prev is not None: c = (prev[:max(1, int(B / 6))][:, None] + [0, 1, -1]).ravel()
        c = np.unique(c[(c >= lo) & (c < hi)]); c = np.unique(np.r_[c, rng.integers(lo, hi, max(0, int(B) - len(c)))])
        return (c, *full(c))
    warm, near, heads = SEARCH[name]
    c, a, b = search(rng, q, k, lo, hi, B, prev if warm else None, near, pool if heads else None, std)
    e, f = full(c); return c, a + e, b + f

def novelty(P, first, L):
    """P: per step (head, position) weights. Share of attention that a neighbourhood of the past would have caught."""
    out = {}; H = len(P[0]); hist = [[] for _ in range(H)]
    rows = {f"{b} back, +-{w}": [0., 0., 0, 0, 0.] for b in (1, 8) for w in (0, 1, 4)}; steps = 0
    for t, p in enumerate(P):
        n = p.shape[1]; hi = n - LAST
        for h in range(H):
            imp = FIRST + np.flatnonzero(p[h, FIRST:hi] >= IMPORTANT)
            if t >= max(first, 8):
                steps += 1
                for b in (1, 8):
                    old = np.concatenate(hist[h][-b:])
                    for w in (0, 1, 4):
                        near = np.zeros(n + 2 * w, bool)
                        for o in range(2 * w + 1): near[old + o] = True
                        near = near[w:w + n]; r = rows[f"{b} back, +-{w}"]; hit = near[imp]; needle = p[h, imp] >= NEEDLE
                        r[0] += p[h, imp].sum(); r[1] += p[h, imp][~hit].sum(); r[2] += int(needle.sum())
                        r[3] += int((needle & ~hit).sum()); r[4] += near[FIRST:hi].mean()
            # the next token may also find what has just left the window of the last keys
            hist[h].append(np.flatnonzero(p[h] >= IMPORTANT)); hist[h] = hist[h][-8:]
    for a, r in rows.items(): out[a] = dict(mass=r[0], new_mass=r[1], needles=r[2], new_needles=r[3], area=r[4], n=steps)
    return out

def methods(P, qs, k, start, prompt, fact, seed, names=METHODS, budgets=BUDGETS):
    """run every method over consecutive steps; score only the reply"""
    H, g = len(qs), len(qs) // len(k); std = k.std(1); res = {}
    for name in names:
        for b in budgets:
            rng = np.random.default_rng(seed); a = np.zeros(10)
            # the prompt was read with exact attention, so its last token's scores are known
            prev = [np.argsort(-P[0][h])[:max(8, int(b * P[0].shape[1]))] for h in range(H)]
            for t, p in enumerate(P[1:], 1):
                n = p.shape[1]; lo, hi = FIRST, n - LAST; B = b * n - FIRST - LAST
                pool = np.concatenate([x[:16] for x in prev]); new = []
                for h in range(H):
                    kk = k[h // g, :n]; c, mac, byt = one(rng, name, qs[h, t], kk, p[h], lo, hi, B, prev[h], pool, std[h // g])
                    # what a real engine remembers: its own exact scores, including those of the last keys
                    new.append(exact_top(qs[h, t], kk, np.r_[c, np.arange(hi, n)], max(8, int(B))))
                    if start + t < prompt - 1: continue      # this query does not choose a reply token
                    w = p[h]; f = np.zeros(n, bool); f[c] = True; body = np.zeros(n, bool); body[lo:hi] = True
                    ned = body & (w >= NEEDLE); fa = np.zeros(n, bool); fa[max(lo, fact[0]):fact[1]] = True; fa &= body & (w >= .01)
                    a += [w[body].sum(), w[f].sum(), ned.sum(), (ned & f).sum(), fa.sum(), (fa & f).sum(),
                          mac + (FIRST + LAST) * 128, byt + (FIRST + LAST) * 256, n * 128, n * 256]
                prev = new
            res[f"{name}|{b}"] = a.tolist()
    return res

def report(files):
    nov, met = {}, {}
    for f in files:
        for r in json.load(open(f)):
            for a, v in r["novelty"].items():
                o = nov.setdefault(a, dict.fromkeys(v, 0))
                for x in v: o[x] += v[x]
            for a, v in r["methods"].items(): met[a] = np.add(met.get(a, np.zeros(10)), v)
    print("| Looking near the important keys of | Keys covered | Attention missed | Needles missed |\n|---|---|---|---|")
    for a, v in nov.items(): print(f"| {a} | {v['area'] / v['n']:.1%} | {v['new_mass'] / v['mass']:.1%} | {v['new_needles']}/{v['needles']} = {v['new_needles'] / max(1, v['needles']):.1%} |")
    print("\n| Method | Budget | Multiply-adds | Bytes | Attention found | Needles found | Keys in the fact found |\n|---|---|---|---|---|---|---|")
    for a, v in met.items():
        n, b = a.split("|"); print(f"| {n} | {float(b):.0%} | {v[6] / v[8]:.1%} | {v[7] / v[9]:.1%} | {v[1] / v[0]:.1%} | {v[3] / max(1, v[2]):.1%} | {v[5] / max(1, v[4]):.1%} |")

def analyse(path, layers=None):
    z = np.load(path); Q, K = z["q"], z["k"]; first, prompt, fact = int(z["first"]), int(z["prompt"]), z["fact"]; out = []
    for l in range(len(Q)):
        q, k = Q[l].astype(np.float32), K[l].astype(np.float32); P = [weights(q[:, t], k[:, :first + t + 1]) for t in range(min(q.shape[1], prompt - first + STEPS))]
        r = dict(file=path, layer=l, novelty=novelty(P, prompt - 1 - first, None), methods={})
        if l % EVERY == 0 and (layers is None or l in layers): r["methods"] = methods(P, q, k, first, prompt, fact, l)
        out.append(r); print(path, "layer", l, flush=True)
    return out

if __name__ == "__main__":
    if sys.argv[1] == "--report": report(sys.argv[2:])
    else: json.dump([r for f in sys.argv[2:] for r in analyse(f)], open(sys.argv[1], "w"), default=float)
