"""Reading keys (and values) in whole blocks of neighbouring tokens, shared by the heads that share them.
usage: blocks.py out.json recording.npz...  |  blocks.py --report out.json...      recordings: track/record.py
Cost: share of the blocks read, against exact attention that reads every key ONCE for all sharing heads (=100%).
 random   blocks at random, each drawn block weighted by 1/probability
 track    probability by how much attention the block had when last read (best head), plus an equal floor; same weights
 track-   as track without the weights: what is not read is dropped
 oracle   the best blocks, known in advance
 quest    Quest (arXiv 2406.10774): per block the smallest and largest value of every key coordinate; the blocks with the highest
          possible score for the query are read, each head on its own. 'Read' then counts every block that any sharing head reads,
          plus the summaries (2 keys per block, read by every query)
 quest-g  the same, but one choice for the sharing heads: the largest softmax-scaled bound over the heads
 mix      half of track's blocks chosen by quest-g's bound, the rest as track, weighted
Yardstick 'cut': every key read, values sampled at 0.1% (--attn-cut 0.001 --attn-cut-sample), known to keep replies.
Error: |p' - p| / |p| of a head's attention weights, mean over heads and steps."""
import json, sys, numpy as np
import os
SIZES, SHARES = (tuple(eval(os.environ.get(a, d))) for a, d in (("SIZES", "(16, 64)"), ("SHARES", "(.125, .25, .5)")))
EVERY, STEPS, LAST, NEEDLE = 4, 60, 32, .05
SURE = float(os.environ.get("SURE", 9))      # blocks with this share of a head's attention are certain
FLOOR, NEXT, KEEP = (float(os.environ.get(a, d)) for a, d in (("FLOOR", .3), ("NEXT", .5), ("KEEP", 0)))   # chance of the others; of the block after an important one; memory of old attention per token

def scores(q, k):
    s = q @ k.T / q.shape[1] ** .5; return s - s.max(1, keepdims=True)
def probs(u, want):
    """probabilities proportional to u, at most 1, summing to want"""
    want = min(want, len(u)); p = np.zeros(len(u)); sure = np.zeros(len(u), bool)
    while True:
        r = want - sure.sum(); p = np.where(sure, 1., u * r / max(u[~sure].sum(), 1e-300) if r > 0 else 0.)
        new = (p > 1) & ~sure
        if not new.any(): return p
        sure |= new
def draw(rng, p):                                            # systematic: the number drawn is fixed (up to rounding)
    c = np.cumsum(p) + rng.random(); return np.floor(c) > np.floor(np.r_[c[0] - p[0], c[:-1]])
def run(S, name, W, share, first_scored, seed, stats, bound=None):
    """S: per step the scores (head, position) of one group of heads"""
    rng = np.random.default_rng(seed); g = len(S[0]); mem = None
    if bound is not None: s_max, bound = bound
    for t, s in enumerate(S):
        n = s.shape[1]; e = np.exp(s); P = e / e.sum(1, keepdims=True); hi = (n - LAST) // W; old = hi * W      # blocks 0..hi-1 are full and older than LAST
        E = e[:, :old].reshape(g, hi, W); tail = e[:, old:]
        if mem is None: mem = E.sum(2) / e.sum(1, keepdims=True); newest = tail.sum(1) / e.sum(1); continue                                        # the prompt was read exactly
        if mem.shape[1] < hi: mem = np.concatenate([mem, np.repeat(newest[:, None], hi - mem.shape[1], 1)], 1)
        want = max(1., share * n / W - (n - old) / W - 1)                                                       # block 0 and the tail are always read
        u = mem.max(0); u = np.maximum(u, NEXT * np.r_[0, u[:-1]]); need = u >= SURE; need[0] = False; u = u + FLOOR / hi
        if name in ("quest", "quest-g", "mix"):              # bound[t]: head, block -> highest possible score, before the softmax
            b = bound[t][:, :hi]; b = b - s_max[t][:, None]
            if name != "quest": b = b.max(0, keepdims=True)
            want -= 2 * hi / W                               # the summaries cost reads too
        if name == "quest":                                  # own blocks per head, budget: so many blocks per head that the union fills it
            lo, up = 1, hi
            order = np.argsort(-b[:, 1:], 1) + 1
            while lo < up:
                m = (lo + up + 1) // 2
                if len(np.unique(order[:, :m])) <= max(want, 1): lo = m
                else: up = m - 1
            gotg = np.zeros((g, hi), bool); np.put_along_axis(gotg, order[:, :lo], True, 1); gotg[:, 0] = True
            est = np.concatenate([(E * gotg[..., None]).reshape(g, old), tail], 1); est /= est.sum(1, keepdims=True)
            if t >= first_scored:
                f = np.repeat(gotg, W, 1); b_ = P[:, :old]; ned = b_ >= NEEDLE
                stats += [gotg.any(0).sum() * W + n - old + 2 * hi, n, b_.sum(), b_[f].sum(), ned.sum(), (ned & f).sum(), (np.linalg.norm(est - P, axis=1) / np.linalg.norm(P, axis=1)).sum(), g]
            continue
        if name == "quest-g": u = np.where(np.argsort(np.argsort(-np.r_[-1e9, b[0, 1:]])) < int(want), 1., 1e-12)
        if name == "mix": sure = np.argsort(np.argsort(-np.r_[-1e9, b[0, 1:]])) < int(want / 2); u = np.where(sure, 1e6, u)
        if name == "track" and SURE < 1: u = np.where(need, 1e6, u); want = max(want, need.sum() + 1)
        if name == "random": u = np.ones(hi)
        if name == "oracle": u = (E.sum(2) / e.sum(1, keepdims=True)).max(0); u = np.where(np.argsort(np.argsort(-np.r_[0, u[1:]])) < int(want), 1., 1e-12)
        pi = np.r_[1., probs(u[1:], want)]; got = np.r_[True, draw(rng, pi[1:])]
        w = np.where(got, 1 / np.maximum(pi, 1e-12) if name in ("random", "track", "mix") else 1., 0.)
        est = np.concatenate([(E * w[None, :, None]).reshape(g, old), tail], 1); Z = est.sum(1, keepdims=True); est /= Z
        mem[:, got] = np.maximum((E.sum(2) / Z)[:, got], KEEP * mem[:, got]); newest = tail.sum(1) / Z[:, 0]
        if t < first_scored: continue
        f = np.repeat(got, W); b = P[:, :old]; ned = b >= NEEDLE; top = b.max(1) >= NEEDLE
        stats += [got.sum() * W + n - old + (2 * hi if name in ("quest-g", "mix") else 0), n, b.sum(), b[:, f].sum(), ned.sum(), ned[:, f].sum(), (np.linalg.norm(est - P, axis=1) / np.linalg.norm(P, axis=1)).sum(), g]
def cut(S, first_scored, seed, stats, c=.001):
    rng = np.random.default_rng(seed)
    for s in S[first_scored:]:
        e = np.exp(s); P = e / e.sum(1, keepdims=True); est = np.where(P >= c, P, np.where(rng.random(P.shape) * c < P, c, 0)); est /= est.sum(1, keepdims=True); n = s.shape[1]
        stats += [n, n, 1, 1, 1, 1, (np.linalg.norm(est - P, axis=1) / np.linalg.norm(P, axis=1)).sum(), len(s)]
def analyse(path):
    z = np.load(path); Q, K = z["q"], z["k"]; first, prompt = int(z["first"]), int(z["prompt"]); res = {}
    for l in range(0, len(Q), EVERY):
        q, k = Q[l].astype(np.float32), K[l].astype(np.float32); G = len(q) // len(k); T = min(q.shape[1], prompt - first + STEPS); fs = prompt - 1 - first
        for v in range(len(k)):
            S = [scores(q[v * G:(v + 1) * G, t], k[v, :first + t + 1]) for t in range(T)]
            for c in (.001, .01, .05): cut(S, fs, l, res.setdefault(f"cut {c}|1|1", np.zeros(8)), c)
            top = [(q[v * G:(v + 1) * G, t] @ k[v, :first + t + 1].T).max(1) / 128 ** .5 for t in range(T)]
            for W in SIZES:
                nb = (first + T) // W; kb = k[v, :nb * W].reshape(nb, W, -1); mn, mx = kb.min(1), kb.max(1); qp, qm = np.maximum(q[v * G:(v + 1) * G, :T], 0), np.minimum(q[v * G:(v + 1) * G, :T], 0)
                bound = (top, [(qp[:, t] @ mx.T + qm[:, t] @ mn.T) / 128 ** .5 for t in range(T)])
                for sh in SHARES:
                    for name in eval(os.environ.get("ARMS", '("random", "track", "track-", "oracle", "quest", "quest-g", "mix")')): run(S, name, W, sh, fs, 100 * l + v, res.setdefault(f"{name}|{W}|{sh}", np.zeros(8)), bound)
    print(path, flush=True); return {a: v.tolist() for a, v in res.items()}
def report(files):
    m = {}
    for f in files:
        for a, v in json.load(open(f)).items(): m[a] = np.add(m.get(a, np.zeros(8)), v)
    print("| Method | Tokens per block | Read | Attention seen | Needles seen | Error |\n|---|---|---|---|---|---|")
    for a, v in m.items(): n, W, _ = a.split("|"); print(f"| {n} | {W} | {v[0] / v[1]:.1%} | {v[3] / v[2]:.1%} | {v[5] / v[4]:.1%} | {v[6] / v[7]:.3f} |")
def test():
    rng = np.random.default_rng(0); p = probs(rng.random(200) ** 4, 40); assert abs(p.sum() - 40) < 1e-6 and p.max() <= 1
    m = np.mean([draw(rng, p) for _ in range(20000)], 0); assert np.abs(m - p).max() < .02                        # draws follow the probabilities
    p = probs(rng.random(200) ** 4 + .05, 40); e = rng.random(200); est = [(e * draw(rng, p) / p).sum() for _ in range(20000)]; assert abs(np.mean(est) / e.sum() - 1) < .02   # unbiased
    k = rng.normal(size=(2030, 128)).astype(np.float32); at = [300 + 200 * h for h in range(6)]
    def S(jump): return [scores(np.stack([1.6 * k[(rng.integers(50, 1900) if jump else a + t)] for a in at]), k[:2000 + t]) for t in range(30)]
    r = lambda s, n, sh=.25: (lambda x: (run(s, n, 16, sh, 1, 0, x), x)[1])(np.zeros(8)); walk, jump = S(0), S(1)
    x = r(walk, "track", 1.); assert x[3] / x[2] > .9999 and x[6] / x[7] < 1e-5, x                                  # everything read: exact
    seen = lambda x: x[5] / x[4]; print("seen", [round(seen(r(s, m)), 2) for s in (walk, jump) for m in ("random", "track", "oracle")], "needle mass", [round(float(np.median(np.exp(s[5]).max(1) / np.exp(s[5]).sum(1))), 2) for s in (walk, jump)]); assert seen(r(walk, "track")) > .95 and seen(r(jump, "track")) < .5 and seen(r(walk, "random")) < .4 and seen(r(jump, "oracle")) == 1
    q = np.stack([[1.6 * k[a + t] for t in range(30)] for a in at]).astype(np.float32); s_ = [scores(q[:, t], k[:2000 + t]) for t in range(30)]
    kb = k[:2016].reshape(126, 16, -1); top = [(q[:, t] @ k[:2000 + t].T).max(1) / 128 ** .5 for t in range(30)]
    bd = [(np.maximum(q[:, t], 0) @ kb.max(1).T + np.minimum(q[:, t], 0) @ kb.min(1).T) / 128 ** .5 for t in range(30)]
    for t in range(30): assert all((bd[t][h, b] >= (kb[b] @ q[h, t]).max() / 128 ** .5 - 1e-4) for h in range(6) for b in (0, 20, 100))   # it is a bound
    for m in ("quest", "quest-g", "mix"): x = np.zeros(8); run(s_, m, 16, .4, 1, 0, x, (top, bd)); assert x[0] / x[1] <= .42 and x[5] / x[4] > .4, (m, x)      # random keys: the bound helps, but is loose
    assert r(walk, "track")[0] / r(walk, "track")[1] < .27; print("tests ok")
if __name__ == "__main__":
    if sys.argv[1] == "--test": test()
    elif sys.argv[1] == "--report": report(sys.argv[2:])
    else: json.dump(analyse(sys.argv[2]), open(sys.argv[1], "w"), default=float)
