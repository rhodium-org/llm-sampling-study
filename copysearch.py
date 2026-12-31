"""Idea 1: stochastic search for text to copy. Locations = places in the context, micro-test = does one random recent
token (1..W back) match there? The model would verify the guess, so the output never changes. Reports accepted tokens per
model pass, against the usual exact suffix lookup. No early stop: a pass always yields 1 token plus the accepted guess."""
import json, sys, random; from chat import *
random.seed(0); tok = AutoTokenizer.from_pretrained(os.path.join(HERE, "model-it"))
def suffix(c, nmax=4):                                     # prompt lookup: longest exact suffix, most recent place
    for n in range(nmax, 0, -1):
        for p in range(len(c) - 1, n - 1, -1):
            if c[p - n:p] == c[-n:]: return p
WIN = 12
def sds(c, W=None, N=64, iters=40):
    W = W or WIN; M = len(c); cells = [random.randrange(1, M) for _ in range(N)]; tests = 0
    for _ in range(iters):
        act = []
        for p in cells: j = random.randint(1, W); tests += 1; act.append(p - j >= 0 and M - j >= 0 and c[p - j] == c[M - j])
        new = []
        for p, a in zip(cells, act):
            q = random.randrange(N); new.append(p if a else cells[q] if act[q] else random.randrange(1, M))
        cells = new; best = max(set(cells), key=cells.count)
        if cells.count(best) > N / 2: sds.tests += tests; return best
    sds.tests += tests
sds.tests = 0
def run(find, K=8):
    passes = toks = 0
    for ids, k in S:
        t = ids[0].tolist(); i = k
        while i < len(t):
            p = find(t[:i]); a = 0
            if p is not None:
                while a < K and i + a + 1 < len(t) and p + a < i and t[p + a] == t[i + a]: a += 1
            i += a + 1; passes += 1
        toks += len(t) - k
    return toks / passes
for name, pr, rp in (("ordinary questions", "prompts.json", "rep_full.json"), ("edit or reuse given text", "prompts_copy.json", "rep_copy.json")):
    if not os.path.exists(rp): continue
    S = reply_ids(tok, pr, rp); sds.tests = 0
    row = [f"exact lookup {run(suffix):.2f}"]
    for WIN in (2, 3, 5, 12): row.append(f"search window {WIN}: {run(sds):.2f}")
    print(name, "| tokens per pass:", ", ".join(row), flush=True)
