"""Do the newest words of a chat lead to the blocks that its answer needs? While the normal reply is written, K blocks of 32 tokens are chosen by the words of
the newest WINDOW tokens: every word adds (how often it is there) x log(blocks / blocks that hold it)^P to all blocks that hold it. Measured: the share of the
tokens of the sentences that the answer needs which lie in these blocks, every 4 tokens of the reply. Texts that were used to find the rule only: text 0 of
60000 and of 120000 tokens, and the eight chats with hidden notes (longe). usage: words.py FOLDER_OF_mklong120 [t120_0,t60_0,longe]"""
import json, math, os, re, sys; import numpy as np; from transformers import AutoTokenizer
W = 32; tok = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER", "Qwen/Qwen2.5-7B-Instruct-1M")); D = sys.argv[1]; sets = (sys.argv[2] if len(sys.argv) > 2 else "t120_0,t60_0,longe").split(",")
def pieces(ids): return [tok.convert_tokens_to_string([t]) for t in tok.convert_ids_to_tokens(ids)]
def load():
    meta = json.load(open("long120.json")); R = {}
    for l in open("long/replies.txt"):
        m = re.match(r"(t\d+) (\d) all exact (\d+) .*\|(.*)", l)
        if m: R[f"{m[1]}_{m[2]}", int(m[3])] = [int(x) for x in m[4].split()]
    for l in open("reading/replies.txt"):
        m = re.match(r"longe all exact (\d+) .*\|(.*)", l)
        if m: R["longe", int(m[1])] = [int(x) for x in m[2].split()]
    for s in sets:
        if s == "longe": items, lines = json.load(open("longe.json")), open("longe.txt").read().split("\n")
        else: items, lines = [m for m in meta if m["text"] == s], open(f"{D}/{s}.txt").read().split("\n")
        for i, m in enumerate(items):
            if m.get("kind", "notes") not in ("notes", "thing", "start"): continue
            ids = [int(x) for x in lines[i].split()[1:]]; yield s, m.get("kind", "notes"), ids, m["fact"].split(" / ") if m.get("kind") != "start" else [m["fact"]], R[s, i]
def need(ids, facts):                                       # the tokens of the sentences
    p = pieces(ids); at = np.cumsum([0] + [len(x) for x in p]); text = "".join(p); out = []
    for f in facts: a = text.find(f); assert a >= 0, f; out.append((int(np.searchsorted(at, a, "right")) - 1, int(np.searchsorted(at, a + len(f), "left"))))
    return out
def choose(where, ids, n_old, window, K, P, half, tf):
    new = ids[-window:]; w = {}
    for j, t in enumerate(reversed(new)): w[t] = w.get(t, 0) + .5 ** (j / half) if tf else 1
    score = np.zeros(n_old + 64)
    for t, c in w.items():
        b = where.get(t)
        if b is None: continue
        b = b[b < n_old]
        if len(b) and len(b) * 4 <= n_old: score[b] += c * math.log(n_old / len(b)) ** P
    top = np.argsort(-score[:n_old], kind="stable")[:K]; return set(top[score[top] > 0].tolist())
if __name__ == "__main__":
    data = []
    for s, kind, ids, facts, reply in load():
        where = {}
        for b in range(len(ids) // W + 1):
            for t in set(ids[b * W:(b + 1) * W]): where.setdefault(t, []).append(b)
        data.append((s, kind, ids, {t: np.array(b) for t, b in where.items()}, need(ids, facts), reply)); print(s, kind, len(ids), "tokens, the answer needs", sum(b - a for a, b in data[-1][4]), "of them, reply", len(reply), file=sys.stderr)
    base = dict(window=128, K=32, P=4, half=1e9, tf=True); T = [("128 newest words, counted, power 4, K = 32", {}), ("as for reading: every word once", dict(tf=False))] + [(f"window {w}", dict(window=w)) for w in (64, 96, 192, 256, 512)]
    T += [(f"power {p}", dict(P=p)) for p in (2, 3, 5, 6)] + [(f"K = {k}", dict(K=k)) for k in (4, 8, 16, 24, 48, 64)] + [("half-life 64, window 256", dict(window=256, half=64))]
    cols = sorted({(d[0], d[1]) for d in data}); print("share of the needed tokens that lie in the chosen blocks; with the block after each one\n| rule | " + " | ".join(f"{s} {k}" for s, k in cols) + " | mean |\n|---|" + "---|" * (len(cols) + 1))
    for name, x in T:
        r = {c: [] for c in cols}; a = {**base, **x}
        for s, kind, ids, where, spans, reply in data:
            for j in range(0, len(reply), 4):
                now = ids + reply[:j]; n_old = (len(now) - 32) // W; c = choose(where, now, n_old, **a); c2 = c | {b + 1 for b in c}
                hit = [sum((i // W) in c for i in range(p, q)) / (q - p) for p, q in spans]; hit2 = [sum((i // W) in c2 for i in range(p, q)) / (q - p) for p, q in spans]; r[s, kind].append((np.mean(hit), np.mean(hit2)))
        m = {c: np.mean(r[c], 0) for c in cols}; print(f"| {name} | " + " | ".join(f"{m[c][0]:.2f} ({m[c][1]:.2f})" for c in cols) + f" | {np.mean([m[c][0] for c in cols]):.2f} ({np.mean([m[c][1] for c in cols]):.2f}) |", flush=True)
