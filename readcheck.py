"""First look at replies after reading in different ways: which of the needed facts are in the reply, by plain search. usage: readcheck.py log set..."""
import collections, json, re, sys; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model-15"); R, T = {}, collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m = re.match(r"(\w+) (\w+) exact (\d+) (\d+) [\d.]+ \d+ (\d+) \|(.*)", l); t = re.match(r"(\w+) (\w+) read (\d+) tokens in ([\d.]+) s", l)
    if m: R[m[1], m[2], int(m[3])] = [int(x) for x in m[6].split()]
    if t: T[t[1], t[2]][int(t[3])] = float(t[4])
low = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower())
for s in sys.argv[2:]:
    M = json.load(open(s + ".json")); ways = [w for w in ("all", "batch", "far0", "far1024", "far4096") if (s, w, 0) in R]; print(f"\n{s}: " + ", ".join(f"{w} read {sum(T[s, w].values()):.0f} s" for w in ways))
    tot = collections.Counter(); same = collections.Counter(); n = 0
    for i, m in enumerate(M):
        if not all((s, w, i) in R for w in ways): continue
        row = []; n += len(m["need"])
        for w in ways: x = low(tok.decode(R[s, w, i])); k = [all(p in x for p in low(f).split() if p not in ("the", "and", "a", "in", "on", "next", "to")) for f in m["need"]]; tot[w] += sum(k); same[w] += R[s, w, i] == R[s, "all", i]; row.append("".join("x" if a else "-" for a in k))
        print(f"  {i} {m['tokens']:6d} tokens  " + "  ".join(f"{w} {r}" for w, r in zip(ways, row)))
    print("  found of", n, dict(tot), " same reply as all:", dict(same))
