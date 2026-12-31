"""Whole tokens on the processor, the table from attn/time_blocks.*: ms, range over the rounds. Writes attn/time_blocks.md"""
import collections, glob
R = collections.defaultdict(list); V = ("main", "shared", "b1", "b0.25", "b0.125", "cut")
for f in glob.glob("attn/time_blocks.[A-Z]"):
    for l in open(f): k, n, v, m = l.split(); R[k, int(n), v].append(float(m))
g = lambda x: "-" if not x else f"{min(x):.0f}" if round(min(x)) == round(max(x)) else f"{min(x):.0f}-{max(x):.0f}"
t = "| Memory | Tokens before | Main project | Shared reads | Blocks, all | Blocks, 25% | Blocks, 12.5% | 0.1% cut, sampled |\n|" + "---|" * 8 + "\n"
for k, n in sorted({(k, n) for k, n, _ in R}): t += f"| {k.upper()} | {n} | " + " | ".join(g(R.get((k, n, v))) for v in V) + " |\n"
open("attn/time_blocks.md", "w").write(t); print(t)
