"""Whole tokens on the card, the table from results/timing.txt: ms, range over two rounds. The normal attention runs first and last in every run; if
the two differ by more than 3% something else was on the card, and the run does not count."""
import collections, os, re
R = collections.defaultdict(list)
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/timing.txt")):
    m = re.match(r"(\w+) (\d+) round \d: exact ([\d.]+) b0.25 ([\d.]+) b0.125 ([\d.]+) exact ([\d.]+)", l)
    if not m: continue
    e, a, b, f = map(float, m.group(3, 4, 5, 6)); assert abs(e - f) < .03 * e, l
    R[m[1].upper(), int(m[2])].append((e, a, b, f))
g = lambda x: f"{min(x):.1f}" if round(min(x), 1) == round(max(x), 1) else f"{min(x):.1f}-{max(x):.1f}"
print("| Memory | Tokens before | Normal | Blocks, 25% | Blocks, 12.5% |\n|---|---|---|---|---|")
for (k, n), v in R.items():
    e = [x for r in v for x in (r[0], r[3])]; a, b = [r[1] for r in v], [r[2] for r in v]; m = sum(e) / len(e); f = lambda x: f"{g(x)} ({m * len(x) / sum(x):.2f}x)"
    print(f"| {k} | {n} | {g(e)} | {f(a)} | {f(b)} |")
