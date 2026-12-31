"""Tables from what processor.sh printed. usage: report_processor.py results/processor_laptop.txt"""
import re, sys
T, B, read, size = {}, {}, None, 16
for l in open(sys.argv[1]):
    w = l.split()
    if l.startswith("at "): T.setdefault((int(w[3]), w[1]), []).append(float(w[5]))
    elif l.startswith("batch "): B.setdefault((int(w[3]), w[1]), []).append(float(w[5])); size = int(w[6])
    elif l.startswith("read "): read = (int(w[2]), float(w[3]), l.split("|")[1].split())
    elif len(w) > 5 and w[0] in ("original", "normal", "b0.25", "b0.125", "shared+far1024") and w[1].isdigit(): T.setdefault((int(w[2]) - 1, w[0]), []).append(float(w[3]))
mid = lambda x: sorted(x)[len(x) // 2]
span = lambda x, d=0: f"{mid(x):.{d}f} ({min(x):.{d}f}-{max(x):.{d}f})"
at = sorted({n for n, _ in T})
print("One token of a reply, ms, everything included: median of the rounds (smallest - largest)\n\n| Tokens before | Loops of the original | Shared reads, same bits | Blocks, 25% | Blocks, 12.5% |\n|---|---|---|---|---|")
for n in at:
    o = mid(T[n, "original"]); row = [f"| {n} | {span(T[n, 'original'])}"]
    row += [f"{span(T[n, v])}, {o / mid(T[n, v]):.1f}x" if (n, v) in T else "-" for v in ("normal", "b0.25", "b0.125")]; print(" | ".join(row) + " |")
print(f"\nReading: ms for a batch of {size} tokens, and tokens per second\n\n| Tokens before | Loops of the original | Shared reads, same bits | With 1024 far tokens |\n|---|---|---|---|")
at = sorted({n for n, _ in B})
for n in at: print(f"| {n} | " + " | ".join(f"{span(B[n, v])}, {1e3 * size / mid(B[n, v]):.1f}/s" if (n, v) in B else "-" for v in ("original", "normal", "shared+far1024")) + " |")
def total(v):                                                  # the cost of a batch between two measured lengths lies on a line
    x = [(0, mid(B[at[0], v]))] + [(n, mid(B[n, v])) for n in at]; return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(x, x[1:])) / size / 1e3
if len(at) > 1:
    t = {v: total(v) for v in ("original", "normal", "shared+far1024")}; print(f"\nReading {at[-1]} tokens, from these: " + ", ".join(f"{n} {t[v] / 60:.0f} min" for n, v in (("original", "original"), ("shared reads", "normal"), ("1024 far tokens", "shared+far1024"))))
if read: print(f"\nRead completely with 1024 far tokens: {read[0]} tokens in {read[1] / 60:.0f} min, tokens per second in each fifth: {' '.join(read[2])}")
