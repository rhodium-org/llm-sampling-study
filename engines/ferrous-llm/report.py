"""Tables from what timing.sh printed. usage: report.py results/timing_rtx2060.txt"""
import re, sys
NAME = {"normal": "Original", "shared": "Shared reads", "b1": "Blocks, all", "b0.25": "Blocks, 25%", "b0.125": "Blocks, 12.5%"}
part, T, A, R, base, B = "", {}, {}, [], {}, {}
for l in open(sys.argv[1]):
    w = l.split()
    if l.startswith("# "): part = l[2:].strip()
    elif not w: continue
    elif w[0] == "at": (base if "original engine" in part else T).setdefault((int(w[3]) + 1, w[1]), []).append(float(w[5]))
    elif w[0] == "batch": B.setdefault((int(w[3]), w[1]), []).append(float(w[5])); size = int(w[6])
    elif w[0] in NAME and len(w) >= 6: (base if "original engine" in part else T).setdefault((int(w[2]), w[0]), []).append(float(w[3]))
    elif w[0] == "read" and "|" in l: R.append(("original engine" if "original engine" in part else w[4], int(w[2]), float(w[3]), l.split("|")[1].strip()))
    elif "tokens before," in l: m = re.match(r"\s*(\d+) tokens before,\s+(\d+) at once\s+(.+?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+)", l); A[int(m[1]), int(m[2]), m[3]] = float(m[4])
span = lambda x: f"{min(x):.1f}" if f"{min(x):.1f}" == f"{max(x):.1f}" else f"{min(x):.1f}-{max(x):.1f}"
ways = [w for w in NAME if any(k[1] == w for k in T)]
print("Whole tokens, ms, everything included; median of each round, smallest and largest of the rounds\n\n| Tokens before | Original program | " + " | ".join(NAME[w] for w in ways) + " |\n|" + "---|" * (len(ways) + 2))
for n in sorted({k[0] for k in T}):
    s = min(T.get((n, "shared"), [0])); row = [f"| {n - 1} | " + (span(base[n, "normal"]) if (n, "normal") in base else "-")]
    for w in ways:
        x = T.get((n, w)); g = "" if not x or w in ("normal", "shared") else f" ({s / min(x):.2f}x)"; row.append(span(x) + g if x else "-")
    print(" | ".join(row) + " |")
print("\n(x) = times as fast as shared reads, the best exact method.\n\nThe attention alone, all 28 layers, ms (median)\n")
for b in sorted({k[1] for k in A}):
    names = list(dict.fromkeys(k[2] for k in A if k[1] == b)); print(f"| Tokens before, {b} at once | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 1))
    for n in sorted({k[0] for k in A if k[1] == b}): print(f"| {n} | " + " | ".join(f"{A[n, b, m]:.2f}" if (n, b, m) in A else "-" for m in names) + " |")
    print()
if B:
    names = {"normal": "Original", "shared": "Shared reads", "shared+far1024": "With 1024 far tokens"}; print(f"A batch of {size} tokens of a prompt, whole, ms\n\n| Tokens before | " + " | ".join(names.values()) + " |\n|" + "---|" * 4)
    for n in sorted({k[0] for k in B}): print(f"| {n} | " + " | ".join(span(B[n, v]) if (n, v) in B else "-" for v in names) + " |")
    print()
print("Reading a chat from its first to its last token\n\n| Way | Tokens | Seconds | Tokens per second in each fifth |\n|---|---|---|---|")
for r in R: print(f"| {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]} |")
