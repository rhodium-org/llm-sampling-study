"""Table from what shapes.sh printed: the attention alone, original beside shared reads, ms (median). usage: report_shapes.py results/shapes_rtx2060.txt"""
import re, sys
T, shape, name = {}, {}, ""
for l in open(sys.argv[1]):
    if l.startswith("# "): name = l[2:].strip()
    elif m := re.search(r"(\d+) query heads on (\d+) key heads, (\d+) values", l): shape[name] = f"{m[1]} on {m[2]}, {m[3]}"
    elif m := re.match(r"\s*(\d+) tokens before,\s+(\d+) at once\s+(\w+)\s+([\d.]+)", l): T[name, int(m[2]), int(m[1]), m[3]] = float(m[4])
for batch in sorted({k[1] for k in T}):
    lengths = sorted({k[2] for k in T if k[1] == batch})
    print(f"\n{batch} token{'s' * (batch > 1)} at once: original, shared reads, and how many times as fast\n\n| Model | Query heads on key heads, values | " + " | ".join(map(str, lengths)) + " |\n|" + "---|" * (len(lengths) + 2))
    for n in shape:
        cells = [(T[n, batch, x, "original"], T[n, batch, x, "shared"]) for x in lengths]
        print(f"| {n} | {shape[n]} | " + " | ".join(f"{o:.3g}, {s:.3g}, {o / s:.2f}x" for o, s in cells) + " |")
worst = min((T[n, b, x, "original"] / o, n, b, x) for (n, b, x, w), o in T.items() if w == "shared"); print("\nsmallest: %.2fx, %s, %d at once, %d tokens before" % worst)
