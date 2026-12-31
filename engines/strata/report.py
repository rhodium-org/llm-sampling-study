"""What a step of a reply and the reading of a prompt cost at every chat length, and what each method could win.

A step is one pass of the model. It gives one token and those of the drafted tokens that turn out right, so a reply of
W tokens with A accepted drafts took W - A steps. Every reply gives one equation for its ms per step:

    base    a step, whatever the chat
    once    ms once per reply, divided by its steps
    draft   for each drafted token per step
    read    reading the chosen tokens, full from 2051 tokens on (a layer that looks back reads no more)
    begin   the search exists only in chats of more than 2051 tokens; what it costs whatever the length
    grow    what the search costs more in a longer chat, a slope for every 20000 tokens, and one for drafted tokens
    fetch   for each MiB that came from main memory

Least squares, without the replies that lie far off (something else ran, or two requests at once). No cost may be negative,
but for "once": short replies are faster per step than long ones, for a reason the log does not tell. The ranges come from
drawing 40 stretches of the log again and again (bootstrap), 95%; they do not say whether this is the right equation.

A drafted token goes through the model too, and reads and searches for itself. The log cannot tell that from the rest of what
a drafted token costs. So everything is said twice: as if drafted tokens cost nothing for it, and as if they cost as much
as the first token of a step (but never more than a drafted token costs in all).

usage: report.py ROWS.json [START]      START: the start of the engine to look at closely (the one with most requests)
"""
import collections
import json
import random
import sys

MOST = 2051                 # tokens a layer reads at most: 2048 chosen ones and an unfinished block of 4
LAYERS, BLOCK = 10, 4       # layers that look back; tokens in a block
KNOTS = (2.051, 20, 40, 60, 80, 100, 140)                       # thousand tokens
BASE, ONCE, DRAFT, READ, BEGIN, GROW = 0, 1, 2, 3, 4, 5         # where the terms stand; GROW is the first of the slopes
GROW_DRAFT = GROW + len(KNOTS) - 1
FETCH = GROW_DRAFT + 1
SHORTEST = 20               # tokens a reply must have to be timed


def solve(a, b):
    """Gauss with pivots; a is changed."""
    n = len(b)
    m = [row[:] + [v] for row, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(m[k][i]))
        if abs(m[p][i]) < 1e-12:
            raise ValueError("the replies do not tell the terms apart")
        m[i], m[p] = m[p], m[i]
        for k in range(n):
            if k != i:
                f = m[k][i] / m[i][i]
                m[k] = [x - f * y for x, y in zip(m[k], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def costs(a, b, free):
    """Like solve, but what would come out negative is left out as 0, the most negative first; terms in free may be negative."""
    use = list(range(len(b)))
    while True:
        c = solve([[a[i][j] for j in use] for i in use], [b[i] for i in use])
        below = [(v, i) for v, i in zip(c, use) if v < 0 and i not in free]
        if not below:
            return [dict(zip(use, c)).get(i, 0.0) for i in range(len(b))]
        use.remove(min(below)[1])


def sums(xs, ys):
    k = range(len(xs[0]))
    a = [[0.0] * len(k) for _ in k]
    for i in k:
        for j in range(i, len(k)):
            a[i][j] = a[j][i] = sum(x[i] * x[j] for x in xs)
    return a, [sum(x[i] * y for x, y in zip(xs, ys)) for i in k]


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


Fit = collections.namedtuple("Fit", "c draws scatter kept")


def fit(xs, ys, free=None, seed=1, stretches=40, draws=400):
    """Coefficients, coefficients of drawn logs, the usual distance of a reply from the fit, and how many replies were kept.
    free: the terms that may be negative, all if not given."""
    kept, free = range(len(ys)), set(range(len(xs[0]))) if free is None else free
    for _ in range(6):
        c = costs(*sums([xs[i] for i in kept], [ys[i] for i in kept]), free)
        off = [abs(y - sum(a * b for a, b in zip(c, x))) for x, y in zip(xs, ys)]
        scatter = 1.4826 * median(off)
        now = [i for i, o in enumerate(off) if o <= 4 * scatter + 1e-9]
        if now == list(kept):
            break
        kept = now
    c = costs(*sums([xs[i] for i in kept], [ys[i] for i in kept]), free)
    size = max(1, len(kept) // stretches)
    parts = [sums([xs[i] for i in part], [ys[i] for i in part]) for s in range(0, len(kept), size) if (part := kept[s:s + size])]
    rnd, drawn, k = random.Random(seed), [], range(len(c))
    for _ in range(draws):
        a, b = [[0.0] * len(c) for _ in k], [0.0] * len(c)
        for _ in parts:
            pa, pb = rnd.choice(parts)
            for i in k:
                b[i] += pb[i]
                for j in k:
                    a[i][j] += pa[i][j]
        try:
            drawn.append(costs(a, b, free))
        except ValueError:
            pass
    return Fit(c, drawn, scatter, len(kept))


def ends(f, value):
    """95% range of value(coefficients) over the drawn logs."""
    v = sorted(value(d) for d in f.draws)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v))]


def terms(prompt, written, steps, drafts, mib):
    """The equation of a reply, for the average of its tokens."""
    a, b = prompt, prompt + max(1, written)
    mean = lambda f: f(b) - f(a)                                                # of an integral, over the reply
    under = lambda n: (min(n, MOST) ** 2 / 2 + max(0, n - MOST) * MOST) / MOST  # integral of min(n, MOST) / MOST
    seg = [(lambda n, lo=lo * 1000, hi=hi * 1000: max(0.0, min(n, hi) - lo) ** 2 / 2 + max(0.0, n - hi) * (hi - lo))
           for lo, hi in zip(KNOTS, KNOTS[1:])]                                 # integral of the part of n between lo and hi
    chat = (a + b) / 2
    return (1.0, 1.0 / steps, drafts, mean(under) / (b - a), (b - max(a, MOST)) / (b - a) if b > MOST else 0.0,
            *(mean(s) / (b - a) / 1e5 for s in seg), drafts * chat / 1e5, mib)


def replies(rows, start, shortest=SHORTEST):
    """(terms, ms per step, reply) for every reply that is long enough to be timed."""
    out = []
    for r in rows:
        steps = r["written"] - r["accepted"]
        if r["start"] == start and "mib" in r and r["write_ms"] and r["written"] >= shortest and steps > 0:
            out.append((terms(r["prompt"], r["written"], steps, r["drafted"] / steps, r["mib"] / steps), r["write_ms"] / steps, r))
    return out


def table(head, lines):
    wide = [max(len(str(x[i])) for x in [head] + lines) for i in range(len(head))]
    for x in [head] + lines:
        print("  ".join(str(v).rjust(w) if i else str(v).ljust(w) for i, (v, w) in enumerate(zip(x, wide))))
    print()


def chat_of(r):
    return r["prompt"] + r["written"] / 2


# ---- parts of a step, from the coefficients c and the mean equation x of some replies; all: drafted tokens at most

def drafted(c, x, term):
    """What drafted tokens may cost for reading (READ) or for the fixed part of the search (BEGIN), at most."""
    read = min(c[READ], c[DRAFT])
    return x[DRAFT] * (read * x[READ] if term == READ else min(c[BEGIN], c[DRAFT] - read) * x[BEGIN])


def reading(c, x, every=False):
    return c[READ] * x[READ] + (drafted(c, x, READ) if every else 0.0)


def beginning(c, x, every=False):
    return c[BEGIN] * x[BEGIN] + (drafted(c, x, BEGIN) if every else 0.0)


def growing(c, x):
    return sum(c[i] * x[i] for i in range(GROW, GROW_DRAFT + 1))


def fetching(c, x):
    return c[FETCH] * x[FETCH]


def looking_back(c, x, every=False):
    return reading(c, x, every) + beginning(c, x, every) + growing(c, x) + fetching(c, x)


def step(c, x):
    return sum(a * b for a, b in zip(c, x))


METHODS = (("a quarter of the chosen tokens is read", lambda c, x, e: 0.75 * reading(c, x, e)),
           ("a quarter of the chat is searched", lambda c, x, e: 0.75 * growing(c, x)),
           ("no search, chance alone chooses", lambda c, x, e: beginning(c, x, e) + growing(c, x)),
           ("nothing is fetched from main memory", lambda c, x, e: fetching(c, x)),
           ("the first, the third and the fourth", lambda c, x, e: 0.75 * reading(c, x, e) + beginning(c, x, e) + growing(c, x) + fetching(c, x)))


def mean_terms(got, low, high):
    here = [g[0] for g in got if low * 1000 <= chat_of(g[2]) < high * 1000]
    return (len(here), [sum(x[i] for x in here) / len(here) for i in range(len(here[0]))]) if len(here) >= 5 else (0, None)


def span(f, x, value, unit=1.0):
    """Best estimate without and with the drafted tokens, and the 95% range around both."""
    lo, hi = ends(f, lambda c: value(c, x, False))[0], ends(f, lambda c: value(c, x, True))[1]
    return "%.2f to %.2f (%.2f to %.2f)" % (value(f.c, x, False) * unit, value(f.c, x, True) * unit, lo * unit, hi * unit)


def percent(f, x, value):
    lo, hi = ends(f, lambda c: value(c, x, False) / step(c, x))[0], ends(f, lambda c: value(c, x, True) / step(c, x))[1]
    a, b = value(f.c, x, False) / step(f.c, x), value(f.c, x, True) / step(f.c, x)
    return "%.0f to %.0f%% (%.0f to %.0f%%)" % (100 * a, 100 * b, 100 * lo, 100 * hi)


# ---- what is printed

def show_starts(rows):
    print("STARTS OF THE ENGINE with 100 replies or more of at least 100 tokens. One token written: a request that joined others.\n")
    lines = []
    for s in sorted({r["start"] for r in rows}):
        mine = [r for r in rows if r["start"] == s]
        long = [r for r in mine if r["written"] >= 100 and r["write_ms"]]
        if len(long) >= 100:
            steps = sum(r["written"] - r["accepted"] for r in long)
            lines.append((s, mine[0]["version"], len(long), sum(r["written"] == 1 for r in mine),
                          "%.1f" % median([r["write_ms"] / (r["written"] - r["accepted"]) for r in long]),
                          "%.0f" % median([1000 * r["written"] / r["write_ms"] for r in long]),
                          "%.2f" % (sum(r["written"] for r in long) / steps), "%.2f" % (sum(r["drafted"] for r in long) / steps)))
    table(("start", "version", "replies", "one token", "ms per step", "tokens per s", "tokens per step", "drafted per step"), lines)


def show_read(rows, start):
    print("HOW MUCH A TOKEN READS, start %d: tokens per layer that looks back, for every token that went through the model.\n"
          "The end of a prompt goes through steps like these too and is counted, so it is a little above the most that is possible, 2051.\n" % start)
    lines = []
    for low in (5, 20, 40, 60, 80, 100, 120):
        here = [r for r in rows if r["start"] == start and r["written"] >= 100 and "looked" in r and low * 1000 <= r["prompt"] < (low + 10) * 1000]
        if len(here) >= 10:
            read = median([BLOCK * r["looked"] / LAYERS / (r["written"] - r["accepted"] + r["drafted"]) for r in here])
            share = 100 * sum(r["mib"] for r in here) * 1048576 / 4224 / sum(r["looked"] for r in here)
            lines.append(("%d to %d thousand" % (low, low + 10), len(here), "%.0f" % read,
                          "%.1f%%" % (100 * read / median([r["prompt"] for r in here])), "%.1f%%" % share))
    table(("tokens in the chat", "replies", "tokens read", "of the chat", "from main memory"), lines)


def show_step(got, f, start):
    short = sum(chat_of(g[2]) < MOST for g in got)
    print("A STEP OF A REPLY, start %d: %d replies of %d tokens or more, %d kept, %d in chats below %d tokens; usual distance %.2f ms\n"
          % (start, len(got), SHORTEST, f.kept, short, MOST, f.scatter))
    names = {BASE: "a step, whatever the chat", ONCE: "once per reply", DRAFT: "each drafted token", READ: "reading the chosen tokens",
             BEGIN: "the search, whatever the length", GROW_DRAFT: "growth for a drafted token, per 100000 tokens", FETCH: "fetching, per MiB"}
    for i, (lo, hi) in enumerate(zip(KNOTS, KNOTS[1:])):
        names[GROW + i] = "growth from %.0f to %.0f thousand, per 100000 tokens" % (lo, hi)
    table(("ms", "", "95% range"), [(names[i], "%.2f" % f.c[i], "%.2f to %.2f" % ends(f, lambda c, i=i: c[i])) for i in sorted(names)])


def show_lengths(got, f, start):
    print("WHERE THE TIME OF A STEP GOES, start %d, ms, by chat length, at the drafts and fetches these replies had.\n"
          "Two numbers: drafted tokens cost nothing for it, or as much as the first token of a step.\n" % start)
    lines = []
    for low, high in ((8, 12), (28, 32), (55, 65), (95, 105), (115, 125)):
        n, x = mean_terms(got, low, high)
        if n:
            two = lambda part: "%.2f to %.2f" % (part(f.c, x, False), part(f.c, x, True))
            lines.append(("%d to %d thousand" % (low, high), n, "%.2f" % step(f.c, x), two(reading), two(beginning), "%.2f" % growing(f.c, x),
                          "%.2f" % fetching(f.c, x), "%.0f to %.0f%%" % tuple(100 * looking_back(f.c, x, e) / step(f.c, x) for e in (False, True))))
    table(("tokens in the chat", "replies", "step", "reading", "search, fixed", "search, growing", "fetching", "all of it"), lines)


def show_wins(fits, low, high):
    print("WHAT EACH METHOD COULD WIN, before its own cost, as a share of a step at %d000 to %d000 tokens. Best estimate without and\n"
          "with what drafted tokens may cost for it, in brackets the 95%% range around both.\n" % (low, high))
    lines = []
    at = {s: mean_terms(got, low, high)[1] for s, (got, _) in fits.items()}
    for name, value in METHODS + (("all of looking back that the log shows", looking_back),):
        lines.append([name] + [percent(f, at[s], value) for s, (_, f) in fits.items() if at[s]])
    table(["method"] + ["start %d" % s for s in fits if at[s]], lines)
    print("The same in ms per step\n")
    lines = []
    for name, value in METHODS + (("all of looking back that the log shows", looking_back),):
        lines.append([name] + [span(f, at[s], value) for s, (_, f) in fits.items() if at[s]])
    table(["method"] + ["start %d" % s for s in fits if at[s]], lines)


def show_far(f, start):
    x = terms(100000, 1, 10 ** 6, 0.8, 1.2)
    now, more = step(f.c, x), 4 * (f.c[GROW_DRAFT - 1] + 0.8 * f.c[GROW_DRAFT])
    print("A CHAT OF 500000 TOKENS, start %d: if the search goes on growing as from 100000 to 128000 tokens and nothing more is fetched,\n"
          "a step takes %.1f ms, and the search %.1f of them (%.0f%%).\n"
          % (start, now + more, growing(f.c, x) + beginning(f.c, x) + more, 100 * (growing(f.c, x) + beginning(f.c, x) + more) / (now + more)))


def show_plain(rows, start):
    print("NO FIT AT ALL, start %d: median ms per step (replies), among replies with nearly the same number of drafted tokens per step.\n"
          "Replies of 20 to 99 tokens stand by themselves, because most replies in short chats are short.\n" % start)
    got, lines = replies(rows, start), []
    for a, b in ((0, 2), (2, 8), (8, 20), (20, 32), (45, 55), (70, 80), (95, 105), (115, 130)):
        line = ["%d to %d thousand" % (a, b)]
        for lo, hi, short in ((.2, .4, True), (.2, .4, False), (.4, .6, False), (.6, .8, False)):
            v = [g[1] for g in got if a * 1000 <= chat_of(g[2]) < b * 1000 and lo <= g[0][DRAFT] < hi and (g[2]["written"] < 100) == short]
            line.append("%.2f (%d)" % (median(v), len(v)) if len(v) >= 5 else ".")
        lines.append(line)
    table(["tokens in the chat", "short, 0.2 to 0.4 drafted", "0.2 to 0.4 drafted", "0.4 to 0.6 drafted", "0.6 to 0.8 drafted"], lines)


def show_bands(got, f, start):
    print("SAME LENGTH, DIFFERENT FETCHES, start %d: median ms per step without the drafts (replies). No fit but for the drafts.\n" % start)
    edges, lengths = (0, .1, .4, 1, 2, 6), (4, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120)
    rest = [(chat_of(r), x[FETCH], y - f.c[DRAFT] * x[DRAFT] - f.c[GROW_DRAFT] * x[GROW_DRAFT] - f.c[ONCE] * x[ONCE]) for x, y, r in got]
    lines = []
    for a, b in zip(lengths, lengths[1:]):
        line = ["%d to %d thousand" % (a, b)]
        for lo, hi in zip(edges, edges[1:]):
            v = [t for n, mib, t in rest if a * 1000 <= n < b * 1000 and lo <= mib < hi]
            line.append("%.2f (%d)" % (median(v), len(v)) if len(v) >= 12 else ".")
        lines.append(line)
    table(["tokens in the chat"] + ["%g to %g MiB" % e for e in zip(edges, edges[1:])], lines)


def conversations(mine):
    """Requests of one start in the order of the log, grouped: a request goes on where an earlier one ended when it reuses
    nearly all of that one's prompt and reply (a client may leave out the thinking of the last reply)."""
    ends_at, groups = {}, collections.defaultdict(list)
    for r in mine:
        near = [(abs(end - r["reused"]), end) for end in ends_at if r["reused"] >= 2000 and -2 <= end - r["reused"] <= 6000]
        name = ends_at.pop(min(near)[1]) if near else len(groups)
        ends_at[r["prompt"] + r["written"]] = name
        if len(ends_at) > 12:
            ends_at.pop(next(iter(ends_at)))
        groups[name].append(r)
    return groups.values()


def show_within(rows):
    print("GROWTH INSIDE SINGLE CONVERSATIONS: every conversation compared with itself only, so that different kinds of chats\n"
          "at different lengths cannot look like growth. At least 5 replies of 100 tokens over 10000 tokens or more.\n")
    lines = []
    for s in sorted({r["start"] for r in rows}):
        xs, ys, used = [], [], 0
        for talk in conversations([r for r in rows if r["start"] == s]):
            got = [(g[0][DRAFT], chat_of(g[2]) / 1e5, g[0][FETCH], g[1]) for g in replies(talk, s, 100) if g[2]["prompt"] >= MOST]
            if len(got) < 5 or max(g[1] for g in got) - min(g[1] for g in got) < 0.1:
                continue
            used += 1
            middle = [median([g[i] for g in got]) for i in range(4)]
            for g in got:
                xs.append([g[i] - middle[i] for i in range(3)] + [1.0])
                ys.append(g[3] - middle[3])
        if len(ys) >= 100:
            f = fit(xs, ys)
            lines.append((s, next(r["version"] for r in rows if r["start"] == s), used, len(ys), "%.2f" % f.c[1], "%.2f to %.2f" % ends(f, lambda c: c[1]),
                          "%.2f" % f.c[2], "%.2f" % f.c[0], "%.2f" % f.scatter))
    table(("start", "version", "conversations", "replies", "growth, ms per 100000 tokens", "95% range", "fetch, ms per MiB", "ms per draft", "usual distance"), lines)


def show_reading(rows, start):
    mine = [r for r in rows if r["start"] == start and r["read_ms"]]
    edges = (0, 10, 20, 33, 50, 70, 90, 131)
    long = [r for r in mine if r["read"] >= 8000]
    if len(long) < 50:
        return
    xs, ys = [], []
    for r in long:                      # divided by its time, so that a long text does not outweigh the others
        a, b = r["reused"] / 1000, (r["reused"] + r["read"]) / 1000
        xs.append([v / r["read_ms"] for v in [1.0] + [max(0.0, min(b, hi) - max(a, lo)) for lo, hi in zip(edges, edges[1:])]])
        ys.append(1.0)
    f = fit(xs, ys)
    c = f.c
    if f.scatter > 0.1:
        print("READING A PROMPT, start %d: %d prompts, but their times are %.0f%% apart from any even rule, so they say nothing here.\n"
              "The engine answers other requests between the parts of a long prompt.\n" % (start, len(long), 100 * f.scatter))
        return
    print("READING A PROMPT, start %d: %d prompts with 8000 new tokens or more, %d kept; usual distance %.1f%%\n" % (start, len(long), f.kept, 100 * f.scatter))
    table(("place in the text", "ms per 1000 tokens", "95% range", "tokens per s"),
          [("a long prompt, once", "%.0f ms" % c[0], "%.0f to %.0f" % ends(f, lambda d: d[0]), "")] +
          [("%d to %d thousand" % (lo, hi), "%.0f" % c[i], "%.0f to %.0f" % ends(f, lambda d, i=i: d[i]), "%.0f" % (1e6 / c[i]))
           for i, (lo, hi) in enumerate(zip(edges, edges[1:]), 1)])
    # how much slower a token gets for every 1000 tokens before it, from 20000 tokens on (before that the beginning of a prompt disturbs)
    middle = [((lo + hi) / 2, v) for lo, hi, v in zip(edges, edges[1:], c[1:]) if lo >= 20]
    mx, my = (sum(p[i] for p in middle) / len(middle) for i in (0, 1))
    slope = sum((p[0] - mx) * (p[1] - my) for p in middle) / sum((p[0] - mx) ** 2 for p in middle)
    least = min(v for _, v in middle)
    for n in (30, 60, 100, 130):
        whole = [max(0, min(n, hi) - lo) for lo, hi in zip(edges, edges[1:])]
        ms = c[0] + sum(w * v for w, v in zip(whole, c[1:]))
        seen = sum(w * max(0, v - least) for w, v, lo in zip(whole, c[1:], edges) if lo >= 20)
        line = slope * n * n / 2
        print("%d thousand tokens in one go: %.1f s. It gets slower towards the end: %.1f s of that (%.0f%%) beside the fastest part, %.1f s (%.0f%%) if the "
              "slowdown begins with the first token" % (n, ms / 1000, seen / 1000, 100 * seen / ms, line / 1000, 100 * line / ms))
    print("\nA TURN WITH 500 TO 1500 NEW TOKENS\n")
    lines = []
    for lo in (10, 30, 50, 70, 90, 110):
        here = [r["read_ms"] for r in mine if 500 <= r["read"] < 1500 and lo * 1000 <= r["reused"] < (lo + 20) * 1000]
        if len(here) >= 20:
            lines.append(("%d to %d thousand" % (lo, lo + 20), len(here), "%.0f" % median(here)))
    table(("tokens before", "turns", "ms, median"), lines)


def main():
    with open(sys.argv[1]) as f:
        rows = json.load(f)
    count = collections.Counter(r["start"] for r in rows if r["written"] >= 100)
    start = int(sys.argv[2]) if len(sys.argv) > 2 else count.most_common(1)[0][0]
    version = next(r["version"] for r in rows if r["start"] == start)
    others = [s for s, n in count.most_common() if n >= 1000 and s != start and next(r["version"] for r in rows if r["start"] == s) == version]
    fits = {}
    for s in [start] + others:
        got = replies(rows, s)
        fits[s] = got, fit([g[0] for g in got], [g[1] for g in got], free={ONCE})
    show_starts(rows)
    show_read(rows, start)
    for s, (got, f) in fits.items():
        show_step(got, f, s)
        show_lengths(got, f, s)
    show_wins(fits, 95, 105)
    show_wins(fits, 28, 32)
    show_far(fits[start][1], start)
    show_plain(rows, start)
    show_bands(*fits[start], start)
    show_within(rows)
    show_reading(rows, start)


if __name__ == "__main__":
    main()
