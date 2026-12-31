"""What a step of a reply and the reading of a prompt cost at every chat length, and what each method could win at most.

A step is one pass of the model. It gives one token and those of the drafted tokens that turn out right, so a reply of
W tokens with A accepted drafts took W - A steps. Every reply gives one equation:

    ms per step = base + draft * (drafts per step)
                  + chosen * (share of the 2051 tokens that a layer reads at most, full from 2051 tokens on)
                  + search * (tokens in the chat) + search_draft * (drafts per step) * (tokens in the chat)
                  + fetch * (MiB fetched from main memory per step)

Least squares, without the replies that lie far off (something else ran, or two requests at once). The ranges come from
drawing 40 stretches of the log again and again (bootstrap), 95%.

usage: report.py ROWS.json [START]      START: the start of the engine to look at closely (the one with most requests)
"""
import collections
import json
import random
import sys

MOST = 2051                 # tokens a layer reads at most: 2048 chosen ones and an unfinished block of 4
LAYERS, BLOCK = 10, 4       # layers that look back; tokens in a block
TERMS = ("a step that looks back at nothing", "each drafted token", "reading the chosen tokens",
         "searching, per 100000 tokens", "  the same, per drafted token", "fetching, per MiB")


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


def sums(xs, ys):
    k = range(len(xs[0]))
    return [[sum(x[i] * x[j] for x in xs) for j in k] for i in k], [sum(x[i] * y for x, y in zip(xs, ys)) for i in k]


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def fit(xs, ys, seed=1, stretches=40, draws=400):
    """Coefficients, their 95% ranges, the usual distance of a reply from them, and how many replies were kept."""
    kept = range(len(ys))
    for _ in range(6):
        c = solve(*sums([xs[i] for i in kept], [ys[i] for i in kept]))
        off = [abs(y - sum(a * b for a, b in zip(c, x))) for x, y in zip(xs, ys)]
        scatter = 1.4826 * median(off)
        now = [i for i, o in enumerate(off) if o <= 4 * scatter + 1e-9]
        if now == list(kept):
            break
        kept = now
    c = solve(*sums([xs[i] for i in kept], [ys[i] for i in kept]))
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
            drawn.append(solve(a, b))
        except ValueError:
            pass
    ranges = [(v[int(0.025 * len(v))], v[int(0.975 * len(v))]) for i in k if (v := sorted(d[i] for d in drawn))]
    return c, ranges, scatter, len(kept)


def replies(rows, start):
    """(terms, ms per step, reply) for every reply that is long enough to be timed."""
    out = []
    for r in rows:
        steps = r["written"] - r["accepted"]
        if r["start"] != start or "mib" not in r or not r["write_ms"] or r["written"] < (100 if r["prompt"] >= MOST else 20):
            continue
        chat, drafts = r["prompt"] + r["written"] / 2, r["drafted"] / steps
        out.append(((1.0, drafts, min(chat, MOST) / MOST, chat / 1e5, drafts * chat / 1e5, r["mib"] / steps),
                    r["write_ms"] / steps, r))
    return out


def table(head, lines):
    wide = [max(len(str(x[i])) for x in [head] + lines) for i in range(len(head))]
    for x in [head] + lines:
        print("  ".join(str(v).rjust(w) if i else str(v).ljust(w) for i, (v, w) in enumerate(zip(x, wide))))
    print()


def show_starts(rows):
    print("STARTS OF THE ENGINE with 100 replies or more of at least 100 tokens. One token written: a request that joined others.\n")
    lines = []
    for s in sorted({r["start"] for r in rows}):
        mine = [r for r in rows if r["start"] == s]
        long = [r for r in mine if r["written"] >= 100 and r["write_ms"]]
        if len(long) >= 100:
            lines.append((s, mine[0]["version"], len(long), sum(r["written"] == 1 for r in mine),
                          "%.1f" % median([r["write_ms"] / (r["written"] - r["accepted"]) for r in long]),
                          "%.0f" % median([1000 * r["written"] / r["write_ms"] for r in long])))
    table(("start", "version", "replies", "one token", "ms per step", "tokens per s"), lines)


def show_split(rows, start):
    got = replies(rows, start)
    c, ranges, scatter, kept = fit([g[0] for g in got], [g[1] for g in got])
    print("A STEP OF A REPLY, start %d: %d replies, %d kept, %d of them in chats below %d tokens; usual distance %.2f ms\n"
          % (start, len(got), kept, sum(g[2]["prompt"] < MOST for g in got), MOST, scatter))
    table(("ms", "", "95% range"), [(t, "%.3f" % v, "%.3f to %.3f" % r) for t, v, r in zip(TERMS, c, ranges)])
    return c


def parts_at(c, got, low, high):
    """Mean step of the replies in these chats, in parts: everything else, chosen, search, fetch."""
    here = [g[0] for g in got if low <= g[2]["prompt"] + g[2]["written"] / 2 < high]
    if len(here) < 5:
        return None
    m = [sum(x[i] for x in here) / len(here) for i in range(len(c))]
    return len(here), c[0] + c[1] * m[1], c[2] * m[2], c[3] * m[3] + c[4] * m[4], c[5] * m[5], m[5]


def show_lengths(rows, start, c):
    got, lines = replies(rows, start), []
    print("WHERE THE TIME OF A STEP GOES, start %d, by chat length (the fit, at the drafts and fetches these replies had)\n" % start)
    for low, high in ((8, 12), (28, 32), (55, 65), (95, 105), (115, 125)):
        p = parts_at(c, got, low * 1000, high * 1000)
        if p:
            n, other, chosen, search, fetch, mib = p
            step = other + chosen + search + fetch
            lines.append(("%d to %d thousand" % (low, high), n, "%.2f" % step, "%.2f" % other, "%.2f" % chosen,
                          "%.2f (%.1f%%)" % (search, 100 * search / step), "%.2f (%.1f%%)" % (fetch, 100 * fetch / step),
                          "%.1f%%" % (100 * (chosen + search + fetch) / step)))
    table(("tokens in the chat", "replies", "step, ms", "everything else", "chosen", "search", "fetch", "all looking back"), lines)
    print("WHAT EACH METHOD COULD WIN AT MOST, before its own cost, start %d\n" % start)
    lines = []
    for low, high in ((28, 32), (55, 65), (95, 105)):
        p = parts_at(c, got, low * 1000, high * 1000)
        if p:
            _, other, chosen, search, fetch, _ = p
            step = other + chosen + search + fetch
            win = lambda ms: "%.2f ms, %.1f%%" % (ms, 100 * ms / step)
            lines.append(("%d to %d thousand" % (low, high), win(0.75 * chosen), win(0.75 * search), win(fetch), win(chosen + search + fetch)))
    table(("tokens in the chat", "a quarter of the chosen", "a quarter of the search", "nothing fetched", "no looking back"), lines)


def show_read(rows, start):
    print("HOW MUCH A TOKEN READS, start %d: tokens per layer that looks back, for every token that went through the model\n" % start)
    lines = []
    for low in (5, 20, 40, 60, 80, 100, 120):
        here = [r for r in rows if r["start"] == start and r["written"] >= 100 and "looked" in r and low * 1000 <= r["prompt"] < (low + 10) * 1000]
        if len(here) >= 10:
            read = median([BLOCK * r["looked"] / LAYERS / (r["written"] - r["accepted"] + r["drafted"]) for r in here])
            share = 100 * sum(r["mib"] for r in here) * 1048576 / 4224 / sum(r["looked"] for r in here)
            lines.append(("%d to %d thousand" % (low, low + 10), len(here), "%.0f" % read,
                          "%.1f%%" % (100 * read / median([r["prompt"] for r in here])), "%.1f%%" % share))
    table(("tokens in the chat", "replies", "tokens read", "of the chat", "from main memory"), lines)


def show_bands(rows, start, c):
    print("SAME LENGTH, DIFFERENT FETCHES, start %d: median ms per step without the drafts (replies). No fit but for the drafts.\n" % start)
    edges, lengths = (0, .1, .4, 1, 2, 6), (4, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120)
    got = [(g[2]["prompt"] + g[2]["written"] / 2, g[0][5], g[1] - c[1] * g[0][1] - c[4] * g[0][4]) for g in replies(rows, start)]
    lines = []
    for a, b in zip(lengths, lengths[1:]):
        line = ["%d to %d thousand" % (a, b)]
        for lo, hi in zip(edges, edges[1:]):
            v = [t for n, mib, t in got if a * 1000 <= n < b * 1000 and lo <= mib < hi]
            line.append("%.2f (%d)" % (median(v), len(v)) if len(v) >= 12 else ".")
        lines.append(line)
    table(["tokens in the chat"] + ["%g to %g MiB" % e for e in zip(edges, edges[1:])], lines)


def show_plain(rows, start):
    print("NO FIT AT ALL, start %d: median ms per step (replies), among replies with nearly the same number of drafted tokens per step\n" % start)
    lengths, drafts = ((0, 2), (8, 20), (20, 32), (45, 55), (70, 80), (95, 105), (115, 130)), ((.2, .4), (.4, .6), (.6, .8))
    got, lines = replies(rows, start), []
    for a, b in lengths:
        line = ["%d to %d thousand" % (a, b)]
        for lo, hi in drafts:
            v = [g[1] for g in got if a * 1000 <= g[2]["prompt"] + g[2]["written"] / 2 < b * 1000 and lo <= g[0][1] < hi]
            line.append("%.2f (%d)" % (median(v), len(v)) if len(v) >= 5 else ".")
        lines.append(line)
    table(["tokens in the chat"] + ["%.1f to %.1f drafted" % d for d in drafts], lines)


def conversations(mine):
    """Requests of one start in the order of the log, grouped: a request goes on where an earlier one ended when it reuses
    nearly all of that one's prompt and reply (a client may leave out the thinking of the last reply)."""
    ends, groups = {}, collections.defaultdict(list)
    for r in mine:
        near = [(abs(end - r["reused"]), end) for end in ends if r["reused"] >= 2000 and -2 <= end - r["reused"] <= 6000]
        name = ends.pop(min(near)[1]) if near else len(groups)
        ends[r["prompt"] + r["written"]] = name
        if len(ends) > 12:
            ends.pop(next(iter(ends)))
        groups[name].append(r)
    return groups.values()


def show_within(rows):
    print("GROWTH INSIDE SINGLE CONVERSATIONS: every conversation compared with itself only, so that different kinds of chats\n"
          "at different lengths cannot look like growth. At least 5 replies over 10000 tokens or more.\n")
    lines = []
    for s in sorted({r["start"] for r in rows}):
        xs, ys, used = [], [], 0
        for talk in conversations([r for r in rows if r["start"] == s]):
            got = [g for g in replies(talk, s) if g[2]["prompt"] >= MOST]
            if len(got) < 5 or max(g[0][3] for g in got) - min(g[0][3] for g in got) < 0.1:
                continue
            used += 1
            middle, ms = [median([g[0][i] for g in got]) for i in (1, 3, 5)], median([g[1] for g in got])
            for x, y, _ in got:
                xs.append([x[i] - m for i, m in zip((1, 3, 5), middle)] + [1.0])
                ys.append(y - ms)
        if len(ys) >= 100:
            c, ranges, scatter, _ = fit(xs, ys)
            lines.append((s, next(r["version"] for r in rows if r["start"] == s), used, len(ys), "%.2f" % c[1], "%.2f to %.2f" % ranges[1],
                          "%.2f" % c[2], "%.2f" % c[0], "%.2f" % scatter))
    table(("start", "version", "conversations", "replies", "search, ms per 100000 tokens", "95% range", "fetch, ms per MiB", "ms per draft", "usual distance"), lines)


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
    c, ranges, scatter, kept = fit(xs, ys)
    if scatter > 0.1:
        print("READING A PROMPT, start %d: %d prompts, but their times are %.0f%% apart from any even rule, so they say nothing here.\n"
              "The engine answers other requests between the parts of a long prompt.\n" % (start, len(long), 100 * scatter))
        return
    print("READING A PROMPT, start %d: %d prompts with 8000 new tokens or more, %d kept; usual distance %.1f%%\n" % (start, len(long), kept, 100 * scatter))
    table(("place in the text", "ms per 1000 tokens", "95% range", "tokens per s"),
          [("start of a prompt", "%.0f ms once" % c[0], "%.0f to %.0f" % ranges[0], "")] +
          [("%d to %d thousand" % (lo, hi), "%.0f" % v, "%.0f to %.0f" % r, "%.0f" % (1e6 / v)) for lo, hi, v, r in zip(edges, edges[1:], c[1:], ranges[1:])])
    least = min(c[1:])
    for n in (30, 60, 100, 130):
        whole = [max(0, min(n, hi) - lo) for lo, hi in zip(edges, edges[1:])]
        ms = sum(w * v for w, v in zip(whole, c[1:]))
        # below 20000 tokens the time per token falls, because a short part is read less evenly: that is not growth
        grows = sum(w * max(0, v - least) for w, v, lo in zip(whole, c[1:], edges) if lo >= 20)
        print("%d thousand tokens in one go: %.1f s, of it %.1f s (%.0f%%) because it gets slower towards the end" % (n, (c[0] + ms) / 1000, grows / 1000, 100 * grows / (c[0] + ms)))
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
    show_starts(rows)
    show_read(rows, start)
    c = show_split(rows, start)
    show_lengths(rows, start, c)
    show_plain(rows, start)
    show_bands(rows, start, c)
    show_within(rows)
    show_reading(rows, start)


if __name__ == "__main__":
    main()
