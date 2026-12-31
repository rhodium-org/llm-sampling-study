"""Do the scripts find costs that are known? Made-up requests, written as the engine writes them, go through read_log.py
and the fits of report.py. Run: python3 test_report.py"""
import random

import report
from read_log import rows

SLOPES = (0.5, 0.3, 0.5, 0.6, 0.7, 0.8)         # ms per 100000 tokens, a search that grows faster and faster
COSTS = dict(BASE=7.0, ONCE=-5.0, DRAFT=1.1, READ=0.4, BEGIN=0.2, SLOPES=SLOPES, GROW_DRAFT=0.1, FETCH=0.1)


def true_costs(**other):
    c = {**COSTS, **other}
    return [c["BASE"], c["ONCE"], c["DRAFT"], c["READ"], c["BEGIN"], *c["SLOPES"], c["GROW_DRAFT"], c["FETCH"]]


def made_up_log(n=8000, seed=7, slower=1.0, **other):
    """n requests. Most replies in short chats are short, as in a real log, and every tenth reply is slowed down by something else."""
    rnd, looked, mib, c = random.Random(seed), 0, 0.0, true_costs(**other)
    log = ["somebody's text: strata serve: prompt 1 tokens is not a timing line\n",
           "[strata] 2020-01-01 00:00:00 engine started: /x/engine/0.1.94-linux-x86_64/strata --serve\n"]
    for i in range(n):
        short = i % 40 == 0
        prompt = rnd.randrange(200, 2600) if short else rnd.randrange(2100, 128000)
        written = rnd.randrange(30, 120) if short or i % 9 == 0 else rnd.randrange(100, 900)
        proposed = rnd.randrange(0, written)
        accepted = int(proposed * rnd.uniform(0.2, 0.6))
        steps = written - accepted
        fetched = round(steps * max(0, prompt - 32768) / 1e5 * rnd.uniform(0.3, 3), 1)
        ms = steps * report.step(c, report.terms(prompt, written, steps, proposed / steps, fetched / steps))
        ms *= rnd.gauss(1, 0.01) * (rnd.uniform(1.2, 2) if i % 10 == 3 else 1)
        read = prompt - 100 if i % 7 else min(prompt, 1000)
        looked += int((steps + proposed) * 10 * min(prompt, 2051) / 4)
        mib = round(mib + fetched, 1)
        log.append("%d:strata serve: prompt %d tokens = %d reused + %d read in %d ms (1.0 tok/s), %d generated in %d ms (1.0 tok/s), "
                   "drafts accepted %d of %d, 5 checkpoints\n" % (2 * i, prompt, prompt - read, read, 500 + read * 0.12, written, ms * slower, accepted, proposed))
        log.append("%d:strata serve: KV streaming: 98.00%% of %d block reads hit VRAM, %.1f MiB read from RAM\n" % (2 * i + 1, looked, mib))
    return log


def fitted(log):
    got = report.replies(rows(log), 1)
    return got, report.fit([g[0] for g in got], [g[1] for g in got], free={report.ONCE})


def near(name, got, true, by):
    assert abs(got - true) <= by, "%s: %.3f instead of %.3f" % (name, got, true)


PARTS = (("reading", report.reading, 0.08), ("the search, fixed", report.beginning, 0.08), ("the search, growing", report.growing, 0.05),
         ("fetching", report.fetching, 0.02), ("a step", lambda c, x: report.step(c, x), 0.03), ("looking back", report.looking_back, 0.06))


def test_costs_are_found_again():
    got, f = fitted(made_up_log())
    for low, high in ((28, 32), (95, 105)):
        _, x = report.mean_terms(got, low, high)
        for name, part, by in PARTS:
            true = part(true_costs(), x)
            near("%s at %d thousand" % (name, low), part(f.c, x), true, by)
            lo, hi = report.ends(f, lambda c: part(c, x))
            assert lo - by / 2 <= true <= hi + by / 2, "%s: %.3f is not in %.3f to %.3f" % (name, true, lo, hi)
    assert 0.86 * len(got) < f.kept < 0.95 * len(got), "the slowed-down tenth is left out, the others stay"


def test_nothing_is_made_up():
    """Without any cost for looking back the fit must not find one worth speaking of, and none below zero."""
    got, f = fitted(made_up_log(seed=11, READ=0.0, BEGIN=0.0, SLOPES=(0.0,) * 6, GROW_DRAFT=0.0, FETCH=0.0))
    _, x = report.mean_terms(got, 95, 105)
    assert 0 <= report.looking_back(f.c, x) < 0.08 and min(v for i, v in enumerate(f.c) if i != report.ONCE) >= 0


def test_a_search_with_a_fixed_cost_is_not_taken_for_reading():
    got, f = fitted(made_up_log(seed=5, READ=0.0, BEGIN=0.5))
    _, x = report.mean_terms(got, 95, 105)
    near("reading", report.reading(f.c, x), 0.0, 0.08)
    near("the search, fixed", report.beginning(f.c, x), 0.5, 0.08)


def test_what_drafted_tokens_cost_is_counted_at_most():
    x = report.terms(100000, 100, 100, 0.8, 1.0)
    c = true_costs()
    near("reading", report.reading(c, x, True), 0.4 * 1.8, 1e-9)
    near("the search, fixed", report.beginning(c, x, True), 0.2 * 1.8, 1e-9)
    c = true_costs(DRAFT=0.5)                   # reading takes 0.4 of these 0.5, so 0.1 is left for the search
    near("reading, little room", report.reading(c, x, True), 0.4 * 1.8, 1e-9)
    near("the search, little room", report.beginning(c, x, True), 0.2 + 0.8 * 0.1, 1e-9)


def test_the_equation_of_a_reply_is_the_average_of_its_tokens():
    prompt, written = 1500, 1200                # crosses 2051 tokens on the way
    x = report.terms(prompt, written, 1000, 0.5, 0.0)
    each = [report.terms(prompt + i, 1, 1000, 0.5, 0.0) for i in range(written)]
    for i in range(len(x)):
        near("term %d" % i, x[i], sum(e[i] for e in each) / written, 2e-3)


def test_starts_are_kept_apart():
    """The counters begin again with every start, and the first request of a start has no count of its own."""
    found = rows(made_up_log(n=50) + made_up_log(n=50, seed=8, slower=2))
    assert [r["start"] for r in found] == [1] * 50 + [2] * 50
    assert "mib" not in found[0] and "mib" not in found[50] and all(r["mib"] >= 0 for r in found if "mib" in r)


def test_a_conversation_is_followed():
    talk = lambda ends: [dict(prompt=p, reused=u, written=w) for p, u, w in ends]
    a = talk([(5000, 0, 300), (5900, 5250, 200), (6500, 6090, 100)])       # 50 tokens of thinking left out, then 10
    b = talk([(30000, 0, 500), (31000, 30500, 500)])
    groups = [list(g) for g in report.conversations([a[0], b[0], a[1], b[1], a[2]])]
    assert groups == [a, b]


def test_a_request_without_a_count_is_not_given_the_next_one():
    log = made_up_log(n=4)
    del log[5]                              # the count after the second request
    found = rows(log)
    assert ["mib" in r for r in found] == [False, False, False, True]


def test_a_cancelled_request_does_not_break_anything():
    log = made_up_log(n=3)
    log.insert(4, "3:strata serve: prompt 9000 tokens = 0 reused + 4096 of 9000 read in 500 ms (1.0 tok/s), 0 generated in 0 ms (0.0 tok/s), "
                  "drafts accepted 0 of 0, 1 checkpoints (cancelled)\n")
    assert len(rows(log)) == 3


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
