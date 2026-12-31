"""Do the scripts find costs that are known? Made-up requests, written as the engine writes them, go through read_log.py
and the fits of report.py. Run: python3 test_report.py"""
import random

import report
from read_log import rows

BASE, DRAFT, CHOSEN, SEARCH, SEARCH_DRAFT, FETCH = 7.0, 1.0, 0.5, 0.6, 0.1, 0.1   # ms, as in report.TERMS


def made_up_log(n=6000, seed=7, fast=1.0):
    """n requests; every tenth reply is slowed down by something else, as in a real log."""
    rnd, looked, mib = random.Random(seed), 0, 0.0
    log = ["somebody's text: strata serve: prompt 1 tokens is not a timing line\n",
           "[strata] 2020-01-01 00:00:00 engine started: /x/engine/0.1.94-linux-x86_64/strata --serve\n"]
    for i in range(n):
        prompt = rnd.randrange(200, 2000) if i % 50 == 0 else rnd.randrange(2100, 128000)
        written = rnd.randrange(100, 900)
        drafted = rnd.randrange(0, written)
        accepted = int(drafted * rnd.uniform(0.2, 0.6))
        steps, chat = written - accepted, prompt + written / 2
        fetched = round(steps * max(0, chat - 32768) / 1e5 * rnd.uniform(0.3, 3), 1)
        d = drafted / steps
        ms = steps * (BASE + DRAFT * d + CHOSEN * min(chat, 2051) / 2051 + (SEARCH + SEARCH_DRAFT * d) * chat / 1e5) + FETCH * fetched
        ms *= rnd.gauss(1, 0.01) * (rnd.uniform(1.2, 2) if i % 10 == 3 else 1)
        read = prompt - 100 if i % 7 else min(prompt, 1000)
        read_ms = 500 + read * 0.12 + 0.0002 * read * (prompt - read / 2) / 1000
        looked += int((steps + drafted) * 10 * min(chat, 2051) / 4)
        mib = round(mib + fetched, 1)
        log.append("%d:strata serve: prompt %d tokens = %d reused + %d read in %d ms (1.0 tok/s), %d generated in %d ms (1.0 tok/s), "
                   "drafts accepted %d of %d, 5 checkpoints\n" % (2 * i, prompt, prompt - read, read, read_ms, written, ms * fast, accepted, drafted))
        log.append("%d:strata serve: KV streaming: 98.00%% of %d block reads hit VRAM, %.1f MiB read from RAM\n" % (2 * i + 1, looked, mib))
    return log


def near(name, got, true, by):
    assert abs(got - true) <= by, "%s: %.3f instead of %.3f" % (name, got, true)


def test_costs_are_found_again():
    found = rows(made_up_log())
    assert len(found) == 6000 and {r["start"] for r in found} == {1} and found[0]["version"] == "0.1.94"
    got = report.replies(found, 1)
    c, ranges, scatter, kept = report.fit([g[0] for g in got], [g[1] for g in got])
    for name, v, (lo, hi), true, by in zip(report.TERMS, c, ranges, (BASE, DRAFT, CHOSEN, SEARCH, SEARCH_DRAFT, FETCH),
                                          (0.06, 0.03, 0.06, 0.03, 0.03, 0.01)):
        near(name, v, true, by)
        assert lo - by <= true <= hi + by, name
    assert 0.86 * len(got) < kept < 0.95 * len(got), "the slowed-down tenth is left out, the others stay"


def test_nothing_is_made_up():
    """Without any cost for searching or fetching the fit must not find one."""
    global SEARCH, SEARCH_DRAFT, FETCH
    keep = SEARCH, SEARCH_DRAFT, FETCH
    SEARCH = SEARCH_DRAFT = FETCH = 0.0
    try:
        got = report.replies(rows(made_up_log(seed=11)), 1)
    finally:
        SEARCH, SEARCH_DRAFT, FETCH = keep
    c, *_ = report.fit([g[0] for g in got], [g[1] for g in got])
    near("search", c[3], 0, 0.03), near("search per draft", c[4], 0, 0.03), near("fetch", c[5], 0, 0.01)


def test_starts_are_kept_apart():
    """The counters begin again with every start, and the first request of a start has no count of its own."""
    found = rows(made_up_log(n=50) + made_up_log(n=50, seed=8, fast=2))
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
