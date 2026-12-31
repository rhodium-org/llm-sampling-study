"""llm-sampling-study TEST-0008, TEST-0009, TEST-0010. Planted answers: a target that walks, one that stays and one that jumps. The test must be able to say yes AND no."""
import numpy as np, track as T
def data(kind, n=1500, steps=30, H=4, seed=0):
    r = np.random.default_rng(seed); k = r.normal(size=(2, n + steps, 128)).astype(np.float32); q = np.zeros((H, steps, 128), np.float32); at = np.zeros((H, steps), int)
    for h in range(H):
        a = 200 + 150 * h
        for t in range(steps):
            at[h, t] = a + (t if kind == "walk" else 0) if kind != "jump" else r.integers(50, n - 100)
            q[h, t] = 1.6 * k[h // 2, at[h, t]] + .3 * r.normal(size=128)
    return q, k, [T.weights(q[:, t], k[:, :n + t + 1]) for t in range(steps)], at, n
def run(kind, names, b=(.12,), **kw):
    q, k, P, at, n = data(kind, **kw); return T.methods(P, q, k, n, n + 11, (0, 0), 0, names, b), P, at
found = lambda r, m, b=.12: r[f"{m}|{b}"][3] / r[f"{m}|{b}"][2]

def test_planted_keys_are_needles():
    for kind in ("walk", "stay", "jump"):
        _, _, P, at, _ = data(kind); assert all(P[t][h, at[h, t]] > .5 for t in range(30) for h in range(4))
def test_novelty_tells_the_three_apart():
    miss = lambda kind, a: (lambda v: v["new_needles"] / v["needles"])(T.novelty(data(kind)[2], 10, None)[a])
    assert miss("stay", "1 back, +-0") == 0
    assert miss("walk", "1 back, +-0") > .9 and miss("walk", "1 back, +-1") == 0
    assert miss("jump", "1 back, +-4") > .8
def test_following_needs_a_target_that_moves_slowly():
    w, _, _ = run("walk", ["follow", "warm", "warm+near"]); j, _, _ = run("jump", ["follow", "warm+near"])
    assert found(w, "follow") > .95 and found(w, "warm+near") > .8 and found(w, "warm+near") > found(w, "warm")
    assert found(j, "follow") < .4 and found(j, "warm+near") < .75
def test_oracle_and_elimination_do_not_care_about_movement():
    r, _, _ = run("jump", ["oracle", "eliminate"], (.25,)); assert found(r, "oracle", .25) == 1 and found(r, "eliminate", .25) > .8
def test_nobody_exceeds_the_budget():
    r, _, _ = run("walk", T.METHODS, T.BUDGETS, n=5000, steps=15)   # a real length: with few keys rounding dominates
    for a, v in r.items(): assert v[6] / v[8] <= float(a.split("|")[1]) * 1.02, (a, v[6] / v[8])
def test_same_seed_same_result(): assert run("walk", ["warm+near"])[0] == run("walk", ["warm+near"])[0]
if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
