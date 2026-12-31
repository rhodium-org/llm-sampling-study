"""Times the shaders on real data and checks every result against the exact answer. usage: bench.py mlp|attn   (D: folder of the captured data, default d)"""
import numpy as np, subprocess, sys, os; L = [3, 10, 17, 24]; REPS = int(os.environ.get("REPS", 40)); D = os.environ.get("D", "d"); os.makedirs("o", exist_ok=True)
def go(name, lines): open(f"o/{name}.txt", "w").write("\n".join(lines) + "\n"); r = subprocess.run(["./vkrun", f"o/{name}.txt"], capture_output=True, text=True); print(r.stdout, r.stderr, sep="", flush=True); r.check_returncode()
err = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
def mlp():
    ks = [f"{l}.{p}" for l in L for p in ("gate_proj", "up_proj", "down_proj")]; s = []; dim = {k: (8960, 1536) if "down" in k else (1536, 8960) for k in ks}
    for k in ks:
        for e in ("q4", "s4", "q2", "s2", "rs", "r4", "cs", "rc", "cn", "x"): s.append(f"buf {k}.{e} 4 {D}/{k}.{e}")
        s.append(f"buf {k}.oa {4 * dim[k][1] * 72}")
        for e in ("y", "xs", "c", "l"): s.append(f"buf {k}.o{e} {4 * 8960 + 64}")
    for rnd in range(2):                      # every arm twice, to see drift
        s += [f"pass q4 {dim[k][1] // 64} 1 1 {k}.q4,{k}.s4,{k}.x,{k}.oy i:{dim[k][0]} i:{dim[k][1]}" for k in ks] + [f"run standard_4bit {REPS}"]
        if not rnd: s += [f"out {k}.oy o/{k}.q4" for k in ks]
        for sh in (0, .1, .15, .25):
            for k in ks:
                i, o = dim[k]; s.append(f"pass pick 1 1 1 {k}.x,{k}.oxs,{k}.cn,{k}.cs,{k}.ol,{k}.oc i:{i} i:{round(i * sh)}")
                s.append(f"pass q2 {o // 64} 1 1 {k}.q2,{k}.s2,{k}.x,{k}.oy,{k}.rs,{k}.oxs i:{i} i:{o}")
                if sh: s.append(f"pass corr {-(-o // 512)} {-(-round(i * sh) // 32)} 1 {k}.r4,{k}.ol,{k}.oc,{k}.oa i:{i} i:{o}"); s.append(f"pass corrsum {o // 256} 1 1 {k}.ol,{k}.oa,{k}.oy,{k}.rc i:{i} i:{o}")
            s.append(f"run coarse_{sh} {REPS}")
            if not rnd: s += [f"out {k}.oy o/{k}.{sh}" for k in ks] + [f"out {k}.ol o/{k}.{sh}.l" for k in ks]
    go("mlp", s)
    for a in ("q4", 0, .1, .15, .25):
        e = [err(np.fromfile(f"o/{k}.{a}", np.float32)[:dim[k][1]], np.fromfile(f"{D}/{k}.y", np.float32)) for k in ks]
        n = "" if a in ("q4", 0) else "  columns corrected " + " ".join(str(np.fromfile(f"o/{k}.{a}.l", np.uint32)[0]) for k in ks[:3])
        print(f"{a}: error against exact weights, mean over {len(ks)} matrices {np.mean(e):.3f}{n}")
def attn():
    n = os.path.getsize(f"{D}/3.k") // (2 * 128 * 2); s = []; H = 12; ch = -(-n // 64); print("cells", n)
    for l in L:
        s += [f"buf {l}.{e} 4 {D}/{l}.{e}" for e in ("ki", "v", "q")] + [f"buf {l}.s {4 * n * H}", f"buf {l}.i {4 * n * H}", f"buf {l}.w {4 * n * H}", f"buf {l}.n 64", f"buf {l}.t 64", f"buf {l}.a {H * ch * 512}", f"buf {l}.o {H * 512}"]
    # *_g: heads that share keys (and, if exact, values) read them once together; exact_g<n>: n tokens per group instead of 64
    arms = [("exact", 0, 0), ("exact_g", 0, 0), ("exact_g256", 0, 0), ("exact_g1024", 0, 0), ("drop_0.001", 1, .001), ("sample_0.001", 2, .001), ("sample_0.001_g", 2, .001), ("sample_0.01_g", 2, .01), ("sample_0.05_g", 2, .05)]
    for l in L: k = np.fromfile(f"{D}/{l}.k", np.float16).reshape(2, n, 32, 4); np.pad(k, ((0, 0), (0, -n % 16), (0, 0), (0, 0))).reshape(2, -1, 16, 32, 4).transpose(0, 1, 3, 2, 4).tofile(f"{D}/{l}.ki")
    for rnd in range(2):
        for name, mode, cut in arms:
            for l in L:
                g = "_g" in name; cs = int(name.split("_g")[1] or 64) if g and mode == 0 else 64; s.append(f"pass score_g {ch} 2 1 {l}.ki,{l}.q,{l}.s i:{n} i:{H} i:2 i:32" if g else f"pass score {ch} {H} 1 {l}.ki,{l}.q,{l}.s i:{n} i:{H} i:2 i:32")
                s.append(f"pass soft {H} 1 1 {l}.s,{l}.i,{l}.w,{l}.n,{l}.t i:{n} i:{mode} f:{cut} i:{l}")
                s.append(f"pass accum_g {-(-n // cs)} 2 1 {l}.v,{l}.w,{l}.a i:{n} i:{H} i:2 i:32 i:{cs}" if g and mode == 0 else f"pass accum {ch} {H} 1 {l}.v,{l}.i,{l}.w,{l}.n,{l}.a i:{n} i:{H} i:2 i:32 i:{mode}")
                s.append(f"pass final {H} 1 1 {l}.a,{l}.w,{l}.n,{l}.t,{l}.o i:{n} i:{H} i:2 i:32 i:{mode} i:{cs}")
            s.append(f"run {name} {REPS}")
            if not rnd: s += [f"out {l}.o o/{l}.{name}" for l in L] + [f"out {l}.n o/{l}.{name}.n" for l in L]
    go("attn", s); ref = {}
    for l in L:
        k, v = (np.fromfile(f"{D}/{l}.{e}", np.float16).astype(np.float64).reshape(2, n, 128) for e in "kv"); q = np.fromfile(f"{D}/{l}.q", np.float32).reshape(H, 128); o = []
        for h in range(H): z = k[h // 6] @ q[h] / 128 ** .5; w = np.exp(z - z.max()); o.append(w @ v[h // 6] / w.sum())
        ref[l] = np.array(o)
    for name, *_ in arms:
        e = [err(np.fromfile(f"o/{l}.{name}", np.float32)[:H * 128], ref[l].ravel()) for l in L]; c = [np.fromfile(f"o/{l}.{name}.n", np.uint32)[:H].mean() / n for l in L]
        print(f"{name}: error {' '.join(f'{x:.4f}' for x in e)}  values read {' '.join(f'{x:.1%}' for x in c)}")
globals()[sys.argv[1]]()
