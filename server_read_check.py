"""Reading long prompts with --read-far in the real llama-server, in its default mode: a long chat, the same chat with a long second message, another chat, and
two long prompts at the same time. The statistics line says how many batches were read with lists. The replies are compared with those after normal reading,
and a second run has to give the same replies as the first. After the first chat is saved to a file, erased and restored, the long second message has to get the
same tokens with the same probabilities as without that: a restored chat still knows its words. usage: server_read_check.py model.gguf [tokens of a prompt] [far tokens]
Any model will do to see that it works; with a real one the replies also say how close they stay. MORE="-np 1" adds arguments for the server; with one slot
every chat takes the place of the one before, which the server puts aside and takes back. Every batch that is read with lists has to get half of its far
tokens by words: fewer would mean a chat that lost its words on the way."""
import json, os, re, subprocess, sys, tempfile, time, urllib.request as U; from concurrent.futures import ThreadPoolExecutor
L = os.environ.get("LLAMA_CPP", "../llama.cpp"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 14000; FAR = sys.argv[3] if len(sys.argv) > 3 else "4096"; PORT = int(os.environ.get("PORT", 18432)); LOG = os.path.join(tempfile.gettempdir(), f"server_read_{PORT}.log")
ONE = "-np 1" in os.environ.get("MORE", ""); chats = [[int(t) for t in l.split()[1:]] for l in open("longf.txt")]; A, B, C = (c[:N] for c in sorted(chats, key=len)[-3:]); more = C[2000:2000 + N // 3]
if "VOCAB" in os.environ: A, B, more = ([t % int(os.environ["VOCAB"]) for t in x] for x in (A, B, more))      # for small test models
def post(path, **x): return json.load(U.urlopen(U.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(x).encode(), {"Content-Type": "application/json"}), timeout=3600))
def ask(ids, n, slot):
    r = U.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(dict(prompt=ids, n_predict=n, temperature=0, cache_prompt=True, id_slot=0 if ONE else slot, return_tokens=True, ignore_eos=True, n_probs=1)).encode(), {"Content-Type": "application/json"})
    d = json.load(U.urlopen(r, timeout=3600)); t = d["timings"]; return d["tokens"], t["prompt_n"], t["prompt_ms"] / 1000, [p["logprob"] for p in d["completion_probabilities"]]
def session(extra, hist=None):
    e = dict(os.environ, LLAMA_ATTN_READ_STATS="1"); log = open(LOG, "w")
    p = subprocess.Popen([f"{os.environ.get('BUILD', L + '/build')}/bin/llama-server", "-m", sys.argv[1], "--port", str(PORT), "-c", str(4 * N), "-t", os.environ.get("THREADS", "4"), "-ngl", os.environ.get("NGL", "0"), "--no-webui", "--slot-save-path", tempfile.gettempdir(), *os.environ.get("MORE", "").split(), *extra], stderr=log, stdout=log, env=e)
    try:
        for _ in range(600):
            if p.poll() is not None: sys.exit("the server ended: " + open(LOG).read()[-800:])
            try: U.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception: time.sleep(.5)
        out = {"a long chat": ask(A, 24, 0)}; hist = hist or out["a long chat"][0]; saved = f"read_check_{os.getpid()}.bin"; post("/slots/0?action=save", filename=saved)
        out["a long second message"] = ask(A + hist + more, 24, 0)
        post("/slots/0?action=erase"); post("/slots/0?action=restore", filename=saved); os.remove(os.path.join(tempfile.gettempdir(), saved))
        out["the same, restored"] = ask(A + hist + more, 24, 0); out["another chat"] = ask(B, 24, 1)
        if ONE: out["back to the first"] = ask(A + hist + more + B[-N // 3:], 24, 0); return out, hist, None       # the server had put it aside
        with ThreadPoolExecutor(2) as x: out["two at once, first"], out["two at once, second"] = x.map(lambda s: ask((B if s == 2 else A)[5:], 24, s), (2, 3))
    finally: p.terminate(); p.wait(120)
    return out, hist, None
def stats(): return re.findall(r"ATTN_READ.*", open(LOG).read())
if __name__ == "__main__":
    ref, hist, _ = session([]); assert not stats(), "lists without --read-far"; runs = [session(["--read-far", FAR], hist) for _ in range(2)]; s = stats()
    print(f"prompts of {N} tokens, --read-far {FAR}:", *s); ok = True
    for k in ref:
        a, b, c = ref[k], runs[0][0][k], runs[1][0][k]; same = next((i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y), len(a[0])); ok &= b[0] == c[0] or k.startswith("two")
        if k == "the same, restored": alike = b[0] == runs[0][0]["a long second message"][0] and b[3] == runs[0][0]["a long second message"][3]; ok &= alike; print("  after the restore the same tokens with the same probabilities:", "yes" if alike else "NO", "| and as after normal reading:", "yes" if b[3] == a[3] else "no")
        print(f"  {k:22s} read {b[1]:5d} tokens in {b[2]:6.1f} s, normally {a[2]:6.1f} s; first {same:2d} of {len(a[0])} tokens as after normal reading; twice the same reply: {'yes' if b[0] == c[0] else 'no'}")
    m = re.search(r"ATTN_READ (\d+) of (\d+).* (\d+) blocks by words", " ".join(s)); ok &= bool(m) and int(m[1]) > 0
    if m: full = int(m[3]) == int(m[1]) * (int(FAR) // 64); ok &= full; print("  every batch with lists got half of its far tokens by words:", "yes" if full else f"NO, {m[3]} blocks for {m[1]} batches")
    print("OK" if ok else "FAILED"); sys.exit(not ok)
