"""Guided blocks in the real llama-server, in its default mode: one long chat, a change of chat and back, two chats at once.
Replies are compared with the exact attention; the statistics line says how much was read. usage: server_check.py model.gguf"""
import json, os, re, subprocess, sys, time, urllib.request as U; from concurrent.futures import ThreadPoolExecutor
L = os.environ.get("LLAMA_CPP", "../llama.cpp"); conv = [[int(t) for t in l.split()[1:]] for l in open("longb.txt")][:3]; PORT = 18431
def ask(ids, n, slot): 
    r = U.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(dict(prompt=ids, n_predict=n, temperature=0, cache_prompt=True, id_slot=slot, return_tokens=True)).encode(), {"Content-Type": "application/json"})
    d = json.load(U.urlopen(r, timeout=900)); return d["tokens"], d["timings"]["predicted_per_token_ms"]
def session(extra, hist=None):
    e = dict(os.environ, LLAMA_ATTN_BLOCKS_STATS="1"); p = subprocess.Popen([f"{os.environ.get('BUILD', L + '/build')}/bin/llama-server", "-m", sys.argv[1], "--port", str(PORT), "-c", "20480", "-t", os.environ.get("THREADS", "4"), "--no-webui", *extra], stderr=open("server.log", "w"), stdout=subprocess.DEVNULL, env=e)
    try:
        for _ in range(240):
            try: U.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception: time.sleep(.5)
        out = {}
        out["one chat"] = ask(conv[0], 40, 0); out["another chat"] = ask(conv[1], 40, 1); hist = hist or [out["one chat"][0], out["another chat"][0]]; out["back to the first"] = ask(conv[0] + hist[0], 40, 0)
        with ThreadPoolExecutor(2) as x: a, b = x.map(lambda s: ask(conv[s] + hist[s], 40, s), (0, 1))
        out["two at once, first"], out["two at once, second"] = a, b
    finally: p.terminate(); p.wait(60)
    s = re.findall(r"ATTN_BLOCKS.*", open("server.log").read()); return out, s
if __name__ == "__main__":
    ref, _ = session([]); hist = [ref["one chat"][0], ref["another chat"][0]]                      # every session continues the same chats
    for x in ([], ["--attn-blocks", "1"], ["--attn-blocks", "0.25"]):
        os.environ["THREADS"] = "4" if x else "3"                                                    # the engine beside itself: only rounding differs
        got, s = session(x, hist); print(" ".join(x) or "exact attention with 3 threads", "|", *s)
        for k in ref:
            same = next((i for i, (a, b) in enumerate(zip(got[k][0], ref[k][0])) if a != b), len(ref[k][0])); print(f"  {k:20s} first {same} of {len(ref[k][0])} tokens as the exact attention, {got[k][1]:.0f} ms per token against {ref[k][1]:.0f}")
