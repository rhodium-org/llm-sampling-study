"""Record what attention really looks at: queries of the last prompt tokens and of the whole reply, and all keys.
usage: record.py long|longb out_dir [n_conversations]   (run in llm-sampling-study; about 2 minutes and 110 MB each)
The reply is the one the exact attention gave (attn/), fed back, so nothing is generated here."""
import json, os, sys, time, numpy as np, torch, transformers.models.qwen2.modeling_qwen2 as Q
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
WARM = 12   # prompt tokens recorded before the reply, so a search has something to warm up on
SRC = {"long": "attn/f16.txt", "longb": "attn/longb.txt"}

def replies(path):
    """conversation -> tokens of the exact attention's reply (first one listed)"""
    r = {}
    for line in open(path):
        head, _, toks = line.partition("|"); h = head.split()
        if h and h[0] == "exact": r.setdefault(int(h[1]), [int(t) for t in toks.split()])
    return r

def span(ids, part):
    """where the fact stands in the prompt; its last token may merge with what follows, so leave it out"""
    part = part[:-1]
    for i in range(len(ids) - len(part)):
        if ids[i:i + len(part)] == part: return i, i + len(part) + 1
    raise SystemExit("fact not found in the prompt")

if __name__ == "__main__":
    name, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    tok = AutoTokenizer.from_pretrained("model-15"); meta = json.load(open(name + ".json")); rep = replies(SRC[name])
    lines = [[int(t) for t in l.split()[1:]] for l in open(name + ".txt")]
    if len(sys.argv) > 3: lines = lines[:int(sys.argv[3])]
    missing = [i for i in range(len(lines)) if not rep.get(i)]
    if missing: raise SystemExit(f"no exact reply in {SRC[name]} for conversations {missing}")
    m = AutoModelForCausalLM.from_pretrained("model-15", dtype=torch.float32).eval().model
    rot, calls = Q.apply_rotary_pos_emb, []
    def spy(q, k, *a, **kw): r = rot(q, k, *a, **kw); calls.append(r[0][0].numpy().astype(np.float16)); return r
    for i, ids in enumerate(lines):
        t0 = time.time(); full = ids + rep[i][:-1]; first = len(ids) - WARM; c = DynamicCache()
        with torch.no_grad():
            for a in range(0, first, 512): m(torch.tensor([full[a:min(a + 512, first)]]), past_key_values=c)
            calls.clear(); Q.apply_rotary_pos_emb = spy
            m(torch.tensor([full[first:]]), past_key_values=c); Q.apply_rotary_pos_emb = rot
        k = np.stack([l.keys[0].numpy().astype(np.float16) for l in c.layers])      # layer, kv head, position, 128
        q = np.stack(calls)                                                         # layer, head, step, 128
        assert k.shape[2] == len(full) and q.shape[2] == len(full) - first and len(q) == len(k)
        np.savez(f"{out}/{name}{i}.npz", q=q, k=k, first=first, prompt=len(ids), fact=span(ids, tok(meta[i]["fact"])["input_ids"]))
        print(name, i, "tokens", len(full), "q", q.shape, "k", k.shape, f"{time.time() - t0:.0f}s", flush=True)
