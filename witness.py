"""Idea 3: layers as witnesses. After each layer the output head votes for a token; stop when the share of the last
T layers voting for the current token exceeds r_c. Reports agreement and layers used (head cost not counted)."""
from chat import *; from common import r_c_optimist
m, tok = load(2); S = reply_ids(tok, "prompts.json", "rep_full.json")[::2]; V = []; L = len(m.model.layers)
with torch.no_grad():
    for ids, k in S:
        h = m.model(ids, output_hidden_states=True).hidden_states[1:]
        V.append(torch.stack([m.lm_head(x[0, k - 1:-1] if j == L - 1 else m.model.norm(x[0, k - 1:-1])).argmax(-1) for j, x in enumerate(h)]))
V = torch.cat(V, 1); N = V.shape[1]; same = V == V[-1]
print("first layer from which the vote never changes again, mean:", round((same.flip(0).cumprod(0).sum(0)).float().mean().item() * -1 + L + 1, 1), "of", L)
print("agreement if everyone stops at layer:", {j + 1: round(same[j].float().mean().item(), 3) for j in (11, 15, 17, 19, 20, 21, 22)})
for T in (2, 3, 4, 6):
    for i in (0,):
        done = torch.zeros(N, dtype=torch.bool); used = torch.full((N,), L); out = V[-1].clone()
        for j in range(T - 1, L):
            r = (V[j - T + 1:j + 1] == V[j]).float().mean(0); hit = (r >= 1) & ~done   # all T witnesses agree
            out[hit] = V[j][hit]; used[hit] = j + 1; done |= hit
        print(f"T={T} unanimous: agree {(out == V[-1]).float().mean():.3f} layers {used.float().mean():.1f}/{L}")
