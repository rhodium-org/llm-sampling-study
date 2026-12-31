"""r_c as the elimination cut-off. A token passes a block test if the block's score is in the top q of the
vocabulary (so r_b = q). r = share of T block tests passed; keep the token if r > r_c_optimist(q, i).
Saves, per position, the vote histogram over the vocabulary and the winner's votes, plus the winner's rank by plain sum."""
import sys, torch
from common import *
torch.set_num_threads(1); sh = int(sys.argv[1]); D = torch.load("capture.pt"); h, W = D["h"], D["W"]; V, d = W.shape
WT = W.T.contiguous(); sd = W.std(0); g = torch.Generator().manual_seed(1)
pos = torch.randperm(len(h), generator=g)[sh::4]
CF = [(8, 8), (16, 4), (4, 16), (8, 16), (16, 8), (4, 32)]          # block size, tests: 64 or 128 coordinates
QS = (.5, .25, .1, .05); out = dict(pos=pos, hist={}, win={}, rank={}, gap=[])
for k in pos:
    x = h[k]; full = x @ WT; t = full.topk(2); w = t.indices[0]; out["gap"].append((full.log_softmax(-1)[t.indices[0]] - full.log_softmax(-1)[t.indices[1]]).item())
    o = (x.abs() * sd).topk(128).indices; X = WT[o] * x[o, None]     # 128,V contributions
    for m in (32, 64, 128): s = X[:m].sum(0); out["rank"].setdefault(m, []).append((s > s[w]).sum().item())
    for b, T in CF:
        S = torch.stack([X[:b * T][j::T].sum(0) for j in range(T)])  # interleaved, so blocks are about equally strong
        srt = S[:, ::1].topk(int(V * .5), -1).values
        for q in QS:
            votes = (S >= srt[:, int(V * q) - 1:int(V * q)]).sum(0)
            out["hist"].setdefault((b, T, q), []).append(torch.bincount(votes, minlength=T + 1)); out["win"].setdefault((b, T, q), []).append(votes[w].item())
torch.save(out, f"rc_{sh}.pt")
