"""Graded response: after m coordinates, r = P(token ends above the current leader), taking the unread
coordinates as independent with their known spread. Keep the token if r > r_c_optimist(r_b, i), r_b = mean r."""
import sys, torch
from common import *
torch.set_num_threads(1); sh = int(sys.argv[1]); D = torch.load("capture.pt"); h, W = D["h"], D["W"]
WT = W.T.contiguous(); sd = W.std(0); g = torch.Generator().manual_seed(1); rows = []
IS = (0, 2, 8, 18, 48, 98, 198, 498, 998, 1998, 4998, 9998)
for k in torch.randperm(len(h), generator=g)[sh::4]:
    x = h[k]; full = x @ WT; t = full.topk(2); w = t.indices[0]; e = x.abs() * sd; o = e.argsort(descending=True)
    lp = full.log_softmax(-1)[t.indices]; gap = (lp[0] - lp[1]).item()
    for m in (32, 64, 128):
        s = x[o[:m]] @ WT[o[:m]]; sig = (e[o[m:]] ** 2).sum().sqrt() * 2 ** .5
        r = torch.special.ndtr((s - s.max()) / sig); rb = r.mean().item(); rank = (s > s[w]).sum().item()
        for i in IS:
            rc = r_c_optimist(rb, i); keep = r > rc
            rows.append((m, i, keep.sum().item(), float(keep[w]), rank, gap, rb))
torch.save(torch.tensor(rows, dtype=torch.float64), f"rg_{sh}.pt")
