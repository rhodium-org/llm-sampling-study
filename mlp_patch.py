"""Skip MLP neurons chosen by a cheap predictor; skipped neurons count as zero (their mean for the static set)."""
import os, torch
from common import HERE
R = 128; CAL = os.path.join(HERE, "calib.pt")
def calibrate(m, seqs):
    S = [{} for _ in m.model.layers]; hs = []
    for st, l in zip(S, m.model.layers):
        mlp = l.mlp; nrm = mlp.down_proj.weight.norm(dim=0)
        def pre(mod, args, st=st, mlp=mlp, nrm=nrm):
            x = args[0][0, 4:]; u = mlp.up_proj(x); a = mlp.act_fn(mlp.gate_proj(x)) * u; s = a.abs() * nrm
            lab = (s >= s.topk(int(.3 * s.shape[1]), -1).values[:, -1:]).float()
            for k, v in dict(n=torch.tensor(float(len(x))), xx=x.T @ x, x=x.sum(0), a=a.sum(0), s=s.sum(0), u=u.abs().sum(0), xl=x.T @ lab, l=lab.sum(0)).items(): st[k] = st.get(k, 0) + v
        hs.append(mlp.register_forward_pre_hook(pre))
    with torch.no_grad():
        for ids, _ in seqs: m.model(ids)
    for h in hs: h.remove()
    torch.save(S, CAL); return S
def cost(meth, f, d=896, F=4864):
    if meth == "gate": return 1 / 3 + 2 * f / 3
    return f + {"partial": 2 * R / (3 * d), "lowrank": R * (d + 2 * F) / (3 * d * F), "trained": R * (d + F) / (3 * d * F)}.get(meth, 0)
def patch(mlp, c, meth, f):
    G, U, D = (p.weight.detach() for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)); d, F = G.shape[1], G.shape[0]
    nrm = D.norm(dim=0); n = c["n"]; mean = c["a"] / n * (meth == "static"); base = D @ mean; keep = int(f * F); st = {}
    if meth == "lowrank":      # best shared projection for G x and U x under the calibration inputs
        e, Q = torch.linalg.eigh(c["xx"] / n); e = e.clamp(min=e.max() * 1e-7); h = Q * e.sqrt()
        A = torch.cat((G * nrm[:, None], U * nrm[:, None])) @ h; B = torch.linalg.eigh(A.T @ A)[1][:, -R:]
        P, GR, UR = (Q / e.sqrt()) @ B, G @ h @ B, U @ h @ B
    if meth == "trained":      # ridge regression to "in the top 30%", cut to rank R
        mx, ml = c["x"] / n, c["l"] / n; C = c["xx"] / n - mx[:, None] * mx; I = C.diagonal().mean() * torch.eye(d)
        A = torch.linalg.solve(C + 1e-2 * I, c["xl"] / n - mx[:, None] * ml); V = torch.linalg.eigh(A.T @ C @ A)[1][:, -R:] if F <= d else None
        if V is None: L = torch.linalg.cholesky(C + 1e-5 * I); u = torch.linalg.eigh(L.T @ A @ A.T @ L)[1][:, -R:]; A1, A2 = torch.linalg.solve_triangular(L.T, u, upper=True), u.T @ L.T @ A
    def fwd(x):
        g = mlp.act_fn(x @ G.T); a = g * (x @ U.T); s = a.abs() * nrm
        if meth == "static": s = (c["s"] / n).expand_as(s)
        elif meth == "previous": s = torch.cat((st["p"] if x.shape[1] == 1 and "p" in st else s[:, :1], s[:, :-1]), 1); st["p"] = (a.abs() * nrm)[:, -1:]
        elif meth == "partial":
            w = x.abs() * (G.std(0) + U.std(0)); xm = x * (w >= w.topk(R, -1).values[..., -1:]); s = (mlp.act_fn(xm @ G.T) * (xm @ U.T)).abs() * nrm
        elif meth == "lowrank": z = x @ P; s = (mlp.act_fn(z @ GR.T) * (z @ UR.T)).abs() * nrm
        elif meth == "trained": s = (x - mx) @ A1 @ A2 + ml
        elif meth == "gate": s = g.abs() * (c["u"] / n) * nrm
        return ((a - mean) * (s >= s.topk(keep, -1).values[..., -1:])) @ D.T + base
    mlp.forward = fwd
def patch_all(m, meth, f):
    with torch.no_grad():
        for l, c in zip(m.model.layers, torch.load(CAL, mmap=True)): patch(l.mlp, c, meth, f)
