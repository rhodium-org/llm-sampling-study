"""Real MLP weights and inputs of 4 layers of Qwen2.5-1.5B-Instruct in the shaders' layouts, for the standard 4-bit and the coarse format.
usage: mkmlp.py model.safetensors   (after capture.py)"""
import numpy as np, json, struct, sys, os; from safetensors import safe_open; import torch
L = [3, 10, 17, 24]; os.makedirs("d", exist_ok=True); rng = np.random.default_rng(0)
f = safe_open(sys.argv[1], "pt")
def il16(a): r, *s = a.shape; return a.reshape(r // 16, 16, -1).transpose(0, 2, 1)          # 16 rows side by side
def pack(q, bits): n = 32 // bits; q = q.reshape(*q.shape[:-1], -1, n).astype(np.uint32); return (q << (np.arange(n, dtype=np.uint32) * bits)).sum(-1, dtype=np.uint32)
def fit(v, lo, hi, off, vmax):            # one step per last axis, best of a few clipping points
    best = None
    for k in np.arange(.4, 1.01, .1):
        s = np.maximum(vmax * k / hi, 1e-20); q = np.clip(np.floor(v / s + (.5 if off == 0 else 0)), lo, hi if off == 0 else -lo - 1); e = ((v - (q + off) * s) ** 2).sum(-1, keepdims=True)
        best = (e, q, s) if best is None else (np.minimum(e, best[0]), np.where(e < best[0], q, best[1]), np.where(e < best[0], s, best[2]))
    return best[1], best[2]
def mat(name, W):
    n_out, n_in = W.shape; B = W.reshape(n_out, -1, 32)
    q, s = fit(B, -8, 7.5, 0, np.abs(B).max(-1, keepdims=True)); q = np.clip(q, -8, 7)
    il16(pack(q + 8, 4).reshape(n_out, -1)).tofile(f"d/{name}.q4"); il16(s[..., 0].astype(np.float16)).tofile(f"d/{name}.s4")
    a = np.abs(B).mean(-1, keepdims=True)
    for _ in range(6): m = np.where(np.abs(B) > a, 1.5, .5); a = (np.abs(B) * m).sum(-1, keepdims=True) / (m * m).sum(-1, keepdims=True)
    rs = a.max(1, keepdims=True) / 255; s8 = np.rint(a / rs); a = s8 * rs; q = np.where(B >= 0, np.where(B > a, 3, 2), np.where(-B > a, 0, 1))
    il16(pack(q, 2).reshape(n_out, -1)).tofile(f"d/{name}.q2"); il16(s8[..., 0].astype(np.uint8)).tofile(f"d/{name}.s2"); rs[:, 0, 0].astype(np.float32).tofile(f"d/{name}.rs")
    R = (B - a * (q - 1.5)).reshape(n_out, n_in); rc = np.sqrt((R ** 2).mean(1)); V = (R / rc[:, None]).T
    qc, cs = fit(V, -8, 7.5, .5, np.abs(V).max(1, keepdims=True)); pack(qc + 8, 4).tofile(f"d/{name}.r4"); cs[:, 0].astype(np.float32).tofile(f"d/{name}.cs")
    rc.astype(np.float32).tofile(f"d/{name}.rc"); np.linalg.norm(R, axis=0).astype(np.float32).tofile(f"d/{name}.cn")
X = np.load("d/x.npz")
for l in L:
    for p in ("gate_proj", "up_proj", "down_proj"):
        W = f.get_tensor(f"model.layers.{l}.mlp.{p}.weight").float().numpy(); k = f"{l}.{p}"; mat(k, W); x = X[k].astype(np.float32); x.tofile(f"d/{k}.x"); (W @ x).astype(np.float32).tofile(f"d/{k}.y"); print(k, W.shape, flush=True)
