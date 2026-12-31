import torch
from common import *
m, tok = load(8); ids = batches(tok)
with torch.no_grad():
    h = m.model(ids).last_hidden_state[:, 32:].reshape(-1, m.config.hidden_size)
W = m.lm_head.weight.detach()[:len(tok)].clone(); W -= W.mean(0)   # centring shifts all logits equally
torch.save({"h": h.clone(), "W": W}, "capture.pt"); print(h.shape, W.shape)
