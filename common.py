"""Shared pieces: model, text, Hadamard transform. Counts are multiply-adds, never wall-clock."""
import os, torch
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA = os.environ.get("LLAMA_CPP", os.path.join(HERE, "..", "llama.cpp"))      # a checkout of github.com/rhodium-org/llama.cpp
DOCS = ("autoparser", "build", "docker", "function-calling", "moe-cache", "speculative")   # public text: llama.cpp's own documentation

def passage(name): return open(os.path.join(LLAMA, "docs", name + ".md")).read()[3000:9000]

def load(threads=4):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    p = os.path.join(HERE, "model")
    return (AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32).eval(),
            AutoTokenizer.from_pretrained(p))

def batches(tok, length=192):
    """one passage from each document, skipping its introduction"""
    return torch.stack([torch.tensor(tok(passage(d))["input_ids"][:length]) for d in DOCS])

def fwht(x):
    """Orthonormal fast Walsh-Hadamard transform over the last axis (a power of two)."""
    n = x.shape[-1]; assert n & (n - 1) == 0; h = 1; shape = x.shape
    while h < n:
        x = x.reshape(*shape[:-1], n // (2 * h), 2, h)
        x = torch.stack((x[..., 0, :] + x[..., 1, :], x[..., 0, :] - x[..., 1, :]), -2).reshape(shape)
        h *= 2
    return x / n ** 0.5

def rotate(x, signs):
    """Random signs then Hadamard, zero-padding to a power of two: keeps dot products, spreads energy."""
    pad = torch.zeros(*x.shape[:-1], signs.numel() - x.shape[-1])
    return fwht(torch.cat((x, pad), -1) * signs)

def r_c(r_b): return 1 / (2 - r_b)                      # thesis EQ 5.34
def r_c_optimist(r_b, i): return (1 + i * r_b) / (2 + i - r_b)   # thesis appendix
