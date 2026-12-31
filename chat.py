import json, os, torch
from common import HERE
from transformers import AutoModelForCausalLM, AutoTokenizer
def load(threads):
    torch.set_num_threads(threads); d = os.path.join(HERE, "model-it")
    return AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval(), AutoTokenizer.from_pretrained(d, padding_side="left")
def template(tok, p): return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
def reply_ids(tok, prompts, replies):
    """(token ids, index where the reply starts) for each conversation"""
    out = []
    for p, r in zip(json.load(open(prompts)), json.load(open(replies))):
        a = tok(template(tok, p))["input_ids"]; out.append((torch.tensor([a + tok(r)["input_ids"]]), len(a)))
    return out
