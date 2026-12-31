"""Conversations whose last question needs the whole document or a long answer, where attention is spread out: the hard case for reading only
part of the past. About 6000 tokens each. Writes longd.txt and longd.json; 'need' lists what a complete answer covers."""
import json, os; from transformers import AutoTokenizer
L = os.environ.get("LLAMA_CPP", "../llama.cpp"); tok = AutoTokenizer.from_pretrained("model-15"); rd = lambda n: open(f"{L}/docs/{n}.md").read()
C = [("docker", 0, "Summarise the whole document in one paragraph for somebody who has never used it.", ["images for llama.cpp", "variants such as full, light and server", "how to run them", "GPU support", "building locally"]),
     ("multi-gpu", 0, "Give me the main points of this document as a list, from beginning to end.", ["ways to split a model", "layer split", "row or tensor split", "options to choose devices", "limits or advice"]),
     ("moe-cache", 0, "Explain to a colleague what this document is about and when they should use what it describes.", ["mixture of experts", "cache of experts", "memory saved on the GPU", "settings", "when it helps"]),
     ("function-calling", 0, "Which models and formats does this document name? List as many as you can.", ["Llama 3", "Functionary", "Hermes", "Mistral", "Command R", "DeepSeek R1"]),
     ("speculative", 0, "Write a summary of this document with one sentence for every method it describes.", ["draft model", "n-gram methods", "lookup in the text", "options", "statistics or how to judge it"]),
     ("build", 0, "Write a guide in your own words for a beginner: which ways of building are described and for which hardware is each?", ["CPU", "CUDA", "Vulkan", "Metal", "BLAS or others"])]
out, meta = open("longd.txt", "w"), []
for name, a, q, need in C:
    m = [{"role": "user", "content": "Please read this document.\n\n" + rd(name)[a:a + 22000]}, {"role": "assistant", "content": "I have read it. What would you like to know?"}, {"role": "user", "content": q}]
    ids = tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))["input_ids"]; print(len(ids), *ids, file=out)
    meta.append(dict(fact="(no fact: the question is about the whole document '" + name + "')", q=q, need=need, tokens=len(ids))); print(name, len(ids))
json.dump(meta, open("longd.json", "w"), indent=1)
