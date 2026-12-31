import json, subprocess, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("model-15"); out = []
for p in json.load(open("prompts.json"))[::2]:
    t = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    r = subprocess.run(["../llama.cpp/build/bin/llama-completion", "-m", sys.argv[2], "-p", t, "-n", "96", "-t", "4", "--temp", "0", "--repeat-penalty", "1.0", "-no-cnv", "--no-display-prompt", "--output-elim", sys.argv[3]], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    if r.returncode: sys.exit(r.stderr[-500:])
    out.append(r.stdout.replace("[end of text]", "").strip())
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
