import json
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("model-15"); P=json.load(open("prompts.json"))[::2]; R=json.load(open("rep15_ref.json")); n=0
with open("tok15.txt","w") as f:
    for p,r in zip(P,R):
        a=tok(tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True))["input_ids"]; b=tok(r)["input_ids"]; n+=len(b)
        f.write(" ".join(map(str,[len(a)]+a+b))+"\n")
print("reply tokens",n); print(R[0][:200])
