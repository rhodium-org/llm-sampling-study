"""Four conversations close to the model's limit of 32768 tokens: a fact at the start, about 30000 tokens of documentation, then a question
that needs the fact. Writes longc.txt and longc.json in the format of mklong.py."""
import json, os; from transformers import AutoTokenizer
L = os.environ.get("LLAMA_CPP", "../llama.cpp"); tok = AutoTokenizer.from_pretrained("model-15"); rd = lambda n: open(f"{L}/docs/{n}.md").read()
SETS = [["build", "autoparser", "docker"], ["speculative", "function-calling", "ops", "moe-cache", "multi-gpu", "build-s390x"], ["autoparser", "speculative", "function-calling", "docker"], ["build", "speculative", "moe-cache", "multi-gpu"]]
C = [("Before we start: my sister Nadia gets married on 8 June in Porto, the dress code is blue, and I have to give a speech of four minutes.",
      "Now write a short message to my friend about the wedding: whose it is, when and where, the dress code, and what I have to do.", ["sister Nadia", "8 June", "Porto", "blue", "four-minute speech"]),
     ("Some background: I look after a greenhouse with 35 tomato plants. The heating fails below 6 degrees, and the spare key is under the yellow pot.",
      "I'm away next week. Write a note to the neighbour who looks after my greenhouse: what is in it, what to watch for, and where the key is.", ["35 tomato plants", "heating fails below 6 degrees", "under the yellow pot"]),
     ("Our choir sings on 19 December at 7 pm in St Anne's church. Tickets cost 12 pounds, and children under ten get in free.",
      "Please write a short notice for the village newsletter about our concert, with date, time, place and prices.", ["19 December", "7 pm", "St Anne's church", "12 pounds", "under ten free"]),
     ("My grandfather Tomas is 81, he takes a water tablet at 8 every morning, he is allergic to penicillin, and his doctor is Dr Lindqvist.",
      "Write a short card for the ambulance crew with my grandfather's name, age, medicine, allergy and doctor.", ["Tomas", "81", "water tablet at 8", "allergic to penicillin", "Dr Lindqvist"])]
out, meta = open("longc.txt", "w"), []
for (fact, q, need), docs in zip(C, SETS):
    text = "\n\n".join(rd(d) for d in docs); lo, hi = 0, len(text)
    def build(n): 
        m = [{"role": "user", "content": fact}, {"role": "assistant", "content": "Thank you, I'll keep that in mind. What would you like to do next?"},
             {"role": "user", "content": "Please read these documents, I may ask about them later.\n\n" + text[:n]}, {"role": "assistant", "content": "I have read them. They describe the options, how to set them up and some examples."}, {"role": "user", "content": q}]
        return tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))["input_ids"]
    while hi - lo > 200:                                    # the longest text that keeps the conversation at 30000 tokens
        mid = (lo + hi) // 2
        if len(build(mid)) <= 30000: lo = mid
        else: hi = mid
    ids = build(lo); print(len(ids), *ids, file=out); meta.append(dict(fact=fact, q=q, need=need, tokens=len(ids))); print(len(ids), "tokens,", lo, "of", len(text), "characters")
json.dump(meta, open("longc.json", "w"), indent=1)
