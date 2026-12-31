"""Chats that test how a long text was read: longe, 8 chats of about 12000 to 28000 tokens with four facts hidden at 15, 40, 65 and 85% of the documents, one of
them only understandable with another one far from it; longf, 4 chats whose question is about everything that was read. Same format as mklong.py."""
import json, os; from transformers import AutoTokenizer
L = os.environ.get("LLAMA_CPP", "../llama.cpp"); tok = AutoTokenizer.from_pretrained("model-15"); rd = lambda n: open(f"{L}/docs/{n}.md").read()
DOCS = [["build", "autoparser"], ["speculative", "function-calling", "docker"], ["autoparser", "ops", "moe-cache"], ["multi-gpu", "build", "speculative"], ["function-calling", "autoparser", "multi-gpu"], ["docker", "speculative", "build"], ["build-s390x", "function-calling", "autoparser"], ["moe-cache", "build", "docker", "speculative"]]
SIZE = [12000, 16000, 20000, 24000, 28000, 14000, 22000, 27000]
E = [ # four facts, the question, what the answer needs. The third fact names the first only by its role
 (["Note from the workshop: the blue crane is operated by Marta Okonjo.", "Note from the workshop: the spare fuses are in locker 17.", "Note from the workshop: the operator of the blue crane is on holiday until 3 September.", "Note from the workshop: the forklift was last serviced on 12 May."],
  "The documents contained four notes from the workshop. Who operates the blue crane, until when is this person away, where are the spare fuses, and when was the forklift last serviced?", ["Marta Okonjo", "3 September", "locker 17", "12 May"]),
 (["Reminder: the museum tour starts at the north gate.", "Reminder: the guide of the tour is called Emil Haas.", "Reminder: the place where the tour starts is closed for repairs on Sundays.", "Reminder: tickets for students cost 4 euros."],
  "There were four reminders in the documents. Where does the museum tour start, on which day is that place closed, what is the guide called, and what do students pay?", ["north gate", "Sundays", "Emil Haas", "4 euros"]),
 (["Internal remark: the test server is named Heron.", "Internal remark: backups are written to the disk in room 204.", "Internal remark: the test server is replaced by a machine named Osprey in March.", "Internal remark: the password policy is reviewed by Lena Brandt."],
  "The documents contained four internal remarks. What is the test server named, what replaces it and when, where are backups written, and who reviews the password policy?", ["Heron", "Osprey in March", "room 204", "Lena Brandt"]),
 (["Garden log: the old pear tree stands next to the well.", "Garden log: the hedge was cut on 9 October.", "Garden log: the tree next to the well has to be felled before winter.", "Garden log: the greenhouse key hangs in the shed."],
  "There were four entries of a garden log in the documents. Which tree has to be felled and by when, where does it stand, when was the hedge cut, and where is the greenhouse key?", ["old pear tree", "before winter", "next to the well", "9 October", "in the shed"]),
 (["Message from the crew: Captain Ilves has the only map.", "Message from the crew: the second boat leaks and must not be used.", "Message from the crew: whoever has the map leaves at six in the morning.", "Message from the crew: the drinking water lasts for eleven days."],
  "The documents contained four messages from the crew. Who has the map, when does this person leave, what is wrong with a boat, and how long does the water last?", ["Captain Ilves", "six in the morning", "second boat leaks", "eleven days"]),
 (["Kitchen note: the plum cake is made by Yusuf.", "Kitchen note: the large oven is broken.", "Kitchen note: the baker of the plum cake needs 30 eggs on Friday.", "Kitchen note: the cold room is set to 4 degrees."],
  "There were four kitchen notes in the documents. Who makes the plum cake, what does this person need and when, what is broken, and to what is the cold room set?", ["Yusuf", "30 eggs on Friday", "large oven", "4 degrees"]),
 (["Entry in the diary: the violin belongs to Clara.", "Entry in the diary: the rehearsal is on Tuesday at 8.", "Entry in the diary: the owner of the violin has moved to Trieste.", "Entry in the diary: the piano must be tuned before the concert."],
  "The documents contained four entries of a diary. Who owns the violin, where has this person moved, when is the rehearsal, and what must be done before the concert?", ["Clara", "Trieste", "Tuesday at 8", "piano tuned"]),
 (["Station notice: the night train leaves from platform 9.", "Station notice: the lost umbrella was handed in by a boy.", "Station notice: the platform of the night train is moved to number 2 from Monday.", "Station notice: the clock in the hall is five minutes slow."],
  "There were four station notices in the documents. From which platform does the night train leave, what changes on Monday, who handed in the umbrella, and what is wrong with the clock?", ["platform 9", "platform 2 from Monday", "a boy", "five minutes slow"])]
F = [(["docker", "speculative", "multi-gpu"], "You have read three documents. For each of them, in the order in which they came, say in one or two sentences what it is about.", ["images of llama.cpp for Docker", "speculative decoding", "several GPUs"]),
     (["moe-cache", "function-calling", "build"], "You have read three documents. For each of them, in the order in which they came, say in one or two sentences what it is about.", ["cache for the experts of MoE models", "function calling", "building llama.cpp"]),
     (["function-calling", "docker", "speculative", "moe-cache"], "Name the subject of each of the four documents you have read, in order, and one detail from each.", ["function calling and a detail", "Docker and a detail", "speculative decoding and a detail", "MoE cache and a detail"]),
     (["build", "multi-gpu", "docker"], "Write a short overview of everything you have read, for somebody who has to decide which part to read first.", ["building", "several GPUs", "Docker"])]
def chat(text, q): return tok(tok.apply_chat_template([{"role": "user", "content": "Please read these documents, I will ask about them later.\n\n" + text}, {"role": "assistant", "content": "I have read them. What would you like to know?"}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))["input_ids"]
def plant(text, facts):
    for s, f in sorted(zip((.15, .4, .65, .85), facts), reverse=True): a = int(len(text) * s); i = max(text.find("\n\n", a, a + 3000), 0) or text.index("\n", a); text = text[:i] + "\n\n" + f + "\n" + text[i:]
    return text
out, meta = open("longe.txt", "w"), []
for (facts, q, need), docs, size in zip(E, DOCS, SIZE):
    full = "\n\n".join(rd(d) for d in docs); lo, hi = 0, len(full)
    while hi - lo > 200:
        m = (lo + hi) // 2; lo, hi = (m, hi) if len(chat(plant(full[:m], facts), q)) <= size else (lo, m)
    ids = chat(plant(full[:lo], facts), q); print(len(ids), *ids, file=out); meta.append(dict(fact=" / ".join(facts), q=q, need=need, tokens=len(ids))); print("longe", len(ids))
json.dump(meta, open("longe.json", "w"), indent=1); out, meta = open("longf.txt", "w"), []
for docs, q, need in F: ids = chat("\n\n".join(rd(d) for d in docs)[:100000], q)[:]; print(len(ids), *ids, file=out); meta.append(dict(fact="(the question is about all of: " + ", ".join(docs) + ")", q=q, need=need, tokens=len(ids))); print("longf", len(ids))
json.dump(meta, open("longf.json", "w"), indent=1)
