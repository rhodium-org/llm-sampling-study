"""Sheets for the blind reading, from what replies.sh and reading.sh printed. usage: mksheets.py results/replies.txt [results/reading.txt], writes
judge/NAME_1.txt and NAME_2.txt with their keys, one for each reader: the same replies in another order.
facts: 16 chats of 5000 to 7400 tokens and 4 of 24000 to 30000 whose question needs facts from the first message. docs: 6 questions about a whole
document. reading: 16 chats of 12000 to 30000 tokens that were read in different ways, and in two versions answered with guided blocks. Every item has the reply of the original engine as reference and,
shuffled and unlabelled, the other versions, the reference once more, and one version twice: two readers who do not know which is which score them all."""
import json, os, random, re, sys
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge")

def texts(path):                                            # {(words before "text"..., way, chat): reply}
    r = {}
    for line in open(path):
        m = re.match(r'((?:\S+ )+)text (\S+) (\d+) (".*")$', line)
        if m: r[(*m[1].split(), m[2], m[3])] = json.loads(m[4])
    return r

def sheet(name, *rest):
    for reader in (1, 2): one_sheet(name, reader, *rest)

def one_sheet(name, reader, sets, versions, twice, get, said, need):
    key, out, item = [], "", 0; random.seed("2027" + name + (str(reader) if reader > 1 else ""))
    for s in sets:
        for i, m in enumerate(json.load(open(os.path.join(S, s + ".json")))):
            item += 1; order = versions + ["normal", "again"]; random.shuffle(order); key.append([s, i, order])
            g = lambda v: get(s, twice if v == "again" else v, i).strip()
            out += f"\n\n######## ITEM {item}\n\n[{said}]\n{m['fact']}\n\n[QUESTION]\n{m['q']}\n\n[{need}]\n{'; '.join(m['need'])}\n\n[REFERENCE]\n{g('normal')}\n"
            for letter, v in zip("ABCDEFGHIJ", order): out += f"\n[{letter}]\n{g(v)}\n"
    open(f"{J}/{name}_{reader}.txt", "w").write(out.lstrip()); json.dump(key, open(f"{J}/{name}_{reader}_key.json", "w")); print(name, reader, item, "items of", len(versions) + 2, "replies,", len(out), "characters")

replies = texts(sys.argv[1])
a = lambda s, v, i: replies[s, v, str(i)]
sheet("facts", ["long", "longb", "longc"], ["shared", "b0.25", "b0.125"], "b0.25", a, "SAID AT THE START", "WHAT A RIGHT ANSWER NEEDS")
sheet("docs", ["longd"], ["shared", "b0.25", "b0.125"], "b0.25", a, "ABOUT", "POINTS A COMPLETE ANSWER COVERS")
if len(sys.argv) > 2: reading = texts(sys.argv[2])                          # a version is READ/ANSWERED, without / answered as the original does
if len(sys.argv) > 2: sheet("reading", ["longe", "longf", "longc"], ["shared", "shared+far0", "shared+far1024", "shared+far1024+max16", "shared+far1024+max16+words", "shared+far4096+max16+words", "shared/b0.25", "shared+far4096+max16+words/b0.25"], "shared+far4096+max16+words", lambda s, v, i: reading[s, *(v.split("/") if "/" in v else (v, "normal")), str(i)], "WHAT THE LONG TEXT SAID", "WHAT A RIGHT ANSWER NEEDS")
