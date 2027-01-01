"""Sheets for the blind reading of replies to questions about texts of 60000 and 120000 tokens, from long/replies.txt (gpu/long_texts.sh).
usage: mkjudge120.py NAME TEXT,TEXT... WAY/WHO WAY/WHO...     e.g. mkjudge120.py blocks t120_1,t60_1 batch/exact all/b0.25
Every item: the reply after normal reading as reference and, shuffled and unlabelled: the named ones, the reference again, and the last named one again.
Two readers, two different models (REQ-0023), each with a sheet in an order of its own: long/NAME_sheet1_TEXT.txt, long/NAME_sheet2_TEXT.txt.
The keys are in long/NAME_key.json. A reader gets a folder with nothing but the sheet and the documents of the text, to check the answer about the whole
text: FOLDERS=DIR makes them, DIR/TEXT_reader1 and DIR/TEXT_reader2."""
import json, os, random, re, subprocess, sys; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER", "Qwen/Qwen2.5-7B-Instruct-1M")); name, texts, ways = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]; R = {}
for l in open("long/replies.txt"):
    m = re.match(r"(t\d+) (\d) (\S+) (exact|b[\d.]+w?) (\d+) \d+ [\d.]+ \d+ \d+ \|(.*)", l)
    if m: R[f"{m[1]}_{m[2]}", int(m[5]), f"{m[3]}/{m[4]}"] = tok.decode([int(x) for x in m[6].split()], skip_special_tokens=True).strip()
key = {}
for t in texts:
    items = [m for m in json.load(open("long120.json")) if m["text"] == t]; key[t] = [dict(kind=m["kind"], order=[]) for m in items]
    for reader in (1, 2):
        out, rng = "", random.Random(f"{name} {t} {reader}")
        for i, m in enumerate(items):
            need = ["a subject that is in the documents, with a detail about it that is right"] * 5 if m["kind"] == "whole" else m["need"]
            o = ways + ["all/exact", "again"]; rng.shuffle(o); key[t][i]["order"].append(o); g = lambda w: R[t, i, ways[-1] if w == "again" else w]
            out += f"\n\n######## ITEM {i + 1}\n\n[WHAT THE LONG TEXT SAID]\n{m['fact']}\n\n[QUESTION, after the long text]\n{m['q']}\n\n[WHAT A RIGHT ANSWER NEEDS]\n{'; '.join(need)}\n\n[REFERENCE]\n{g('all/exact')}\n"
            for l, w in zip("ABCDEFGHIJKL", o): out += f"\n[{l}]\n{g(w)}\n"
        open(f"long/{name}_sheet{reader}_{t}.txt", "w").write(out)
        if "FOLDERS" in os.environ:
            d = f"{os.environ['FOLDERS']}/{t}_reader{reader}"; os.makedirs(d + "/documents", exist_ok=True); open(d + "/sheet.txt", "w").write(out)
            for f in items[-1]["fact"].split(": ", 1)[1].split(", "):
                text = subprocess.run(["git", "-C", os.environ.get("LLAMA_CPP", "../llama.cpp"), "show", "551ee81:" + f], capture_output=True, text=True, check=True).stdout
                open(f"{d}/documents/{f.replace('/', '__')}", "w").write(text)
    print(t, len(items), "items,", len(ways) + 2, "replies each,", len(out), "characters")
json.dump(key, open(f"long/{name}_key.json", "w"), indent=1)
