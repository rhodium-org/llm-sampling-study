"""Every published file of scores has the instructions its reader got, in readers.md (study REQ-0027). usage: test_readers.py"""
import glob, os, re
text = open("readers.md").read(); parts = re.split(r"\n(?=## \d)", text)[1:]; rows = []
for p in parts:
    head, told = p.split("```text\n")[0], p.split("```text\n")[1]; rows += re.findall(r"^\| `(.+?)` \| `(.+?)` \| (Claude \w+ [\d.]+) \|", head, re.M)
    assert re.search(r'meaning"?:? .*?\b2 = .*?\b1 = .*?\b0 = ', told, re.S), ("no scale for meaning", head[:60])
have = {f.replace(os.sep, "/") for g in ("judge*/scores.json", "judge*/*_reader*.json", "reading/reader?.json", "long/*_reader*.json") for f in glob.glob(g)}; named = [b for _, b, _ in rows]
assert len(named) == len(set(named)) and set(named) == have, ("on one side only", sorted(set(named) ^ have))
assert all(os.path.exists(a) for a, _, _ in rows), "a sheet is missing"
assert not re.search(r"/(home|Users|tmp)/|[A-Z]:\\", text), "the name of a folder"
print(f"ok: {len(named)} files of scores, {len(parts)} instructions, {len({m for *_, m in rows})} models")
