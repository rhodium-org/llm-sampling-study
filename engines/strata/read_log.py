"""Numbers of every request from the log of a Strata engine, and nothing else.

Reads three kinds of lines: the timing line of a request ("strata serve: prompt ... tokens"), the count of blocks fetched
from main memory that follows it ("strata serve: KV streaming: ...", counted since the engine started), and "engine
started". Every other line is passed over, so no text of anyone gets into the result.

usage: read_log.py LOG ROWS.json        (LOG may carry the line numbers of grep -n)
"""
import json
import re
import sys

TIMING = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \([\d.]+ tok/s\), "
                    r"(\d+) generated in (\d+) ms \([\d.]+ tok/s\), drafts accepted (\d+) of (\d+),")
FETCHED = re.compile(r"strata serve: KV streaming: [\d.]+% of (\d+) block reads hit VRAM, ([\d.]+) MiB read")
STARTED = re.compile(r"engine started: \S*/engine/(\d+\.\d+\.\d+)-")
NAMES = ("prompt", "reused", "read", "read_ms", "written", "write_ms", "accepted", "drafted")


def rows(lines):
    """One dict per request. `looked` and `mib` are missing where the count cannot be told for this request alone."""
    out, start, version, last, row = [], 0, "?", None, None
    for line in lines:
        text = line.split(":", 1)[1] if line[:1].isdigit() else line
        if m := STARTED.search(text):
            start, version, last, row = start + 1, m[1], None, None
        elif text.startswith("strata serve: prompt ") and (m := TIMING.match(text)):
            if row is not None:             # no count came after the request before: the next one covers both
                last = None
            row = dict(zip(NAMES, map(int, m.groups())), start=start, version=version)
            out.append(row)
        elif text.startswith("strata serve: KV streaming: ") and (m := FETCHED.match(text)):
            now = int(m[1]), float(m[2])
            if row is not None and last is not None and now[0] >= last[0]:
                row["looked"], row["mib"] = now[0] - last[0], round(now[1] - last[1], 1)
            last, row = now, None
    return out


if __name__ == "__main__":
    with open(sys.argv[1], errors="replace") as log:
        found = rows(log)
    with open(sys.argv[2], "w") as f:
        json.dump(found, f)
    print(len(found), "requests,", sum("mib" in r for r in found), "with a count of what was fetched")
