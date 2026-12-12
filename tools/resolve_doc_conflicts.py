#!/usr/bin/env python3
"""Resolve doc merge conflicts: Since lines -> highest D-number side; DECISIONS -> both sides ordered by D-number."""
import re, sys

def dnum(text):
    m = re.findall(r"D-(\d{3})", text)
    return max(map(int, m)) if m else 0

def first_d(text):
    m = re.search(r"### D-(\d{3})", text)
    return int(m.group(1)) if m else 0

for path in sys.argv[1:]:
    src = open(path).read()
    pat = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
    def fix(m):
        a, b = m.group(1), m.group(2)
        if "Since 2026-12-04" in a and "Since 2026-12-04" in b:
            ra = re.search(r"D-323 to D-(\d+)", a); rb = re.search(r"D-323 to D-(\d+)", b)
            return a if int(ra.group(1)) >= int(rb.group(1)) else b
        if "### D-" in a and "### D-" in b:
            parts = sorted([a, b], key=first_d)
            return "".join(p if p.endswith("\n\n") else p + ("\n" if p.endswith("\n") else "\n\n") for p in parts)
        return a + b
    out, n = pat.subn(fix, src)
    open(path, "w").write(out)
    print(path, n, "hunks")
