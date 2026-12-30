"""SubRip captions from the narration script. usage: captions.py out.srt"""
import sys, re
from timeline import *
from script import SCRIPT
FIX = {"E P O": "EPO", "A L As": "ALAs", "A L A": "ALA", "H R I": "HRI", "gata one": "GATA1", "succinyl CoA": "succinyl-CoA", "polymerase two": "polymerase II", "iron-holding": "iron-holding"}
ts = lambda x: f"{int(x//3600):02d}:{int(x%3600//60):02d}:{int(x%60):02d},{int(round(x%1*1000))%1000:03d}"
out = []
for _, cues in SCRIPT:
    for cid, text, _p in cues:
        if not text: continue
        for a, b in FIX.items(): text = text.replace(a, b)
        parts = []
        for s in re.split(r"(?<=[.?!])\s+", text):
            w = s.split(); cur = ""
            for x in w:
                if len(cur)+len(x) > 78 or (len(cur) > 46 and cur.endswith(",")): parts.append(cur); cur = x
                else: cur = (cur+" "+x).strip()
            if cur: parts.append(cur)
        m = []
        for p in parts:
            if m and len(m[-1])+len(p) < 60: m[-1] += " "+p
            else: m.append(p)
        a, z = CUE[cid]; tot = sum(map(len, m)); c = a
        for p in m:
            d = (z-a)*len(p)/tot; q = p
            if len(p) > 42: k = min((i for i, ch in enumerate(p) if ch == " "), key=lambda i: abs(i-len(p)/2)); q = p[:k]+"\n"+p[k+1:]
            out.append((c, c+d, q)); c += d
open(sys.argv[1], "w").write("\n".join(f"{i+1}\n{ts(a)} --> {ts(b)}\n{q}\n" for i, (a, b, q) in enumerate(out))); print(len(out), "captions")
