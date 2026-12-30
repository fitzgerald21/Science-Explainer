"""Kokoro-82M narration -> one wav per cue. usage: tts.py <model_dir> <out_dir> <part> <nparts> [cue ids...]"""
import sys, os, re, soundfile as sf
from kokoro_onnx import Kokoro
from misaki import en
from script import SCRIPT
from phon import PH
md, out, part, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
only = sys.argv[5:]
os.makedirs(out, exist_ok=True)
VOICE, SPEED = "af_heart", 0.96
k = Kokoro(f"{md}/kokoro-v1.0.onnx", f"{md}/voices-v1.0.bin")
g2p = en.G2P(trf=False, british=False, fallback=None)
rx = re.compile(r"(?<![\w])(" + "|".join(sorted(map(re.escape, PH), key=len, reverse=True)) + r")(?![\w])")
cues = [c for s in SCRIPT for c in s[1] if c[1] and (not only or c[0] in only)]
for i, (cid, text, _) in enumerate(cues):
    if i % n != part: continue
    ph, _t = g2p(rx.sub(lambda m: f"[{m[1]}](/{PH[m[1]]}/)", text))
    if "❓" in ph: print("UNKNOWN", cid, ph)
    a, sr = k.create(ph, voice=VOICE, speed=SPEED, is_phonemes=True, trim=True)
    sf.write(f"{out}/{cid}.wav", a, sr)
    print(cid, round(len(a)/sr,2), flush=True)
