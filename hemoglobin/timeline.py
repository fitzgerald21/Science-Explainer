"""Every visual is keyed to the narration: A(cue)=start, Z(cue)=end, W(cue, word, nth)=when a word is spoken."""
import json, os, wave
from script import SCRIPT
H = os.path.dirname(os.path.abspath(__file__)); VO = os.environ.get("VO_DIR", os.path.join(H, "vo"))
WORDS = json.load(open(os.path.join(H, "words.json"))); FPS = 30
CUE, SCENES = {}, []; t = 1.2
for name, cues in SCRIPT:
    t0 = t
    for cid, text, pause in cues:
        d = 0.
        if text: w = wave.open(f"{VO}/{cid}.wav"); d = w.getnframes()/w.getframerate()
        CUE[cid] = (t, t+d); t += d+pause
    SCENES.append((name, t0, t))
SCENES[0] = (SCENES[0][0], 0., SCENES[0][2]); END = t
A = lambda c: CUE[c][0]
Z = lambda c: CUE[c][1]
def W(c, word, nth=0):
    m = [w for w in WORDS[c] if word.lower() in w[0].lower()]; assert len(m) > nth, (c, word, WORDS[c]); return CUE[c][0]+m[nth][1]
SC = {n: (a, b) for n, a, b in SCENES}
if __name__ == "__main__":
    for s in SCENES: print(s)
    print(END)
