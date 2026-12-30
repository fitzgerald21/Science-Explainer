"""Word timings for each cue (faster-whisper) -> words.json; prints transcript to check pronunciation."""
import sys, json, numpy as np, soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from script import SCRIPT
vo = sys.argv[1]; dst = sys.argv[2]
m = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=3)
d = {}
for s in SCRIPT:
    for cid, text, _ in s[1]:
        if not text: continue
        a, sr = sf.read(f"{vo}/{cid}.wav"); a = resample_poly(a, 2, 3).astype(np.float32)  # 24k -> 16k
        seg, _i = m.transcribe(a, word_timestamps=True, beam_size=1)
        w = [(x.word.strip(), round(x.start,2), round(x.end,2)) for g in seg for x in g.words]
        d[cid] = w; print(cid, " ".join(x[0] for x in w), flush=True)
json.dump(d, open(dst, "w"))
