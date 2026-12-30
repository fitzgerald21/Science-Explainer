"""render.py still <t,t,..> [w h ss] | range <f0> <f1> <step> <dir> [w h ss]"""
import sys, os, time, importlib, numpy as np
from timeline import *; from gfx import *; from overlay import O
MODS = ["sc_cells", "sc_gene", "sc_ribo", "sc_iron", "sc_heme", "sc_hb"]
FN = {}
for m in MODS:
    try: mod = importlib.import_module(m)
    except ModuleNotFoundError as e:
        if m not in str(e): raise
        continue
    FN.update({k[3:]: v for k, v in vars(mod).items() if k.startswith("sc_")})
XF = .45
_m0 = W("v5", "nucleus"); _tr = W("f5", "ribosomes"); DISS = [("vessel", _m0-1.4, _m0-.6), ("fill", _tr+3.2, _tr+4.2)]
def one(F, name, t):
    for n, a, b in DISS:
        if n == name and a < t < b:
            im = []
            for v in (False, True): SOLID[0] = v; ov = []; FN[name](F, t, ov.append); im.append(F.end().astype(float))
            SOLID[0] = None; k = float(ss(a, b, t)); return (im[0]*(1-k)+im[1]*k+.5).astype(np.uint8), ov
    ov = []; FN[name](F, t, ov.append); return F.end(), ov
def frame(F, t):
    act = [(n, a, b) for n, a, b in SCENES if a-XF <= t < b+XF and n in FN]
    if not act: return np.zeros((F.H, F.W, 4), np.uint8)+np.array([0, 0, 0, 255], np.uint8)
    img = ovs = None
    for n, a, b in act:
        k = 1. if a <= 0 else float(ss(a-XF, a+XF, t)); im, ov = one(F, n, t); snap = (F.eye.copy(), F.fwd.copy(), F.r.copy(), F.u.copy(), F.F); 
        o = O(im)
        for fn in ov: fn(o)
        o.surf.flushAndSubmit() if hasattr(o.surf, "flushAndSubmit") else None
        img = im if img is None else (img*(1-k)+im*k+.5).astype(np.uint8)
    o = O(img); o.fade(1-ss(0, 1.3, t)); o.fade(ss(END-1.6, END-.2, t)); return img
if __name__ == "__main__":
    from PIL import Image
    m = sys.argv[1]; a = sys.argv[2:]
    if m == "still":
        w, h, s = map(int, a[1:4]) if len(a) > 3 else (960, 540, 2); F = Frame(w, h, s)
        for t in a[0].split(","):
            t0 = time.time(); im = frame(F, float(eval(t))); Image.fromarray(im[..., :3]).save(f"{os.environ.get('OUT', '.')}/s_{float(eval(t)):07.2f}.png"); print(t, round(time.time()-t0, 2), L.nsph(), flush=True)
    else:
        f0, f1, st, d = int(a[0]), int(a[1]), int(a[2]), a[3]; w, h, s = map(int, a[4:7]) if len(a) > 6 else (1920, 1080, 2); F = Frame(w, h, s); os.makedirs(d, exist_ok=True)
        for i in range(f0, f1, st):
            p = f"{d}/{i:06d}.jpg"
            if os.path.exists(p): continue
            im = frame(F, i/FPS); Image.fromarray(im[..., :3]).save(p+".tmp", "JPEG", quality=96, subsampling=0); os.replace(p+".tmp", p)
