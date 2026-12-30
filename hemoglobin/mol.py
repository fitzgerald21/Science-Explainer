"""Structures from the Protein Data Bank -> sphere models (units: nanometres)."""
import os, gzip, numpy as np, gemmi, pickle
from gfx import *
PDB = os.environ.get("PDB_DIR", "pdb")
RAD = dict(C=.17, N=.155, O=.152, S=.18, P=.18, FE=.16)
def load(code, chains=None, het=False, assembly=False):
    st = gemmi.read_structure(f"{PDB}/{code}.cif.gz"); st.setup_entities()
    if assembly: st.transform_to_assembly("1", gemmi.HowToNameCopiedChain.Short)
    X, R, EL, CH, RES, AN, SEQ = [], [], [], [], [], [], []
    for ch in st[0]:
        if chains and ch.name not in chains: continue
        for rs in ch:
            if rs.name == "HOH" or (not het and rs.het_flag == "H" and rs.name not in ("SEP", "MSE")): continue
            for a in rs:
                if a.element.name in ("H", "D") or a.altloc not in ("\0", "A"): continue
                X.append(a.pos.tolist()); EL.append(a.element.name.upper()); R.append(RAD.get(EL[-1], .17)); CH.append(ch.name); RES.append(rs.name); AN.append(a.name); SEQ.append(rs.seqid.num)
    return dict(x=np.array(X)/10, r=np.array(R), el=np.array(EL), ch=np.array(CH), res=np.array(RES), an=np.array(AN), seq=np.array(SEQ))
def cached(key, fn):
    p = f"{PDB}/_{key}.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    d = fn(); pickle.dump(d, open(p+f".{os.getpid()}", "wb")); os.replace(p+f".{os.getpid()}", p); return d
def sub(d, m): return {k: v[m] for k, v in d.items()}
def coarse(d, g=.0, rad=.33):
    """one or two beads per residue: backbone + side chain centroid"""
    key = np.char.add(np.char.add(d["ch"].astype(str), "_"), d["seq"].astype(str)); _, iv = np.unique(key, return_inverse=True); n = iv.max()+1
    big = np.isin(d["res"], ["A", "C", "G", "U", "DA", "DC", "DG", "DT"]) ; bb = np.isin(d["an"], ["N", "CA", "C", "O", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'"])
    g2 = iv*2+bb; cnt = np.bincount(g2, minlength=2*n); ok = cnt > 0; x = np.stack([np.bincount(g2, d["x"][:, i], 2*n) for i in range(3)], 1)[ok]/cnt[ok, None]
    f = np.zeros(2*n, int); f[g2] = np.arange(len(g2)); f = f[ok]; r = rad*(np.clip(cnt[ok], 2, 12)/5.)**.33
    return dict(x=x, r=r, **{k: d[k][f] for k in ("ch", "res", "seq", "an", "el")})
def tone(d, base, var=.10, seed=0):
    """Goodsell-ish: per-element shading of a chain colour plus slight per-residue variation"""
    b = np.broadcast_to(C(base), (len(d["x"]), 3)).copy(); e = d["el"]; m = np.ones(len(b)); m[e == "O"] = .86; m[e == "N"] = .92; m[e == "S"] = 1.1
    h = np.sin(d["seq"]*12.9898+seed)*43758.5453; h = h-np.floor(h); return b*(m*(1+var*(h*2-1)))[:, None]
