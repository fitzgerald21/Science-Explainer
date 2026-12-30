"""Shared models: hemoglobin, membranes, cells, crowds."""
from mol import *
CO = dict(alpha="#cf3a30", beta="#eda27c", heme="#b01010", iron="#ffc45a", memb="#3f9a94", tail="#e6d9a2", dnaA="#8fc7ff", dnaB="#d7ecff", rna="#ffd75e", exon="#ffcf4a", intron="#6f86b8", ls="#5f7fd1", ss="#59b9c9", trna="#ff7fb0", mito="#ff8a4c", nuc="#7f6bd8", epo="#ffd75e", tf="#63c56b", tfr="#4f8fe0", ahsp="#8a6be0", pol="#5a6fd0")
_c = {}
def memo(fn):
    def g(*a):
        k = (fn.__name__,)+a
        if k not in _c: _c[k] = fn(*a)
        return _c[k]
    return g
AL = lambda d: np.isin(d["ch"], ["A", "C"])
def hbdata(code="2DN2"):
    def fn():
        d = load("2DN2", het=True); d["x"] = d["x"]-d["x"][d["res"] != "HEM"].mean(0)
        U, _, Vt = np.linalg.svd(d["x"]-d["x"].mean(0), full_matrices=False); R = Vt if np.linalg.det(Vt) > 0 else Vt*[[1], [1], [-1]]; d["x"] = d["x"]@R.T; return d
    return cached("hb", fn)
def hbcol(d):
    c = np.where(AL(d)[:, None], tone(d, CO["alpha"]), tone(d, CO["beta"])); h = d["res"] == "HEM"; c[h] = C(CO["heme"]); c[d["el"] == "FE"] = C(CO["iron"]); return c
@memo
def hb(): d = hbdata(); return Model(d["x"], d["r"], hbcol(d))
@memo
def hblo(): d = coarse(hbdata()); return Model(d["x"], d["r"], hbcol(d))
@memo
def hbvlo():
    d = coarse(hbdata()); k = d["seq"]//5+1000*np.unique(d["ch"], return_inverse=True)[1]; _, iv = np.unique(k, return_inverse=True); n = np.bincount(iv); x = np.stack([np.bincount(iv, d["x"][:, i]) for i in range(3)], 1)/n[:, None]
    c = hbcol(d); c = np.stack([np.bincount(iv, c[:, i]) for i in range(3)], 1)/n[:, None]; return Model(x, .52, c)
def lod(f, models, q, dists):
    d = np.linalg.norm(q[:, 9:12]-f.eye, axis=1); lo = 0.
    for m, hi in zip(models, list(dists)+[1e9]): f.draw(m, q[(d >= lo) & (d < hi)]); lo = hi
@memo
def prot(code, chains=None, color="#8890c0", lo=True, center=True):
    d = cached(f"{code}_{chains}", lambda: load(code, list(chains) if chains else None)); d = dict(d); 
    if lo: d = coarse(d)
    if center: d["x"] = d["x"]-d["x"].mean(0)
    return Model(d["x"], d["r"], tone(d, color, .14))
ENZ = ["6HRH", "1E51", "5M7F", "1JR2", "1URO", "2AEX", "3NKS"]
def crowd(f, t, c, box, n=90, seed=5, cols=("#4b5a92", "#5b4f94", "#3f6f8f", "#6b4f86"), hole=8, spin=.15, drift=.35, axis=None):
    """soft out-of-focus proteins filling the background; `hole` keeps the action clear"""
    r = np.random.default_rng(seed); P = r.uniform(-1, 1, (n, 3))*box; ph = r.uniform(0, 6.28, (n, 3)); ax = r.normal(size=(n, 3)); P = P+drift*np.sin(t*.5+ph); d = P.copy()
    if axis is not None: d[:, axis] = 0
    k = np.linalg.norm(d, axis=1) > hole; q = inst(P+np.asarray(c), rotfield(ax, ph[:, 0]+t*spin))
    for i, e in enumerate(ENZ): 
        s = k & (np.arange(n) % len(ENZ) == i); f.draw(prot(e, None, cols[i % len(cols)]), q[s], 0)
# ---- meshes
def grid(nu, nv):  # sphere-topology grid
    th = np.linspace(0, np.pi, nv); ph = np.linspace(0, 2*np.pi, nu, endpoint=False); T, P = np.meshgrid(th, ph, indexing="ij"); i = np.arange(nv-1)[:, None]*nu; j = np.arange(nu)[None]; k = (j+1) % nu
    a, b, c, d = (i+j).ravel(), (i+k).ravel(), (i+nu+j).ravel(), (i+nu+k).ravel(); return T.ravel(), P.ravel(), np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
def vnorm(v, f):
    n = np.zeros_like(v); fn = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    for i in range(3): 
        for k in range(3): n[:, k] += np.bincount(f[:, i], fn[:, k], len(v))
    return nrm(n)
GT, GP, GF = grid(72, 48); GS = np.stack([np.sin(GT)*np.cos(GP), np.cos(GT), np.sin(GT)*np.sin(GP)], 1)
def rbc_verts(w=1., R=3.91, Rs=3.4, dent=1.):
    """w=1: measured biconcave disc (Evans & Fung), w=0: sphere"""
    x = np.sin(GT); h = .5*np.sqrt(np.maximum(1-x*x, 0))*(.81+7.83*x*x-4.39*x**4); s = np.sign(np.cos(GT)); d = np.stack([R*x*np.cos(GP), s*h, R*x*np.sin(GP)], 1); return d*w+GS*Rs*(1-w)
def lump(v, amp, fr, seed=0., t=0.):
    n = nrm(v); a = sum(np.sin(fr*(n@k)*m+seed*3.1+i*2+t*(.6+.2*i))/m**.7 for i, (k, m) in enumerate(zip(nrm(np.array([[1, .3, .2], [-.4, 1, .1], [.2, -.5, 1], [.8, .7, -.5], [-.6, .4, .9]])), (1, 1.3, 1.7, 2.3, 3.1)))); return v*(1+amp*a/2.5)[:, None]
def dynmesh(v, f=None, c=(1, 1, 1), key="dyn"):
    f = GF if f is None else f; n = vnorm(v, f)
    if key in _c: return _c[key].set(v, n, f, c)
    _c[key] = Mesh(v, n, f, c); return _c[key]
@memo
def rbcmesh(): v = rbc_verts(); return Mesh(v, vnorm(v, GF), GF)
@memo
def ball(seed=0, amp=.0, fr=2.): v = lump(GS.copy(), amp, fr, seed); return Mesh(v, vnorm(v, GF), GF)
@memo
def mitomesh(seed=0):
    x = GS.copy(); z = x[:, 1]; r = np.sqrt(np.maximum(1-np.abs(z)**3.5, 0)); a = np.arctan2(x[:, 2], x[:, 0]); L_ = 1.25; v = np.stack([r*.36*np.cos(a)+.22*np.sin(z*1.7+seed), z*L_, r*.36*np.sin(a)+.1*np.cos(z*2+seed)], 1); v = v*(1+.05*np.sin(z*14+seed))[:, None]*[1, 1, 1]; return Mesh(v, vnorm(v, GF), GF)
def tube(P, r, nu=48, inward=False, bump=0., seed=0):
    P = np.asarray(P, float); T = nrm(np.gradient(P, axis=0)); N = nrm(np.cross(T, [0, 1, .01])); B = np.cross(T, N); a = np.linspace(0, 2*np.pi, nu, endpoint=False); rr = np.broadcast_to(r, (len(P),))[:, None]*np.ones(nu)
    if bump: i = np.arange(len(P))[:, None]; rr = rr*(1+bump*(np.sin(a*5+i*.55+2*np.sin(i*.13))*np.sin(i*.31+3*np.sin(a*2))))
    v = (P[:, None]+rr[..., None]*(np.cos(a)[None, :, None]*N[:, None]+np.sin(a)[None, :, None]*B[:, None])).reshape(-1, 3); i = np.arange(len(P)-1)[:, None]*nu; j = np.arange(nu)[None]; k = (j+1) % nu
    A_, B_, C_, D_ = (i+j).ravel(), (i+k).ravel(), (i+nu+j).ravel(), (i+nu+k).ravel(); f = np.concatenate([np.stack([A_, C_, B_], 1), np.stack([B_, C_, D_], 1)]); return v, vnorm(v, f), f
# ---- cell rig (micrometres)
def cell(f, t, pos=(0, 0, 0), R=6.2, shape=0., red=0., nuc=1., nucR=.62, mito=1., ribo=1., R3=None, ghost=.05, edge=.95, seed=1, nucpos=(0, 0, 0), glow=0., memb=None, solid=False):
    """shape 0 sphere .. 1 biconcave disc; nuc/mito/ribo 0..1 = how much of each is still there"""
    pos = np.asarray(pos, float); R3 = np.eye(3) if R3 is None else R3; mc = C(memb) if memb is not None else lerp(C("#7f86d8"), C("#d81f1a"), red); r = np.random.default_rng(seed); nuR = R*nucR
    if nuc > .01: f.mesh(ball(3, .035, 4.), pos+R3@np.asarray(nucpos), R3, nuR*nuc**.35, lerp(C("#5a46b8"), C("#3b2768"), red), 1, bump=.16, bf=4., em=.12)
    for i in range(int(16)):
        a, b = r.uniform(0, 6.28), r.uniform(-1, 1); k = R*r.uniform(.72, .82); p = np.array([np.sqrt(1-b*b)*np.cos(a), b, np.sqrt(1-b*b)*np.sin(a)])*k; RR = randrot(r, 1)[0]; g = clamp(mito*16-i)
        if shape > 0: x = np.array([p[0]*.8, p[1]*.16, p[2]*.8]); p = lerp(p, x, shape)
        if g > .01: f.mesh(mitomesh(i % 4), pos+R3@(p+.15*np.sin(t*.7+i*np.array([1, 2, 3]))), R3@RR, R*.155*g**.5, C(CO["mito"]), 1, em=.25*g+glow, bump=.12, bf=9)
    n = 900; u = nrm(r.normal(size=(n, 3)))*(R*r.uniform(.66, .95, n)**(1))[:, None]; keep = r.uniform(size=n) < ribo
    if shape > 0: u = u*lerp(np.ones(3), np.array([.85, .17, .85]), shape)
    q = u[keep]+.06*np.sin(t*1.3+r.uniform(0, 6, (n, 3))[keep])
    if len(q): f.draw(dotm(), inst(pos+q@R3.T, s=R*.0135, tint=lerp(C("#9fd8ff"), C("#ff9d7a"), red*.6), mix=1, em=.35), 0)
    v = rbc_verts(shape, 3.91*lerp(1., 1., shape), R); v = lump(v, .018*(1-shape), 2.2, seed, t*.5); m = dynmesh(v, key=f"cell{seed}")
    if solid: f.mesh(m, pos, R3, 1, mc, 1, bump=.1, bf=1.5)
    else: f.mesh(m, pos, R3, 1, mc, 1, ghost=ghost*.5+.16*red**1.5, edge=edge, pw=lerp(3.6, 2.4, red), em=.35)
@memo
def dotm(): return Model([[0, 0, 0]], 1., (1, 1, 1))
def dust(f, t, c, box, n=140, r=.05, col=(.25, .35, .6), seed=9, v=(0, .05, 0)):
    g = np.random.default_rng(seed); P = g.uniform(-1, 1, (n, 3)); b = np.asarray(box, float); P = (P*b+np.asarray(v)*t+.03*b*np.sin(t*.4+P*30)+b) % (2*b)-b; f.spr(P+np.asarray(c), r*g.uniform(.4, 1.4, n), np.asarray(col)*g.uniform(.3, 1., (n, 1)))
