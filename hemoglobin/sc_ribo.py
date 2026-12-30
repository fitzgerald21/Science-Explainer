"""Translation on the human ribosome (PDB 5AJ0) and folding of the globin chain. Units: nanometres."""
from assets import *
from timeline import *
from sc_gene import rnabeads, dyn, rigid, BASES
CYT = dict(fog=(.045, .018, .05), fog0=40, fog1=170, bg_top=(.03, .016, .055), bg_bot=(.055, .018, .045), glowc=(.16, .07, .16), glowr=.55, amb_hi=(.6, .58, .78), amb_lo=(.27, .17, .28), rimc=(.9, .7, 1.), ao_r=1.6, spec=.3)
def _prep():
    from scipy.ndimage import distance_transform_edt; from skimage.graph import route_through_array
    d = load("5AJ0"); c0 = d["x"].mean(0); d["x"] = d["x"]-c0; small = np.char.startswith(d["ch"].astype(str), "B"); t = {k: np.char.equal(d["ch"].astype(str), v) for k, v in dict(P="Bv", E="Bw", M="Bx").items()}; anyt = t["P"] | t["E"] | t["M"]
    nasc = d["ch"] == "By"; large = ~small & ~anyt & ~nasc; small = small & ~anyt & ~nasc; P = sub(d, t["P"]); 
    q = load("4V5D", ["AV", "AW", "AY"]); g = lambda c: {s: q["x"][(q["ch"] == c) & (q["seq"] == s) & (q["an"] == "P")][0] for s in range(2, 75) if ((q["ch"] == c) & (q["seq"] == s) & (q["an"] == "P")).any()}; V, W_, Y = g("AV"), g("AW"), g("AY"); hp = {s: P["x"][(P["seq"] == s) & (P["an"] == "P")][0] for s in range(2, 75) if ((P["seq"] == s) & (P["an"] == "P")).any()}
    k = [s for s in hp if s in V and s in Y and s in W_]; st = lambda D: np.stack([D[s] for s in k]); R0, t0 = rigid(st(V), st(hp)); RA, tA = rigid(st(hp), st(Y)@R0.T+t0); RE, tE = rigid(st(hp), st(W_)@R0.T+t0)
    cca = P["x"][(P["seq"] == P["seq"].max())].mean(0); L_ = d["x"][large]; lc = L_.mean(0); h = .25; lo = L_.min(0)-1; n = np.ceil((L_.max(0)+1-lo)/h).astype(int); occ = np.ones(n, bool); ii = ((L_-lo)/h).astype(int); occ[ii[:, 0], ii[:, 1], ii[:, 2]] = False; e = distance_transform_edt(occ)*h; cost = 1/(np.maximum(e-.17, .02))**2+.4; s0 = tuple(((cca-lo)/h).astype(int)); out = nrm(lc-cca)
    G = np.stack(np.meshgrid(*[np.arange(m)*h for m in n], indexing="ij"), -1)+lo-cca; far = np.linalg.norm(G, axis=3); ang = (G@out)/np.maximum(far, 1e-6); cost = np.where((far < 9.) & (ang < .5) & (far > .8), 1e4, cost); sm = d["x"][small].mean(0); best = None
    from skimage.graph import MCP_Geometric; mc = MCP_Geometric(cost); cc, _ = mc.find_costs([s0]); ok = (e > 1.6) & (far > 8.5) & (far < 13.5) & (ang > .72); idx = np.argwhere(ok); j = idx[np.argmin(cc[tuple(idx.T)])]; path = np.array(mc.traceback(tuple(j)))*h+lo
    from scipy.ndimage import gaussian_filter1d; path = gaussian_filter1d(path, 3, axis=0, mode="nearest"); M = sub(d, t["M"]); mp = np.stack([M["x"][(M["seq"] == s) & np.isin(M["an"], ["P", "C4'", "C1'"])].mean(0) for s in sorted(set(M["seq"]))])
    return dict(L=sub(d, large), S=sub(d, small), P=P, RA=RA, tA=tA, RE=RE, tE=tE, path=path, mp=mp, cca=cca)
@memo
def rib(): return cached("ribo5AJ0", _prep)
@memo
def basis():
    r = rib(); p = r["path"]; y = nrm(p[0]-p[-1]); m = nrm(r["mp"][16]-r["mp"][8]); n = nrm(np.cross(m, y)); x = np.cross(y, n); return x, y, n  # x along mRNA, y up (tunnel exits downward), n = cut-plane normal
def rcol(d, large): na = np.isin(d["res"], ["A", "C", "G", "U"]); a, b = ("#4a68bd", "#9d8fe0") if large else ("#3a9fa8", "#8fd6c0"); return np.where(na[:, None], tone(d, a, .12), tone(d, b, .16))
@memo
def ribm(which, cut):
    r = rib(); d = r[which]; x, y, n = basis(); X = (d["x"]-r["cca"])@np.stack([x, y, n]).T
    if cut == "co": c = coarse(dict(d, x=X)); return Model(c["x"], c["r"], rcol(c, which == "L"))
    if cut == "all": k = np.ones(len(X), bool)
    else:
        q = X[:, 2] < .25; pt = (r["path"]-r["cca"])@np.stack([x, y, n]).T  # open the half facing the viewer, and keep the tunnel and tRNA sites clear
        k = q; tr = [np.eye(3)*0]; 
        if cut == "front": k = ~k
    return Model(X[k], d["r"][k], rcol(sub(d, k), which == "L")*(np.where(X[k, 2:3] > -.18, .62, 1.) if cut == "back" else 1.))
@memo
def trna():
    r = rib(); B = np.stack(basis()); x = (r["P"]["x"]-r["cca"])@B.T; f = lambda R, t: (B@R@B.T, B@(R@r["cca"]+t-r["cca"])); A_, E_ = f(r["RA"], r["tA"]), f(r["RE"], r["tE"]); ac = x[(r["P"]["seq"] >= 34) & (r["P"]["seq"] <= 36)].mean(0); return Model(x, r["P"]["r"]*1.04, tone(r["P"], CO["trna"], .14)), A_, E_, ac
@memo
def mrnapath():
    r = rib(); B = np.stack(basis()); m = (r["mp"]-r["cca"])@B.T; _, _, _, ac = trna(); a, b = nrm(m[0]-m[5]), nrm(m[-1]-m[-6]); ea = [m[0]+a*3*i+np.array([-.4*i*i, .25*i*i, .35*i*i])*.5 for i in range(9, 0, -1)]; eb = [m[-1]+b*3*i+np.array([.4*i*i, .25*i*i, .3*i*i])*.5 for i in range(1, 10)]
    P = catmull(np.concatenate([ea, m[::3], eb]), 3000); l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); i = np.argmin(np.linalg.norm(P-ac, axis=1)); return P, l, l[i]
def onpath(P, l, s): return np.stack([np.interp(s, l, P[:, i]) for i in range(3)], 1)
AAC = np.array([C(q) for q in ("#ff9a5c", "#ffd36b", "#7fe0a8", "#6fb2ff", "#ff8d9a", "#c79bff", "#f2f2f2", "#ff6f5e")])
def elong(f, t, T0, per=1.7, base=9, G=None, off=(0, 0, 0), chain=True, trn=True, mlen=95.):
    """one elongation cycle: tRNA arrives in A, the chain is passed on, everything shifts one codon"""
    m, (RA, tA), (RE, tE), ac = trna(); G = np.eye(3) if G is None else G; off = np.asarray(off, float); c = (t-T0)/per; k = int(np.floor(c)); u = c-k; arr = se(-.4, .42, u); pep = ss(.46, .56, u); tr = se(.6, .95, u); I3, z3 = np.eye(3), np.zeros(3)
    pose = lambda R, tt: (G@R, G@tt+off)
    def put(R, tt, aa, mul=1., keep=1.): R2, t2 = pose(R, tt); f.draw(m, inst(t2, R2, mul=mul, keep=keep)); return t2+R2@np.array([.0, 0, 0])
    st = np.array([24, 17, 7.]); far = rot([.3, 1, .4], 1.3)
    if trn:
        aa = AAC[(k*5+3) % 8]; Ra = qslerp(far@RA, RA, arr) if arr < 1 else RA; ta = tA+(st*(1-arr)**1.2)
        if tr > 0: Ra = qslerp(RA, I3, tr); ta = lerp(tA, z3, tr)
        q = put(Ra, ta, aa); f.draw(dotm(), inst(q, s=.52, tint=aa, mix=1, em=.35))
        if u > .6: a2 = se(-.4, .42, u-1); aa2 = AAC[((k+1)*5+3) % 8]; q = put(qslerp(far@RA, RA, a2), tA+st*(1-a2)**1.2, aa2); f.draw(dotm(), inst(q, s=.52, tint=aa2, mix=1, em=.35))
        Rp, tp = (I3, z3) if tr == 0 else (qslerp(I3, RE, tr), lerp(z3, tE, tr)); q2 = put(Rp, tp, None)
        ex = se(-.05, .85, u); 
        if ex < 1: put(rot([.2, 1, .3], ex*1.2)@RE, tE+np.array([-24, 13, 7.])*ex**1.6, None)
    P, l, s0 = mrnapath(); cod = 1.45; sh = (k+tr)*cod; j0 = np.floor(sh/.4); j = np.arange(-int(mlen/2/.4), int(mlen/2/.4))+j0; s = s0+j*.4-sh; ok = (s > 0) & (s < l[-1]); s, j = s[ok], j[ok]; X = onpath(P, l, s); T = nrm(np.gradient(X, axis=0)); o = nrm(ac*0+np.array([0, -1, .2])-T*(T@np.array([0, -1, .2]))[:, None]); w = 1-ss(3, 7, np.abs(s-s0)); h = j*.5; oo = nrm(o*w[:, None]+(1-w)[:, None]*nrm(np.cross(T, np.stack([np.sin(h), np.cos(h), np.sin(h*.7)], 1)))); b = BASES[(np.sin(j*127.1)*43758.5 % 1*4).astype(int)]; cc = np.tile(C(CO["rna"]), (len(X), 1))
    cX = np.concatenate([X, X+oo*.38, X+oo*.72]); f.draw(dyn(f"mr{G[0,0]:.2f}", cX@G.T+off, np.concatenate([np.full(len(X), .34), np.full(len(X), .22), np.full(len(X), .25)]), np.concatenate([cc, lerp(cc, b, .5), b])), inst([0, 0, 0]))
    if chain:
        r = rib(); pt = (r["path"]-r["cca"])@np.stack(basis()).T; pl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pt, axis=0), axis=1))]); n = base+k+1; idx = np.arange(n); adv = tr if tr > 0 else 0.; s = (idx+(pep*1. if pep < 1 else 1.))*.31
        tail = pt[-1]+np.stack([(d_ := np.maximum(s-pl[-1], 0))*.0+1.1*np.sin(d_*1.7+.4*np.sin(t))*np.minimum(d_, 1), -d_*.42, .9*np.cos(d_*1.9+t*.3)*np.minimum(d_, 1)], 1); X = np.where((s < pl[-1])[:, None], onpath(pt, pl, np.minimum(s, pl[-1])), tail); start = lerp(tA, z3, tr)*ss(.46, .6, u); fade = np.exp(-s/.8)[:, None]; X = X+start*fade; cidx = (k-idx)*5+3-5; col_ = AAC[cidx % 8]
        f.draw(dotm(), inst(X@G.T+off, s=.40, tint=col_, mix=1, em=.22)); 
    return u, pep
CUTG = np.eye(3)
def sc_ribosome(f, t, ov):
    t0, te = SC["ribosome"]; t3, t4, t5, t6 = A("r3")-.3, A("r4")-.35, A("r5")-.35, A("r6")-.2; ov(lambda o: o.chapter("3", "The protein", pulse(t0-.1, t0+.6, te-.6, te-.1, t)))
    if t < t4:
        s = t-t0; op = se(t3-.9, t3+1.1, t); cl = se(t3+.2, t3+3.2, t); az = lerp(-1.9+.16*s, 0., se(t3-3.2, t3+.8, t))+.10*np.sin((t-t3)*.5)*op; d = lerp(keys(t, (t0, 74), (t3-.5, 54)), 34, cl); tg = lerp(np.array([0, -1.5, -2]), np.array([0, 1.1, -1]), cl); f.begin(tg+d*np.array([np.sin(az), .10*(1-cl)+.02, np.cos(az)]), tg, fov=.6, aperture=lerp(.35, .16, cl), sh_r=lerp(24, 17, cl), **{**CYT, "fog0": d+8, "fog1": d+130, "ao_r": 1.3})
        for w in "LS": 
            f.draw(ribm(w, "back"), inst([0, 0, 0]))
            if op < 1: f.draw(ribm(w, "front"), inst([0, 0, 7*op], keep=1-op))
        u, pep = elong(f, t, t3-7*1.7-.4, base=16, trn=True); 
        if op > .5 and pep > 0: g = pulse(.44, .5, .52, .75, u); f.spr([0, 0, .3], 2.2, np.array([.7, .5, .22])*g*op, 2.)
        r = np.random.default_rng(3); B_ = np.stack([ribm("L", "co"), ribm("S", "co")]) if False else (ribm("L", "co"), ribm("S", "co"))
        for i in range(9):
            p = np.array([[-52, 12, -50], [48, -18, -44], [30, 30, -80], [-40, -34, -70], [80, 10, -90], [-90, 0, -100], [0, -40, -105], [15, 44, -120], [-60, 48, -120]][i])+np.sin(t*.3+i*np.array([1, 2, 3])); G = rot([1, i, .5], i*1.9+t*.05)
            for m in B_: f.draw(m, inst(p, G, mul=.8), 0)
        crowd(f, t, (0, 0, -45), np.array([85, 45, 30]), 80, hole=0, axis=2); dust(f, t, (0, 0, 5), (40, 24, 24), 150, .12, (.5, .35, .5))
        a = pulse(A("r2")+.6, A("r2")+1.2, t3-.6, t3-.1, t); x, y, n = np.eye(3); ov(lambda o: (o.label(f, np.array([0, 9.5, 0]), "Small subunit", "reads the message", a, 260, -60, "#8fd6c0"), o.label(f, np.array([0, -8.5, 2]), "Large subunit", "builds the protein", a, -300, 60, "#a9b6ff")))
        L3 = [("mRNA", onpath(*mrnapath()[:2], np.array([mrnapath()[2]+6]))[0], W("r3", "message"), 130, -140, "#ffd75e"), ("transfer RNA", trna()[1][1]+trna()[1][0]@np.array([0, 3.5, 0]), W("r3", "transfer"), -420, 40, "#ff9cc4"), ("growing protein chain", (rib()["path"][len(rib()["path"])//2]-rib()["cca"])@np.stack(basis()).T, W("r3", "growing")-.2, 480, 60, "#ffb98a")]
        for n_, p, x_, dx, dy, c in L3: a_ = pulse(x_-.1, x_+.4, t4-.5, t4-.05, t); ov(lambda o, n_=n_, p=p, a_=a_, dx=dx, dy=dy, c=c: o.label(f, p, n_, None, a_, dx, dy, c))
        ov(lambda o: o.fade(ss(t4-.3, t4, t)))
    elif t < t5: _poly(f, t, ov, t4, t5)
    else: _foldsc(f, t, ov, t5, t6, te)
def _poly(f, t, ov, t4, t5):
    s = t-t4; x = np.linspace(-1, 1, 1400); P = np.stack([x*135, 13*np.sin(x*3.4+.5)+3*np.sin(x*8+t*.2), 26*np.cos(x*3.0)-10], 1); l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); f.begin((-58+11*s, 30-1*s, -150+4*s), (-4+4*s, -4, 0), fov=.62, aperture=.8, sh_r=120, **{**CYT, "fog0": 160, "fog1": 420, "ao_r": 2.6})
    n = int(l[-1]/.55); q = np.arange(n)*.55; X = onpath(P, l, q); b = rnabeads(X, C(CO["rna"]), 0, .8); f.draw(dyn("poly", *b), inst([0, 0, 0])); f.draw(dotm(), inst(X[0], s=1.8, tint=C("#66e0c0"), mix=1, em=.4)); B = (ribm("L", "co"), ribm("S", "co")); tr = np.load(f"{PDB}/fold_A.npy")[-1]; mc = mrnapath(); pth = (rib()["path"]-rib()["cca"])@np.stack(basis()).T; _, _, _, ac = trna()
    for i in range(6):
        u = (.10+.155*i+.0105*s); p = onpath(P, l, np.array([u*l[-1]]))[0]; T = nrm(onpath(P, l, np.array([u*l[-1]+1]))[0]-p); up = nrm(np.array([0, 1., 0])-T*T[1]); M = np.stack([T, up, np.cross(T, up)], 1); M = M@rot([1, 0, 0], .9+.5*np.sin(i*2.1)); o = p-M@ac
        for m in B: f.draw(m, inst(o, M))
        na = int(141*u*1.12); na = min(na, 141); e = pth[-1]; k = max(na-34, 0); Y = []
        if k > 4: c = tr[:k]-tr[:k].mean(0); c = c*1.15; top = e+np.array([0, -3.4, 0]); Y.append(c+top); 
        lk = np.linspace(0, 1, 12)[:, None]; Y.append(e*(1-lk)+(e+np.array([.6, -2.2, 0]))*lk); Y = np.concatenate(Y); f.draw(dotm(), inst(Y@M.T+o, s=.62, tint=C("#ff7a5c"), mix=1, em=.25))
    r = np.random.default_rng(5)
    for i in range(10):
        p = np.array([r.uniform(-190, 190), r.uniform(-90, 90), r.uniform(70, 200)]); 
        for m in B: f.draw(m, inst(p, rot([1, i, .5], i*1.9+t*.05), mul=.75), 0)
    crowd(f, t, (0, 0, 60), np.array([180, 80, 60]), 90, hole=0); dust(f, t, (0, 0, -20), (120, 60, 70), 160, .5, (.5, .35, .5)); a = pulse(t4+1.2, t4+1.8, t5-.5, t5-.1, t); ov(lambda o: (o.label(f, X[0], "start of the message", None, a, 110, -110, "#66e0c0"), o.fade(max(1-ss(t4, t4+.35, t), ss(t5-.3, t5, t)))))
@memo
def foldrig(ch):
    d = hbdata(); d = sub(d, (d["ch"] == ch) & (d["res"] != "HEM")); ca = d["x"][d["an"] == "CA"]; c0 = ca.mean(0); X0 = ca-c0; seq = np.unique(d["seq"], return_inverse=True)[1]; tr = np.load(f"{PDB}/fold_{ch}.npy").astype(float)
    def fr(X): a = np.gradient(X, axis=0); b = np.gradient(a, axis=0); e1 = nrm(a); e2 = nrm(b-e1*(b*e1).sum(1)[:, None]); return np.stack([e1, e2, np.cross(e1, e2)], 2)
    F0 = fr(X0); loc = np.einsum("nji,nj->ni", F0[seq], d["x"]-c0-X0[seq]); m = Model(d["x"]-c0, d["r"], tone(d, CO["alpha"] if ch == "A" else CO["beta"])); return d, X0, tr, fr, seq, loc, m, c0
def foldat(ch, u, wob=0.):
    """u 0..1 along the simulated folding trajectory; the last stretch settles into the crystal structure"""
    d, X0, tr, fr, seq, loc, m, c0 = foldrig(ch); i = clamp(u)*(len(tr)-1); a = int(i); b = min(a+1, len(tr)-1); lo, hi = max(a-3, 0), min(a+4, len(tr)); X = tr[lo:hi].mean(0) if a < len(tr)-4 else tr[a]; X = lerp(X, X0, se(.72, 1., u)); return X, X[seq]+np.einsum("nij,nj->ni", fr(X)[seq], loc)*1.
def _foldsc(f, t, ov, t5, t6, te):
    d = hbdata(); hm = (d["ch"] == "A") & (d["res"] == "HEM"); _, X0, *_, c0 = foldrig("A"); hx = d["x"][hm]-c0; hc = hx.mean(0); s = t-t5; tb = W("r5", "beta")-.3; ue = keys(t, (t5+.2, 0.), (W("r5", "coils"), .28), (Z("r5")+.2, 1.)); ap = se(tb-.3, tb+1.2, t); gone = se(t6-.5, t6+1.0, t); cl = se(t6, t6+3.0, t); vd = nrm(hc)
    # aim the pocket at the camera
    G = align(vd, [0, .12, -1]); prop = hx[np.argsort(-np.linalg.norm(hx, axis=1))[:6]].mean(0)-hc; w = G@prop; G = rot([0, 0, 1], -np.arctan2(w[1], w[0])+np.pi/2)@G; G = align(G@nrm(prop+vd*1.1), [0, .1, -1])@G; spin = (1-cl)*(-1.5+.1*s); sway = .22*np.sin((t-t6)*.45)*cl
    D = lerp(keys(t, (t5, 26), (t5+4.5, 23), (Z("r5"), 16.5)), 8.6, cl); f.begin((0, .3, -D), (0, 0, 0), fov=.62, aperture=lerp(.12, .10, cl), sh_r=11, **{**CYT, "fog0": 24, "fog1": 90, "ao_r": .75, "ao_i": 1.15}); crowd(f, t, (0, 0, 34), np.array([52, 28, 14]), 70, hole=0); dust(f, t, (0, 0, 2), (14, 8, 10), 150, .05, (.6, .4, .5))
    xa = lerp(-0., -5.6, ap)*(1-gone); wide = 1-.42*(1-ss(.0, .5, ue))
    for ch, xo, yo, on in (("A", xa, lerp(0, 0, ap), 1.), ("B", 5.6+14*gone, 0, ap)):
        if on < .01 or (ch == "B" and gone > .98): continue
        X, Y = foldat(ch, ue if ch == "A" else ue); dd, *_, m, _ = foldrig(ch); ex = 1-ss(0, .30, ue); R = rot([0, 1, 0], sway)@rot([0, 1, 0], spin)@G if ch == "A" else rot([0, 1, 0], spin+.7)@G
        R = R if ue > .5 else R; X_ = Y@R.T; f.draw(dyn("fo"+ch, X_*lerp(1, .52, ex)+[xo, yo+(1-on)*-9, 0], m.r*lerp(1, .62, ex), m.c), inst([0, 0, 0]))
    p = (rot([0, 1, 0], sway)@G@hc); g = ss(t6+1.6, t6+3, t)*(.72+.28*np.sin(t*3.2)); hq = hx@(rot([0, 1, 0], sway)@G).T
    if g > 0: f.spr(hq, .34, np.array([.55, .22, .07])*g*.17, 1.5); f.spr(p, 1.15, np.array([1., .45, .14])*g*.22, 2.0)
    aa = pulse(t5+.6, t5+1.2, t6-.6, t6-.1, t); ab = pulse(tb+.2, tb+.8, t6-.6, t6-.1, t); na, nb = int(141*se(t5+.4, W("r5", "amino"), t)), int(146*se(tb+.2, tb+2.2, t)); xl = lerp(960, 480, ap); ov(lambda o: (o.text("ALPHA CHAIN", xl, 905, 40, aa, "#ff9b86", "outfit-600", "c", 4), o.text(f"{na} amino acids", xl, 952, 32, aa, "#e8ecf8", "inter-400", "c"), o.text("BETA CHAIN", 1440, 905, 40, ab, "#f7c3a2", "outfit-600", "c", 4), o.text(f"{nb} amino acids", 1440, 952, 32, ab, "#e8ecf8", "inter-400", "c")))
    a = pulse(W("r6", "empty")-.7, W("r6", "empty")-.1, te-.6, te-.1, t); ov(lambda o: (o.label(f, p, "Heme pocket", "empty", a, 520, -200, "#ffb347", 38), o.fade(1-ss(t5, t5+.35, t))))
