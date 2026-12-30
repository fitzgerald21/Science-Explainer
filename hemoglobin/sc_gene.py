"""Nucleus: chromatin, enhancer looping, transcription, splicing, nuclear export. Units: nanometres."""
from assets import *
from timeline import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
BASES = np.array([C("#6fb2ff"), C("#ff8d7a"), C("#7fe0a8"), C("#ffd36b")])
def frames(P):
    T = nrm(np.gradient(P, axis=0)); N = np.zeros_like(P); n = nrm(np.cross(T[0], [.13, .97, .2])); 
    for i in range(len(P)): n = n-T[i]*(n@T[i]); n = n/np.linalg.norm(n); N[i] = n
    return T, N, np.cross(T, N)
def dsdna(P, nbp, cA=CO["dnaA"], cB=CO["dnaB"], phase=0., tint=None, k=1.):
    """B-DNA (10.5 bp per turn) wrapped around a curve; returns positions, radii, colours"""
    L_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); s = np.linspace(0, L_[-1], nbp); Q = np.stack([np.interp(s, L_, P[:, i]) for i in range(3)], 1); T, N, B = frames(Q); a = np.arange(nbp)*2*np.pi/10.5+phase; X, R, K = [], [], []; h = np.sin(np.arange(nbp)*127.1)*43758.5; b = ((h-np.floor(h))*4).astype(int)
    for off, c, bb in ((0, cA, b), (2.45, cB, 3-b)):
        d = np.cos(a+off)[:, None]*N+np.sin(a+off)[:, None]*B; cc = np.tile(C(c), (nbp, 1)) if tint is None else lerp(np.tile(C(c), (nbp, 1)), tint[0], tint[1][:, None]*.85); bc = BASES[bb] if tint is None else lerp(BASES[bb], tint[0], tint[1][:, None]*.5)
        for r, rad, col in ((1.0, .27, cc), (.78, .22, cc*.8), (.5, .23, bc), (.2, .22, bc)): X.append(Q+d*r); R.append(np.full(nbp, rad*k)); K.append(col)
    return np.concatenate(X), np.concatenate(R), np.concatenate(K)
NUCENV = dict(fog=(.018, .014, .06), fog0=40, fog1=190, bg_top=(.014, .012, .05), bg_bot=(.03, .012, .05), glowc=(.06, .05, .2), glowr=.55, amb_hi=(.55, .6, .85), amb_lo=(.2, .16, .34), rimc=(.6, .6, 1.2), ao_r=1.6, spec=.35)
@memo
def nucleosome():
    d = cached("1KX5_", lambda: load("1KX5")); dna = np.isin(d["ch"], ["I", "J"]); d = dict(d); d["x"] = d["x"]-d["x"][~dna].mean(0); U, _, Vt = np.linalg.svd(d["x"][dna]-d["x"][dna].mean(0), full_matrices=False); Vt[2] = np.cross(Vt[0], Vt[1]); d["x"] = d["x"]@Vt.T
    co = coarse(d); dn = np.isin(co["ch"], ["I", "J"]); c = np.where(dn[:, None], C("#8fb4ff"), tone(co, "#8a5fc0", .2)); I = d["x"][(d["ch"] == "I") & (d["an"] == "P")]; J = d["x"][(d["ch"] == "J") & (d["an"] == "P")]; mid = (I+J[::-1])/2; return Model(co["x"], co["r"], c), mid
@memo
def fiber(seed=0, n=46):
    r = np.random.default_rng(seed); m, mid = nucleosome(); p = np.zeros(3); d = nrm(r.normal(size=3)); C_, R_ = [], []
    for i in range(n):
        d = nrm(d+.9*r.normal(size=3)-p*.012); p = p+d*15.5
        for _ in range(12):
            if i and np.min(np.linalg.norm(np.array(C_)-p, axis=1)) < 12.5: p = p+r.normal(size=3)*4
        C_.append(p.copy()); R_.append(randrot(r, 1)[0])
    X, R, K = [], [], []
    for i in range(n-1):
        a = R_[i]@mid[-1]+C_[i]; ta = nrm(R_[i]@(mid[-1]-mid[-5])); b = R_[i+1]@mid[0]+C_[i+1]; tb = nrm(R_[i+1]@(mid[4]-mid[0])); L_ = max(np.linalg.norm(b-a), 6); u = np.linspace(0, 1, 60)[:, None]; P = (2*u**3-3*u**2+1)*a+(u**3-2*u**2+u)*ta*L_*1.4+(-2*u**3+3*u**2)*b+(u**3-u**2)*tb*L_*1.4; l = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); x, rr, k = dsdna(P, int(l/.34)); X.append(x); R.append(rr); K.append(k)
    X = np.concatenate(X); c0 = np.mean(C_, 0); return Model(X-c0, np.concatenate(R)*1.1, np.concatenate(K)), np.array(C_)-c0, np.array(R_)
@memo
def bigcurve(k): return None
LN, U1, U2 = 210., .30, .66
def loopcurve(k, t=0.):
    n = 700; u = np.linspace(0, 1, n); w = ss(U1-.03, U1+.05, u)*(1-ss(U2-.05, U2+.03, u)); w = w/w.sum(); th = 2*np.pi*k*np.cumsum(w)-np.pi*k; th = th+np.pi*k*0; th = th+np.pi*k*(1)*0
    ang = 2*np.pi*k*(np.cumsum(w)-.5)+np.pi*k*0; T = np.stack([np.cos(ang), np.sin(ang), .16*np.cos(u*9)+.42*k*w/w.max()], 1); T = nrm(T); P = np.cumsum(T, 0)*LN/n; c = P[int((U1+U2)/2*n)]; P = P-(P[int(U1*n)]+P[int(U2*n)])/2
    P[:, 1] += 2.2*np.sin(u*11+t*.35)*(1-.6*k)+.7*np.sin(u*23-t*.5); P[:, 2] += 1.6*np.sin(u*8+1+t*.3); return P*[1, -1, 1]  # loop opens upward
def cu(P, u): i = u*(len(P)-1); a = int(i); return P[a], nrm(P[min(a+3, len(P)-1)]-P[max(a-3, 0)])
@memo
def gata():
    d = cached("3VD6_", lambda: load("3VD6")); d = dict(d); dn = np.isin(d["ch"], ["A", "B"]); c0 = d["x"][dn].mean(0); U, _, Vt = np.linalg.svd(d["x"][dn]-c0, full_matrices=False); Vt[2] = np.cross(Vt[0], Vt[1]); x = (d["x"]-c0)@Vt.T; return Model(x[~dn], d["r"][~dn]*1.05, tone(sub(d, ~dn), "#ffb23e", .2))
@memo
def pol2():
    d = cached("5FLM_", lambda: load("5FLM")); na = np.isin(d["ch"], ["N", "P", "T"]); c0 = d["x"][~na].mean(0); d = dict(d); d["x"] = d["x"]-c0
    tr = {}
    for ch in "NPT":
        s = d["ch"] == ch; ids = sorted(set(d["seq"][s])); bb = np.isin(d["an"], ["P", "OP1", "OP2", "O5'", "O3'"]); sg = np.isin(d["an"], ["C1'", "C2'", "C3'", "C4'", "O4'", "C5'"]); tr[ch] = {i: np.stack([d["x"][s & (d["seq"] == i) & m].mean(0) if (s & (d["seq"] == i) & m).any() else d["x"][s & (d["seq"] == i)].mean(0) for m in (bb, sg, ~bb & ~sg)]) for i in ids}
    A_ = np.concatenate([np.stack(list(v.values()))[:, 1] for v in tr.values()]); c1 = tr["T"][19][2]; _, _, Vt = np.linalg.svd(A_-A_.mean(0), full_matrices=False); 
    return sub(d, ~na), tr, c1, Vt
def rigid(A_, B_): a, b = A_.mean(0), B_.mean(0); U, _, Vt = np.linalg.svd((A_-a).T@(B_-b)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T@U.T))]); R = Vt.T@D@U.T; return R, b-R@a
@memo
def track():
    """template / non-template / RNA paths through the real transcribing polymerase, extended with ideal helix"""
    d, tr, c1, Vt = pol2(); T, N, Pp = tr["T"], tr["N"], tr["P"]; E = 70
    pr = {i: 41-i for i in range(2, 14)}  # downstream pairs: template i <-> non-template (checked below)
    best = min(range(38, 44), key=lambda q: sum(abs(np.linalg.norm(T[i][2]-N[q-i][2])-.55) for i in range(3, 12) if q-i in N)); A_ = np.concatenate([np.stack([T[i], N[best-i]]) for i in range(3, 11)]).reshape(-1, 3); B_ = np.concatenate([np.stack([T[i-1], N[best-i+1]]) for i in range(3, 11)]).reshape(-1, 3); Rd, td = rigid(A_, B_)
    bu = min(range(36, 50), key=lambda q: sum(abs(np.linalg.norm(T[i][2]-N[q-i][2])-.55) for i in range(29, 39) if q-i in N and q-i < 14)+9*sum((q-i) not in N for i in range(31, 38))); A2 = np.concatenate([np.stack([T[i], N[bu-i]]) for i in range(30, 37)]).reshape(-1, 3); B2 = np.concatenate([np.stack([T[i+1], N[bu-i-1]]) for i in range(30, 37)]).reshape(-1, 3); Ru, tu = rigid(A2, B2)
    Tt = {i: T[i] for i in T}; Nt = {i: N[best-i] for i in range(2, 14) if best-i in N}
    for i in range(28, 38):
        if bu-i in N and bu-i <= 12: Nt[i] = N[bu-i]
    for i in range(1, -E, -1): Nt[i] = Nt[i+1]@Rd.T+td if i not in Nt else Nt[i]; Tt[i] = Tt[i+1]@Rd.T+td if i not in Tt else Tt[i]
    for i in range(37, 40+E): Nt[i] = Nt[i-1]@Ru.T+tu if i not in Nt else Nt[i]; Tt[i] = Tt[i-1]@Ru.T+tu if i not in Tt else Tt[i]
    def arr(D): k = sorted(D); a = CubicSpline(k, np.stack([D[i] for i in k])); return a, k[0], k[-1]
    # RNA: index 20 = active site ... 7 = exit, then a relaxed tail
    r = np.random.default_rng(1); Rt = dict(Pp); ex = nrm(Pp[7][1]-Pp[10][1]); cur = Pp[7].copy(); side = nrm(np.cross(ex, Vt[2])); 
    for j in range(6, -140, -1): ph = (6-j); dv = nrm(ex*.55+side*.75*np.sin(ph*.16)+Vt[2]*.45*np.cos(ph*.115)+np.array([-.25, .35, 0])*min(ph/30, 1)); cur = cur+dv*.52; off = nrm(np.cross(dv, [np.sin(ph*.9), np.cos(ph*.9), .3])); Rt[j] = np.stack([cur[1]-off*0, cur[1]+off*.3, cur[1]+off*.75])
    for j in range(6, 2, -1): Rt[j] = Rt[j]
    return arr(Tt), arr(Nt), arr(Rt)
@memo
def polmodel(side):
    d, tr, c1, Vt = pol2(); n = Vt[2]*side; h = (d["x"]-c1)@n; keep = h < .15; return Model(d["x"][keep]-c1, d["r"][keep], tone(sub(d, keep), CO["pol"], .16)*np.where(h[keep, None] > -.25, 1.0, 1.0)), Model(d["x"][~keep]-c1, d["r"][~keep], tone(sub(d, ~keep), CO["pol"], .16)), n
@memo
def polco(): d, *_ = pol2(); c = coarse(d); return Model(c["x"], c["r"], tone(c, CO["pol"], .16))
_dn = {}
def dyn(key, X, R, K):
    if key not in _dn: _dn[key] = Model(X, R, K); return _dn[key]
    return _dn[key].set(X, R, K)
def nts(tr, ids, shift, cb, hid=None, bases=None, k=1.):
    sp, a, b = tr; s = ids+shift; m = (s >= a) & (s <= b); s, ii = s[m], ids[m]; X = sp(s); ii = ii if hid is None else hid[m]; h = np.sin(ii*127.1)*43758.5; bb = ((h-np.floor(h))*4).astype(int); bb = bb if bases is None else 3-bb; n = len(s); mid = (X[:, 1]+X[:, 2])/2; e = X[:, 2]+(X[:, 2]-X[:, 1])*.35
    return np.concatenate([X[:, 0], X[:, 1], mid, X[:, 2], e]), np.repeat([.26, .23, .2, .22, .2], n)*k, np.concatenate([np.tile(C(cb), (n, 1)), np.tile(C(cb)*.85, (n, 1)), BASES[bb], BASES[bb], BASES[bb]])
def sc_gene(f, t, ov):
    t2, t5 = A("g2")-.35, A("g5")-.35
    ov(lambda o: o.chapter("1", "The blueprint", pulse(A("g1")-.5, A("g1")+.2, SC["gene"][1]-.6, SC["gene"][1]-.1, t)))
    if t < t2:
        a0 = SC["gene"][0]; s = t-a0; f.begin((-16+3.*s, 14-1.*s, -142+4.2*s), (2, 0, 10), fov=.68, aperture=.55, sh_r=95, **NUCENV); m, _ = nucleosome(); La, Lb = np.array([-40, 6, 0.]), np.array([42, -6, 2.])
        for i, (p, sd, c) in enumerate([(La, 0, "#3f8fe0"), (Lb, 1, "#d060a0"), ((0, 45, 60), 2, "#5a66c0"), ((-10, -52, 45), 3, "#5a66c0"), ((95, 32, 75), 0, "#5a66c0"), ((-105, -20, 80), 1, "#5a66c0"), ((25, 0, 110), 3, "#5a66c0")]):
            fb, C_, R_ = fiber(sd); G = rot([.3, 1, .1], i*1.3+.03*s); p = np.asarray(p); f.draw(fb, inst(p, G, tint=C(c), mix=.45)); f.draw(m, inst(C_@G.T+p+.35*np.sin(t*.8+C_), G@R_, tint=C(c), mix=.45))
        for p, wd, tt, su, c, dx in ((La+[4, 9, -22], "sixteen", "Alpha-globin genes", "chromosome 16", "#63b4ff", 150), (Lb+[-4, 4, -24], "eleven", "Beta-globin gene", "chromosome 11", "#ff86c0", -150)):
            x = [w for w in WORDS["g1"] if ("16" in w[0] if wd == "sixteen" else "11" in w[0])]; tt0 = A("g1")+(x[0][1] if x else (6 if wd == "sixteen" else 8.6))-1.5; g = pulse(tt0, tt0+.7, t2-.5, t2, t); f.spr(p, 12+1.*np.sin(t*4), C(c)*.9*g, 2.6); ov(lambda o, p=p, g=g, tt=tt, su=su, c=c, dx=dx: o.label(f, p, tt, su, g, dx, -120, c, 38))
        dust(f, t, (0, 0, 0), (90, 50, 80), 160, .35, (.3, .35, .8))
        ov(lambda o: o.fade(ss(t2-.35, t2, t)))
    elif t < t5: _loop(f, t, ov, t2, t5)
    else: _pol(f, t, ov, t5)
def _loop(f, t, ov, t2, t5):
    t3, t4 = A("g3"), A("g4"); k = se(t3+.1, t3+4.6, t); P = loopcurve(k, t); u = np.linspace(0, 1, 620); on = ss(W("g2", "GATA")+1.2, Z("g2"), t); wl = np.exp(-((u-U1)/.035)**2); wg = np.exp(-(np.maximum(np.abs(u-U2-.045)-.04, 0)/.012)**2)
    a = np.stack([np.interp(np.linspace(0, 1, 620), np.linspace(0, 1, len(P)), P[:, i]) for i in range(3)], 1); tint = np.where((wl > wg)[:, None], C("#ffc04a"), C("#ff5a48")); X, R, K = dsdna(P, 620, tint=(tint, np.maximum(wl, wg)*lerp(.35, 1, on))); g0, tg = cu(P, U2); l0, tl = cu(P, U1)
    c1 = keys(t, (t2, g0+[2, 3, 0]), (t3-.3, g0+[0, 1.5, 0]), (t3+3.2, [0, 9, 0]), (t4, [1, 5, 0]), (t5+.5, [4, 0, 0])); d = keys(t, (t2, 46), (t3-.8, 36), (t3+2.6, 100), (t4+.2, 62), (t5+.4, 34)); az = .25*np.sin((t-t2)*.12)
    f.begin(c1+d*np.array([np.sin(az), .16, -np.cos(az)]), c1, fov=.62, aperture=.28, sh_r=max(30, d*.6), **{**NUCENV, "fog0": d+5, "fog1": d+150}); f.draw(dyn("loop", X, R, K), inst([0, 0, 0]))
    m, mid = nucleosome(); 
    for i, uu in enumerate((.02, .085, .15, .87, .93, .985)): p, tt = cu(P, uu); f.draw(m, inst(p+[0, -3.6*(1 if i % 2 else -1), 0], align([1, 0, 0], tt)@rot([1, 0, 0], i*1.9)))
    fb, C_, R_ = fiber(2)
    for i, p in enumerate([(-70, 30, 95), (60, -45, 110), (90, 40, 125), (-40, -50, 90)]): G = rot([.3, 1, .1], i*1.7); f.draw(fb, inst(p, G, mul=.7), 0); f.draw(m, inst(C_@G.T+p, G@R_, mul=.7), 0)
    tw = W("g2", "GATA"); r = np.random.default_rng(6)
    for i, uu in enumerate([U2-.012, U1-.012, U1+.012, U2-.03, U1+.034, U1-.034]):
        p, tt = cu(P, uu); b = se(tw-1.3+i*.28, tw+.6+i*.28, t); st = np.array([r.uniform(-9, 9), 12+r.uniform(0, 8), r.uniform(-14, -4)]); G = align([1, 0, 0], tt)@rot([1, 0, 0], i*1.3+(1-b)*4); ps = p+st*(1-b)+np.sin(t*2+i)*.3*(1-b); f.draw(gata(), inst(ps, G, 1.1)) if t > tw-1.6 else None
        if i in (1, 2, 4, 3): f.draw(prot(ENZ[i], None, ["", "#c060d0", "#8a6be0", "#5fc0b0", "#e07050"][i]), inst(ps+G@np.array([0, 3.6, 0]), G, .62)) if t > tw-1.6 else None
        if i == 0: gp = ps
    a1 = pulse(tw-.1, tw+.5, t3-.3, t3+.1, t); ov(lambda o: (o.label(f, gp+f.u*1.6, "GATA1", "master switch for red-cell genes", a1, 150, -110), o.label(f, cu(P, U2+.045)[0], "globin gene", None, a1, 150, 130, "#ff8a7a")))
    a2 = pulse(W("g3", "control"), W("g3", "control")+.5, t4-.2, t4+.2, t); ov(lambda o: (o.label(f, l0, "Control region", "tens of thousands of letters away", a2, -170, 110, "#ffc04a"), o.label(f, cu(P, U2+.045)[0], "globin gene", None, a2, 170, 110, "#ff8a7a")))
    if t > t3+3.6: g = ss(t3+4.2, t3+5.2, t); f.spr((l0+g0)/2, 11, np.array([1., .7, .25])*.7*g, 2.2)
    b = se(t4-.9, t4+1.5, t); pp, tt = cu(P, U2+.03)
    if b > 0: f.draw(polco(), inst(pp+np.array([22, 26, -22])*(1-b)+[0, -1, 0], rot([0, 0, 1], (1-b)*2)@rot([0, 1, 0], 2.2))); a3 = pulse(W("g4", "RNA"), W("g4", "RNA")+.5, t5-.3, t5, t); ov(lambda o: o.label(f, pp+f.u*6, "RNA polymerase II", None, a3, 170, -80, "#9fb0ff"))
    dust(f, t, c1, (60, 34, 50), 130, .22, (.3, .35, .8)); ov(lambda o: o.fade(max(1-ss(t2, t2+.4, t), ss(t5-.35, t5, t))))
def _pol(f, t, ov, t5):
    te = SC["gene"][1]; s = t-t5; side = 1; m, front, n = polmodel(side); d, tr, c1, Vt = pol2(); T_, N_, R_ = track(); vx, vy = Vt[0], Vt[1]
    sh = 5.5*s-6; f.begin(n*(23-s*.75)+vx*(4-1.1*s)+vy*2.2, n*.2+vx*.6+vy*1.1, up=vy, fov=.62, aperture=.18, sh_r=14, **{**NUCENV, "fog0": 26, "fog1": 80, "ao_r": .9, "ao_i": 1.1}); op = ss(.2, 1.7, s)
    f.draw(m, inst([0, 0, 0], mul=.95)); f.draw(front, inst(n*4*op, keep=1-op)) if op < 1 else None
    st = np.floor(sh)+se(.25, 1, sh % 1); ids = np.arange(-140, 260); X, R, K = nts(T_, ids-0., (-st) % 1000*0+st, CO["dnaA"]); X2, R2, K2 = nts(N_, ids-0., st, CO["dnaB"], bases=1)
    j = np.floor(st)-np.arange(0, max(int(st+34), 1)); X3, R3, K3 = nts(R_, j, 20-st, CO["rna"], hid=18-j, bases=1); K3 = np.where(np.arange(len(K3))[:, None] < 2*len(K3)//5, C(CO["rna"])*1.1, K3)
    f.draw(dyn("polna", np.concatenate([X, X2, X3])-c1, np.concatenate([R, R2, R3]), np.concatenate([K, K2, K3])), inst([0, 0, 0])); act = R_[0](20.)[2]-c1; f.spr(act, 2.0, np.array([1, .75, .3])*(.35+.5*(1-(st % 1)))*op, 2.2)
    crowd(f, t, n*-22, np.array([34, 24, 12]), 60, hole=0); dust(f, t, (0, 0, 0), (20, 14, 14), 130, .06, (.4, .45, .9))
    r = np.random.default_rng(3); q = r.uniform(-1, 1, (44, 3))*[15, 9, 4]-[0, 0, 3]+1.2*np.sin(t*.8+r.uniform(0, 6, (44, 3))); q = q@np.stack([vx, vy, n]); q = q[(np.linalg.norm(q, axis=1) > 5)]; bb = np.arange(len(q)) % 4; f.draw(ntp(), np.concatenate([inst(q[bb == j], randrot(np.random.default_rng(j), (bb == j).sum()), tint=BASES[j], mix=.7) for j in range(4)]), 0)
    a = lambda w, e=te-.6: pulse(W("g5", w)-.1, W("g5", w)+.5, e, e+.4, t); p1, p2, p3 = T_[0](-3.)[1]-c1, N_[0](20.)[1]-c1 if False else T_[0](16.)[1]-c1, R_[0](-4.)[1]-c1
    ov(lambda o: (o.label(f, p1, "DNA", None, a("helix"), -170, -30, "#a8d2ff"), o.label(f, p3, "RNA copy", "one letter at a time", a("copy"), 120, -130, "#ffd75e"), o.label(f, act, "active site", None, a("reads"), -200, 120))); ov(lambda o: o.fade(1-ss(t5, t5+.4, t)))
@memo
def ntp(): x = np.array([[0, 0, 0], [.22, .05, 0], [.42, 0, .05], [-.2, .1, 0], [-.42, .0, .1], [-.66, .05, .05], [-.88, 0, 0]]); return Model(x, [.17, .17, .16, .16, .18, .18, .18], np.array([[.9, .9, .9]]*4+[[1., .5, .2]]*3))

# ---- splicing
LE1, LI1, LE2, LI2, LE3 = 34., 30., 48., 112., 56.
def arc(d, L_, n):
    """points on an arc of fixed length L_ whose ends are d apart (bulges up as the ends meet)"""
    x = clamp(d/L_, 0.002, .9995); lo, hi = 1e-3, np.pi-1e-4
    for _ in range(40): m = (lo+hi)/2; lo, hi = (m, hi) if np.sin(m)/m > x else (lo, m)
    r = L_/(2*lo); a = np.linspace(-lo, lo, n); return np.stack([r*np.sin(a)+d/2, r*(np.cos(a)-np.cos(lo))], 1)
def rnabeads(P, col, seed=0, rad=1.9):
    n = len(P); T = nrm(np.gradient(P, axis=0)); h = np.arange(n)*.55+seed; o = nrm(np.cross(T, np.stack([np.sin(h), np.cos(h), np.sin(h*.7)], 1))); b = BASES[(np.sin((np.arange(n)+seed)*127.1)*43758.5 % 1*4).astype(int)]; col = np.broadcast_to(col, (n, 3)); return np.concatenate([P, P+o*rad*1.15, P+o*rad*1.8]), np.concatenate([np.full(n, rad), np.full(n, rad*.55), np.full(n, rad*.6)]), np.concatenate([col, lerp(col, b, .35), lerp(col, b, .6)])
@memo
def splo(): d = cached("6QDV_c", lambda: coarse(load("6QDV"))); d = dict(d); d["x"] = d["x"]-d["x"].mean(0); na = np.isin(d["ch"], ["2", "5", "6"]); c = tone(d, "#6b5fc4", .2); u = np.unique(d["ch"], return_inverse=True)[1]; pal = np.array([C(x) for x in ("#6b5fc4", "#4f7fd0", "#8a62c8", "#4a9ab8", "#7a72d8")]); c = pal[u % 5]*(c/C("#6b5fc4")); c[na] = C("#ffa27a"); return Model(d["x"], d["r"]*1.05, c)
def sc_splice(f, t, ov):
    t0, te = SC["splice"]; tp = W("s3", "finished")-.35; ov(lambda o: o.chapter("2", "The edit", pulse(t0-.1, t0+.6, te-.6, te-.1, t)))
    if t >= tp: return _pore(f, t, ov, tp, te)
    tl, tc, tj = W("s2", "pulls")-.2, W("s2", "cuts"), W("s2", "joins"); k1, k2 = se(tl, tc-.1, t), se(tl+.35, tc+.25, t); d1, d2 = lerp(LI1, 1.6, k1), lerp(LI2*.96, 1.6, k2); cut1, cut2 = ss(tc, tc+.4, t), ss(tc+.35, tc+.75, t); j = se(tc+.2, tj+.5, t); sp = .75; tail = se(W("s3", "tail")-.6, W("s3", "tail")+1.2, t)
    tot = LE1+d1+LE2+d2+LE3; x0 = -tot/2; segs = []; X, R, K = [], [], []; fl = lambda x: np.stack([x, 3.2*np.sin(x*.052+t*.5)+1.2*np.sin(x*.12-t*.4), 3*np.sin(x*.04+1+t*.3)], 1); ex, inn = C(CO["exon"]), C(CO["intron"]); cur = x0; lab = {}
    def seg(L_, name, col, sd): nonlocal cur; n = int(L_/sp); x = cur+np.linspace(0, L_, n); P = fl(x); b = rnabeads(P, col, sd); X.append(b[0]); R.append(b[1]); K.append(b[2]); lab[name] = P[n//2]; cur += L_; return P
    P1 = seg(LE1, "e1", ex, 0); a1 = cur; cur += d1; P2 = seg(LE2, "e2", ex, 200); a2 = cur; cur += d2; P3 = seg(LE3, "e3", ex, 500); junc = []
    for nm, a, d, L_, cut, sd in (("i1", a1, d1, LI1, cut1, 900), ("i2", a2, d2, LI2, cut2, 1300)):
        n = int(L_/sp); q = arc(d, L_, n); w = 1-ss(.75, 1, d/L_); base = fl(a+q[:, 0]*1.); P = np.stack([a+q[:, 0], base[:, 1]*(1-w)+w*lerp(fl(np.array([a]))[0, 1], fl(np.array([a+d]))[0, 1], .5)+q[:, 1], base[:, 2]-3*np.sin(np.linspace(0, np.pi, n))*w], 1); s = t-tc-(.35 if nm == "i2" else 0); 
        if cut > 0: c0 = P.mean(0); P = (P-c0)@rot([.2, .3, 1], .25*max(s, 0)).T*(1-.12*cut)+c0+np.array([-4 if nm == "i1" else 6, 11*se(0, 2.5, s)+2*max(s, 0), -4*cut])
        kp = 1-ss(1.6, 3.2, s); lab[nm] = P[n//2]; junc.append(fl(np.array([a+d/2]))[0])
        if kp > 0: b = rnabeads(P, inn, sd); f_ = np.random.default_rng(1).uniform(size=len(b[0])) < kp; X.append(b[0][f_]); R.append(b[1][f_]); K.append(b[2][f_])
    nt = int(46*tail/sp); 
    if nt > 2: xx = cur+np.linspace(0, 46*tail, nt); b = rnabeads(fl(xx), C("#ffe9b8"), 3000); X.append(b[0]); R.append(b[1]); K.append(b[2]); lab["tail"] = fl(xx)[-1]
    cd = keys(t, (t0, 250), (tl-.4, 236), (tc+.3, 178), (tj+1., 165), (tp+.3, 170)); az = .2*np.sin((t-t0)*.13-.6); cy = 12*k2*(1-j); cx = 14*tail
    f.begin((cx+cd*np.sin(az), cy+cd*.1, -cd*np.cos(az)), (cx, cy, 0), fov=.62, aperture=1.0, sh_r=110, **{**NUCENV, "fog0": cd+10, "fog1": cd+260, "ao_r": 3.4}); f.draw(dyn("pre", np.concatenate(X), np.concatenate(R), np.concatenate(K)), inst([0, 0, 0]))
    for i, jn in enumerate(junc): b = se(A("s2")-.7+.4*i, tl+.5+.4*i, t); go = se(tj+.7, tj+2.4, t); p = jn+np.array([0, -1, 21.])+np.array([(-60, 60)[i], 80, 70])*(1-b)+np.array([(-70, 60)[i], -70, 80])*go; f.draw(splo(), inst(p, rot([.2, 1, .1], i*2.2+.12*np.sin(t*.8)+(1-b)*2), 1.55)) if b > 0 and go < .99 else None
    for i, (jn, tt) in enumerate(zip(junc, (tc+.55, tc+.9))): g = pulse(tt-.15, tt+.05, tt+.1, tt+.9, t); f.spr(jn-[0, 0, 4], 13, np.array([1.3, .95, .4])*g, 2) if g > 0 else None
    cp = P1[0]-[2, 0, 0]; g = ss(W("s3", "cap")-.5, W("s3", "cap"), t); f.draw(dotm(), inst([cp, cp-[2.2, .8, 0]], s=[3.6*g+.01, 2.6*g+.01], tint=C("#66e0c0"), mix=1, em=.35)) if g > 0 else None; f.spr(cp, 10, np.array([.2, .9, .7])*g*.7, 2) if g > 0 else None
    fb, C_, R_ = fiber(2); m, _ = nucleosome()
    for i, p in enumerate([(-150, 80, 190), (130, -90, 200), (170, 90, 240), (-90, -100, 180)]): G = rot([.3, 1, .1], i*1.7+t*.01); f.draw(fb, inst(p, G, 1.3, mul=.7), 0); f.draw(m, inst(C_@G.T*1.3+p, G@R_, 1.3, mul=.7), 0)
    a = pulse(W("s1", "useful")-.2, W("s1", "useful")+.4, A("s2")-.3, A("s2")+.1, t); a2_ = pulse(W("s1", "two"), W("s1", "two")+.5, tl-.1, tl+.3, t)
    ov(lambda o: ([o.label(f, lab[k_], n_, None, a, 60, 130, CO["exon"]) for k_, n_ in (("e1", "exon 1"), ("e2", "exon 2"), ("e3", "exon 3"))], [o.label(f, lab[k_], n_, None, a2_, 60, -130, "#9fb4ea") for k_, n_ in (("i1", "intron 1"), ("i2", "intron 2"))]))
    b = pulse(W("s2", "called")+.2, W("s2", "called")+.8, tc-.2, tc+.2, t); ov(lambda o: o.label(f, junc[1]+f.u*12+f.r*8, "Spliceosome", None, b, 170, -120, "#b9adff"))
    c1_ = pulse(W("s3", "cap")-.1, W("s3", "cap")+.4, tp-.3, tp, t); c2_ = pulse(W("s3", "tail")-.1, W("s3", "tail")+.4, tp-.3, tp, t); ov(lambda o: (o.label(f, cp, "cap", None, c1_, 80, -120, "#66e0c0"), o.label(f, lab["tail"], "poly-A tail", None, c2_, -60, -120, "#ffe9b8") if "tail" in lab else None)); dust(f, t, (0, 0, 0), (150, 70, 60), 140, .6, (.3, .35, .8)); ov(lambda o: o.fade(ss(tp-.3, tp, t)))
# ---- nuclear pore
@memo
def npc():
    import gemmi
    def go():
        d = coarse(load("5A9Q")); k = np.unique(d["ch"], return_inverse=True)[1]*10000+np.maximum(d["seq"], 0)//3; _, iv = np.unique(k, return_inverse=True); n = np.bincount(iv); x = np.stack([np.bincount(iv, d["x"][:, i]) for i in range(3)], 1)/n[:, None]; ci = np.bincount(iv, np.unique(d["ch"], return_inverse=True)[1])/n; st = gemmi.read_structure(f"{PDB}/5A9Q.cif.gz"); ops = [(np.array(o.transform.mat.tolist()), np.array(o.transform.vec.tolist())/10) for o in st.assemblies[0].generators[0].operators]; return x, ci.astype(int), ops
    x, ci, ops = cached("5A9Q_s", go); Y = np.concatenate([x@R.T+v for R, v in ops]); c0 = Y.mean(0); _, _, Vt = np.linalg.svd(Y[::7]-c0, full_matrices=False); Vt[2] = np.cross(Vt[0], Vt[1]); Y = (Y-c0)@Vt.T; pal = np.array([C(q) for q in ("#4fae9f", "#5f8fd8", "#8f78d8", "#57b8d0", "#6fc28a", "#7f8fe0")]); return Model(Y, .92, np.tile(pal[ci % 6], (8, 1))), np.linalg.norm(Y[:, :2], axis=1).min(), np.abs(Y).max(0)
@memo
def envelope():
    r = np.random.default_rng(0); H_, r0 = 13., 57.; g = np.stack(np.meshgrid(np.arange(-250, 250, 2.6), np.arange(-250, 250, 2.6), indexing="ij"), -1).reshape(-1, 2)+r.normal(size=(193**2, 2))*.5; rr = np.linalg.norm(g, axis=1); P, K = [], []; g = g[rr > r0]; wob = 3*np.sin(g[:, 0]*.03)*np.cos(g[:, 1]*.035)
    for s in (1, -1): P.append(np.stack([g[:, 0], g[:, 1], s*H_+wob*np.clip((np.linalg.norm(g, axis=1)-r0)/60, 0, 1)], 1))
    a = np.concatenate([np.stack([np.arange(0, 2*np.pi, 2.6/r0), np.full(int(np.ceil(2*np.pi/(2.6/r0))), q)], 1) for q in np.linspace(-np.pi/2, np.pi/2, 16)]); P.append(np.stack([(r0-H_*np.cos(a[:, 1]))*np.cos(a[:, 0]), (r0-H_*np.cos(a[:, 1]))*np.sin(a[:, 0]), H_*np.sin(a[:, 1])], 1)); P = np.concatenate(P); return Model(P, 1.75, C("#a9823f")*r.uniform(.85, 1.1, (len(P), 1)))
def _pore(f, t, ov, tp, te):
    m, rin, ext = npc(); s = t-tp; f.begin((95-9*s, 62-4*s, 205-12*s), (0, -4, 8), fov=.66, aperture=1.1, fog0=190, fog1=520, ao_r=7, sh_r=130, **{k: v for k, v in NUCENV.items() if k not in ("fog0", "fog1", "ao_r")}); f.draw(envelope(), inst([0, 0, 0])); f.draw(m, inst([0, 0, 0]))
    r = np.random.default_rng(7); G = []
    for i in range(72):  # disordered FG strands that fill the central channel
        a0 = i*2.399; z0 = r.uniform(-14, 14); n = 26; u = np.linspace(0, 1, n)[:, None]; p0 = np.array([42*np.cos(a0), 42*np.sin(a0), z0]); p1 = p0*[.28, .28, 1]+r.normal(size=3)*[7, 7, 5]; q = p0*(1-u)+p1*u+(np.sin(u*r.uniform(5, 11, 3)+r.uniform(0, 6, 3)+t*r.uniform(.6, 1.4, 3))*4.5*np.sin(u*np.pi*.9)); G.append(q)
    G = np.concatenate(G); f.draw(dotm(), inst(G, s=.85, tint=C("#6f8fd8"), mix=1), 0)
    path = catmull([(0, -10, -260), (6, 4, -120), (-2, 2, -50), (0, 0, 0), (3, -2, 45), (-14, 6, 85), (-34, -8, 118), (-22, -34, 150), (30, -30, 190), (80, -20, 230)], 2400); L_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]); head = keys(t, (tp, 235), (te+.5, 470)); n = 330; q = head-np.arange(n)*.95; q = q[q > 0]; P = np.stack([np.interp(q, L_, path[:, i]) for i in range(3)], 1); i = np.arange(len(q)); free = np.clip(np.abs(P[:, 2])/60, .12, 1)[:, None]; P = P+free*np.stack([4*np.sin(i*.09+t*.8), 4*np.cos(i*.075-t*.7), 2*np.sin(i*.11)], 1); b = rnabeads(P, np.where((i > 262)[:, None], C("#ffe9b8"), C(CO["exon"])), 0, 1.6); f.draw(dyn("mex", *b), inst([0, 0, 0])); f.draw(dotm(), inst(P[0], s=3., tint=C("#66e0c0"), mix=1, em=.4)); f.spr(P[0], 11, (.1, .6, .45), 2)
    r = np.random.default_rng(4); q = r.uniform(-1, 1, (70, 3))*[190, 110, 30]+[0, 0, 45]+3*np.sin(t*.5+r.uniform(0, 6, (70, 3))); q = q[np.linalg.norm(q[:, :2], axis=1) > 55]
    for e in range(4): f.draw(prot(ENZ[e], None, ["#4b5a92", "#5b4f94", "#3f6f8f", "#6b4f86"][e]), inst(q[e::4], randrot(r, len(q[e::4])), 1.3), 0)
    dust(f, t, (0, 0, 60), (150, 80, 90), 150, .6, (.5, .4, .6)); a = pulse(W("s3", "pore")-.6, W("s3", "pore"), te-.6, te-.1, t); ov(lambda o: (o.label(f, np.array([48, 34, 18]), "Nuclear pore", None, a, 150, -110), o.label(f, P[0], "finished mRNA", None, pulse(tp+.8, tp+1.4, te-.6, te-.1, t), -170, -90, "#ffd75e"), o.fade(1-ss(tp, tp+.35, t))))
