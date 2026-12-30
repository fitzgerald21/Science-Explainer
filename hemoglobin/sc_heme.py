"""Heme synthesis. One set of atoms is tracked from glycine + succinyl-CoA through all eight steps to its crystallographic
position in heme (PDB 2DN2). Hydrogens are omitted except the six removed in step 7. Units: nanometres."""
from assets import *
from timeline import *
U = "ABCD"; LET = dict(A="B", B="C", C="D", D="A")  # biosynthetic ring -> PDB ring letter
ROLES = ["N", "aa", "ba", "bp", "ap", "me", "ca", "cb", "cg", "o1", "o2", "ms", "xc", "xo1", "xo2", "nx", "okA", "okP"]; RI = {r: i for i, r in enumerate(ROLES)}
SA = ["nx", "ms", "aa", "ba", "me", "xc"]; SP = ["N", "ap", "bp", "ca", "cb", "cg"]
def coo(c, d, ax): d = nrm(d); p = nrm(np.cross(ax, d)); return c+.125*(.5*d+.866*p), c+.125*(.5*d-.866*p)
@memo
def geo():
    d = hbdata(); d = sub(d, (d["ch"] == "A") & (d["res"] == "HEM")); X = {n: x for n, x in zip(d["an"], d["x"])}; core = np.stack([X[n] for n in ("NA", "NB", "NC", "ND")]); c0 = core.mean(0); al = np.stack([v for k, v in X.items() if k[0] == "C" and k[1].isdigit()]); _, _, Vt = np.linalg.svd(al-c0, full_matrices=False); z = Vt[2]; x = nrm((X["NB"]-X["ND"])-z*((X["NB"]-X["ND"])@z)); x = rot(z, np.pi/4)@x; y = np.cross(z, x); B = np.stack([x, y, z]); X = {k: B@(v-c0) for k, v in X.items()}; ez = np.array([0, 0, 1.]); P = np.zeros((4, len(ROLES), 3))
    if X["CAA"][1] > 0: X = {k: v*[-1, -1, 1] for k, v in X.items()}
    for i, u in enumerate(U):
        L_ = LET[u]; fl = u == "D"; g = dict(N="N"+L_, aa=("C4" if fl else "C1")+L_, ba=("C3" if fl else "C2")+L_, bp=("C2" if fl else "C3")+L_, ap=("C1" if fl else "C4")+L_, me="CM"+L_, ca="CA"+L_, cb="CB"+L_, ms="CH"+L_)
        q = {k: X[v]*[1, 1, .55] for k, v in g.items()}
        if "CG"+L_ in X: q["cg"], q["o1"], q["o2"] = X["CG"+L_], X["O1"+L_], X["O2"+L_]
        else: dr = nrm(nrm(q["cb"]-q["ca"])+.9*nrm(q["ca"]-q["bp"])*[1, 1, 0]); q["cg"] = q["cb"]+.152*dr; q["o1"], q["o2"] = coo(q["cg"], dr, ez)
        dm = nrm(nrm(q["me"]-q["ba"])+[0, 0, .75*(-1)**i]); q["xc"] = q["me"]+.152*dm; q["xo1"], q["xo2"] = coo(q["xc"], dm, ez); q["nx"] = q["ms"]+.147*nrm(q["ms"]-q["aa"]+.35*nrm(q["ms"])); q["okA"] = q["aa"]+[0, 0, .3]; q["okP"] = q["bp"]+[0, 0, -.3]
        P[i] = [q[r] for r in ROLES]
    return P, X
def kab(A_, B_): a, b = A_.mean(0), B_.mean(0); u, _, Vt = np.linalg.svd((A_-a).T@(B_-b)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T@u.T))]); R = Vt.T@D@u.T; return R, b-R@a
def zig(with_o=True): x = np.stack([np.arange(6)*.127, .042*(-1.)**np.arange(6), np.zeros(6)], 1); return x, x[2]+[0, .123*np.sign(x[2, 1]), 0], coo(x[5], x[5]-x[4], np.array([0, 0, 1.]))
@memo
def ala():  # extended ALA conformers, best-fitted onto the ring they are about to form
    P, _ = geo(); out = np.zeros_like(P); x, ok, oo = zig()
    for i in range(4):
        for S_, k, o in ((SA, "okA", ("xo1", "xo2")), (SP, "okP", ("o1", "o2"))):
            R, tt = kab(x, P[i, [RI[r] for r in S_]]); 
            for r, v in zip(S_, x): out[i, RI[r]] = R@v+tt
            out[i, RI[k]] = R@ok+tt; out[i, RI[o[0]]], out[i, RI[o[1]]] = R@oo[0]+tt, R@oo[1]+tt
    return out
EL = np.array(["N" if r in ("N", "nx") else "O" if r[0] == "o" or r[:2] == "xo" else "C" for r in ROLES]); ISA = np.array([r in SA+["okA", "xo1", "xo2"] for r in ROLES])
def flipunit(X):  # rotate a pyrrole unit 180 deg about its own N axis
    pass
T_ = {}
def times():
    if T_: return T_
    w = W; T_.update(j1=w("h1", "joins"), a2=A("h2")+.4, l2=w("h2", "lock"), r2=w("h2", "close"), c3=w("h3", "strung")-.9, bite=w("h4", "bites"), ring=w("h4", "giant"), flip=w("h4", "last"), t5=w("h5", "trims"), mito=w("h5", "back"), t6=w("h5", "trims", 1), t7=w("h5", "strips"), col=w("h6", "color"), fe=w("h7", "slips"), fe2=w("h7", "center")); return T_
def state(t):
    """positions, visibility for every tracked atom at time t"""
    P, X = geo(); E, Q = ala(), P.copy(); T = times(); vis = np.ones((4, len(ROLES))); idx = lambda r: RI[r]; free = np.zeros((4, 3))
    for i in range(4):  # fold: two ALA -> pyrrole
        f0 = se(T["l2"], T["r2"]+.9, t) if i == 0 else 1.; sep = 1-se(T["a2"], T["l2"]+.4, t) if i == 0 else 0.; q = lerp(E[i], P[i], f0); ca, cp = q[ISA].mean(0), q[~ISA].mean(0); dv = nrm(cp-ca); q[ISA] -= dv*.18*(1-f0); q[~ISA] += dv*(.18*(1-f0)+2.6*sep)
        for k, o in (("okA", 1), ("okP", -1)):  # the two ketone oxygens leave as water
            g = se(T["r2"]-.3, T["r2"]+1.3, t) if i == 0 else 1.; a = "aa" if k == "okA" else "bp"; q[idx(k)] = lerp(E[i, idx(k)] if f0 < .5 else q[idx(a)]+[0, .02*o, .125*o], q[idx(a)]+[.3*o, .5, .8*o], g) if g > 0 else q[idx(k)]; vis[i, idx(k)] = 1-ss(.35, 1, g)
        Q[i] = q
    # flip of ring D about its own axis, then opening of the macrocycle about the bridging carbons
    ph = np.pi*(1-se(T["flip"]-.2, T["flip"]+1.3, t)); q = Q[3]; o = P[3, idx("N")]; ax = nrm((P[3, idx("ba")]+P[3, idx("bp")])/2-o); k = np.array([r not in ("ms", "nx") for r in ROLES]); Q[3][k] = (q[k]-o)@rot(ax, ph).T+o
    op = 1-se(T["bite"]-.2, T["ring"]+.7, t)*.80-se(T["flip"]+.2, T["flip"]+1.5, t)*.20; ez = np.array([0, 0, 1.]); th = .62*op; tw = .30*op
    def turn(units, piv, ang, twist, extra=()): R = rot(ez, ang)@rot(nrm(piv), twist); 
    m = {u: P[U.index(u), idx("ms")].copy() for u in U}
    def rotabout(ids, msids, piv, R):
        for i in ids: Q[i] = (Q[i]-piv)@R.T+piv
    sgn = np.sign(np.cross(m["B"], m["C"])[2]) or 1
    RD = rot(ez, sgn*-th*1.0)@rot([1, .3, 0], tw); p = Q[3, idx("ms")].copy(); rotabout([3], [], p, RD); p = Q[2, idx("ms")].copy(); rotabout([2, 3], [], p, rot(ez, sgn*-th)@rot([.2, 1, 0], -tw)); p = Q[1, idx("ms")].copy(); q0 = Q[1, idx("ms")].copy(); Q[0] = (Q[0]-p)@(rot(ez, sgn*th)@rot([1, -.2, 0], -tw)).T+p
    cen = Q.reshape(-1, 3).mean(0) if op > .001 else np.zeros(3); Q -= lerp(np.zeros(3), Q[:, [idx(r) for r in ("N", "aa", "ap")]].mean((0, 1)), op)
    # separate pyrroles flying in
    for i in range(4):
        jn = T["c3"]+.55*(i-1); jj = se(jn, jn+1.25, t) if i else 1.; c = Q[i, :5].mean(0); 
        if i: fr = np.array([[0, 0, 0], [2.6, 1.5, 1.6], [3.4, -1.7, 1.0], [-3.2, -1.7, 1.4]][i])+.08*np.sin(t*1.1+i*np.array([1, 2, 3])); app = se(A("h3")-1.0+.25*i, A("h3")+.6+.25*i, t); R = rot(nrm(np.array([1, i, .5])), (1-jj)*(2.2+.4*np.sin(t*.5+i))); Q[i] = (Q[i]-c)@R.T+c+fr*(1-jj)*(1+1.4*(1-app)); vis[i] *= app
        else: s0 = 1-se(T["c3"]-1.2, T["c3"]+.6, t); Q[0] = (Q[0]-c)+lerp(c, np.zeros(3), s0) if s0 > 0 else Q[0]
        g = se(jn+.5, jn+2.4, t) if i else se(T["c3"]+.4, T["c3"]+2.3, t); d = nrm(Q[i, idx("nx")]-Q[i, idx("ms")]); Q[i, idx("nx")] += (d*.6+np.array([.25*(-1)**i, .7, -.5]))*g; vis[i, idx("nx")] *= 1-ss(.4, 1, g)
    # decarboxylations: step 5 takes the four acetates, step 6 two of the propionates
    for i in range(4):
        for C_, O1, O2, an, t0, on in (("xc", "xo1", "xo2", "me", T["t5"]+.14*i, 1), ("cg", "o1", "o2", "cb", T["t6"]+.3*i, i < 2)):
            if not on: continue
            g = se(t0, t0+2.0, t); a, b, c, d = (Q[i, idx(r)].copy() for r in (C_, O1, O2, an)); dr = nrm(a-d); a2 = a+(dr*1.1+np.array([0, .25, -.5]))*g; l = ss(0, .3, g); ax = nrm(b-c); Q[i, idx(C_)] = a2; Q[i, idx(O1)] = a2+lerp(b-a, ax*.118, l); Q[i, idx(O2)] = a2+lerp(c-a, -ax*.118, l); vis[i, [idx(C_), idx(O1), idx(O2)]] *= 1-ss(.5, 1, g)
    return Q, vis, op
@memo
def coa():
    m = [l.split() for l in open(f"{PDB}/COA.sdf").read().split("\n")[4:]]; X = np.array([[float(v) for v in l[:3]] for l in m if len(l) == 9 and l[3] != "H"])/10; e = [l[3] for l in m if len(l) == 9 and l[3] != "H"]; s = e.index("S"); X = X-X[s]; nr = np.argsort(np.linalg.norm(X, axis=1))[:14]; X = X@align(X[nr].mean(0), [.3, -1, .1]).T; return X, e, s
CC = dict(C="#cfd6e4", N="#4f7dff", O="#ff5a48", S="#ffd23e", P="#ff9a3c", H="#ffffff", FE="#ffb040")
def sticks(f, X, el, col, vis, r=1., em=.0, bondmax=.172, fe=None):
    """ball and stick; bonds fade in and out with interatomic distance so reactions read as bonds forming and breaking"""
    k = vis > .02; X, el, col, vis = X[k], np.asarray(el)[k], col[k], vis[k]
    if not len(X): return
    D = np.linalg.norm(X[:, None]-X[None], axis=2); I_, J_ = np.triu_indices(len(X), 1); d = D[I_, J_]; mx = np.where((el[I_] == "S") | (el[J_] == "S") | (el[I_] == "P") | (el[J_] == "P"), .19, bondmax); mx = np.where((el[I_] == "FE") | (el[J_] == "FE"), .225, mx); w = 1-ss(mx, mx+.03, d); b = (w > .02) & ~((el[I_] == "O") & (el[J_] == "O")); I_, J_, w = I_[b], J_[b], w[b]*np.minimum(vis[I_[b]], vis[J_[b]]); rad = np.array([dict(FE=.052, H=.022, N=.037, O=.037, S=.045, P=.043).get(e, .035) for e in el])*r; q = [inst(X, s=rad*vis**.5, tint=col, mix=1, em=em)]
    u = np.linspace(.0, 1., 15); 
    for s in u: q.append(inst(X[I_]*(1-s)+X[J_]*s, s=.0165*r*w**.5, tint=np.where(s < .5, col[I_], col[J_]), mix=1, em=em))
    f.draw(dotm(), np.concatenate(q))
STEPS = [("ALAS2", "ALA", "6HRH", "#c65fb0"), ("ALAD", "porphobilinogen", "1E51", "#4f8fe0"), ("HMBS", "hydroxymethylbilane", "5M7F", "#49b3a0"), ("UROS", "uroporphyrinogen III", "1JR2", "#8a78e0"), ("UROD", "coproporphyrinogen III", "1URO", "#5a9fd8"), ("CPOX", "protoporphyrinogen IX", "2AEX", "#d8845a"), ("PPOX", "protoporphyrin IX", "3NKS", "#d8a84a"), ("FECH", "heme", "2QD1", "#c9504a")]
def stept(): T = times(); return [A("h1"), A("h2"), A("h3"), A("h4"), A("h5"), W("h5", "6")-.35, W("h5", "7")-.35, A("h7"), Z("h8")+.3]
def rail(o, t, a):
    if a <= .003: return
    S_ = stept(); x0, dx, y = 515, 127, 1000
    k = sum(t >= s for s in S_[:8])-1; o.line(x0, y, x0+7*dx, y, a*.35, w=2)
    for i in range(8):
        on = ss(S_[i], S_[i]+.4, t); cur = on*(1-ss(S_[i+1], S_[i+1]+.4, t)) if i < 7 else on; x = x0+i*dx; o.dot(x, y, 15+5*cur, a, "#241a3a" if on < .5 else "#ff7a4a" if cur > .5 else "#b5563c"); o.ring(x, y, 15+5*cur, a*(.4+.6*on), w=2); o.text(str(i+1), x, y+8, 22, a, font="outfit-600", al="c", shadow=0)
    if k >= 0: e = pulse(S_[k]+.1, S_[k]+.5, S_[k+1]-.25, S_[k+1]+.05, t)*a; n, p, *_ = STEPS[k]; mt = k in (0, 5, 6, 7); o.text(f"Step {k+1}", 84, 940, 30, e, "#ffb347", "outfit-600"); o.text(n, 84, 985, 46, e, font="outfit-600"); o.text("in the mitochondrion" if mt else "in the cytoplasm", 84, 1022, 25, e, "#ffb98a" if mt else "#b9adff", "inter-400"); pd = ss([times()["j1"]+.6, times()["r2"]+.8, times()["c3"]+2.2, times()["flip"]+1, times()["t5"]+1.2, times()["t6"]+1., times()["t7"]+.9, times()["fe2"]+.5][k], [times()["j1"]+1.1, times()["r2"]+1.3, times()["c3"]+2.7, times()["flip"]+1.5, times()["t5"]+1.7, times()["t6"]+1.5, times()["t7"]+1.4, times()["fe2"]+1.][k], t)*e; o.text("makes", 1836, 952, 25, pd, "#d5dcec", "inter-400", "r"); o.text(p, 1836, 995, 40, pd, font="outfit-600", al="r")
def sc_heme(f, t, ov):
    t0, te = SC["heme"]; T = times(); t1 = A("h1")-.35; t9 = W("h9", "exactly")-.45; ov(lambda o: o.chapter("5", "The heme", pulse(t0-.1, t0+.6, te-.6, te-.1, t)))
    if t < t1 or t >= t9: return _matrix(f, t, ov, t0, t1, t9, te)
    ov(lambda o: rail(o, t, pulse(t1+.2, t1+.8, t9-.4, t9, t))); s = t-t1; Q, vis, op = state(t); mt = max(1-ss(T["a2"]-1.0, T["a2"]+.6, t), ss(T["mito"]-.3, T["mito"]+1.3, t)); clr = ss(T["col"]-.6, T["col"]+1.6, t); hem = ss(T["fe2"]-.1, T["fe2"]+.8, t); glow = clr*(1-.3*hem)
    d = keys(t, (t1, 3.3), (T["j1"], 2.7), (T["j1"]+2.4, 2.3), (T["a2"]+1, 2.9), (T["r2"]+1.2, 2.5), (T["c3"]-.5, 6.2), (T["c3"]+2.6, 5.2), (T["flip"]-.3, 4.4), (T["flip"]+1.8, 4.0), (T["t7"]+1.6, 4.0), (T["col"]+2.8, 3.5), (T["fe"]-.8, 3.9), (T["fe2"]+1, 3.6), (A("h8")+1.8, 3.7), (t9, 4.3))
    cA, cB = C("#2a0f08"), C("#0d0a26"); bg = lerp(cB, cA, mt); env = dict(fov=.62, aperture=.045, sh_r=2.6, sh_on=.75, ao_r=.16, ao_i=.8, fog=tuple(bg*.8), fog0=9, fog1=30, bg_top=tuple(bg*.55), bg_bot=tuple(bg*.8), glowc=tuple(lerp(C("#2c2478"), C("#8a3a14"), mt)*.75+np.array([.10, .01, .015])*glow), glowr=.55, keyc=(2.3, 2.2, 2.1), amb_hi=(.7, .72, .85), amb_lo=(.35, .28, .36), rimc=(.8, .8, 1.1), spec=.7, bloom=1., bloom_th=1.)
    lift = .14*ss(A("h8")-.4, A("h8")+1.2, t); f.begin((0, lift, -d), (0, lift-.10*d/3, 0), **env); sw = .28*np.sin(s*.42); beauty = ss(A("h8")-.6, A("h8")+1.5, t); G = rot([1, 0, 0], .42-.12*beauty+.10*np.sin(s*.31))@rot([0, 1, 0], sw+.35*beauty*np.sin((t-A("h8"))*.6))@rot([0, 0, 1], .10*np.sin(s*.2))
    # enzymes: the real structure for each step hangs behind the reaction
    ST = stept()
    for i, (n, p, code, col) in enumerate(STEPS):
        a, b = ST[i], ST[i+1]; e = se(a-.5, a+.9, t); x = se(b-.7, b+.7, t)
        if e > 0 and x < 1: off = np.array([9.5*(1-e)-9.5*x, .6*np.sin(t*.4+i), (8.2 if code != "5M7F" else 8.8)]); f.draw(prot(code, "AB" if code in ("2QD1",) else "A" if code in ("5M7F", "1JR2") else None, col, False), inst(off, rot([.3, 1, .2], i*1.3+.12*s), mul=.42), 0)
    crowd(f, t, (0, 0, 17), np.array([15, 8, 4]), 24, hole=0, cols=("#2f1e34", "#272748", "#38252b", "#213248"), seed=11); dust(f, t, (0, 0, 1), (4, 2.4, 3), 130, .014, tuple(lerp(C("#7a70ff"), C("#ff9a50"), mt)*.8))
    # colours
    col = np.stack([np.tile(C(CC[e]), 1) for e in EL]); col = np.tile(col, (4, 1, 1)); ringc = np.array([r in ("N", "aa", "ba", "bp", "ap", "ms") for r in ROLES]); live = lerp(C("#ff2440"), C("#d60a04"), hem)
    if clr > 0: th = np.arctan2(Q[..., 1], Q[..., 0]); wv = clamp(clr*2.2-((th/6.283) % 1)); m = (EL == "C") & ringc; col[:, m] = col[:, m]*(1-wv[:, m, None])+live*wv[:, m, None]; m2 = (EL == "C") & ~ringc; col[:, m2] = col[:, m2]*(1-.75*wv[:, m2, None])+live*.75*wv[:, m2, None]
    # glycine carboxylate + coenzyme A for the first ALA
    j = se(T["j1"]-.7, T["j1"]+.5, t); lv = se(T["j1"]+.2, T["j1"]+2.4, t); X = Q.reshape(-1, 3).copy(); V = vis.copy(); gi, si = [RI["nx"], RI["ms"]], [RI[r] for r in ("aa", "ba", "me", "xc", "xo1", "xo2", "okA")]; V[1:] *= float(t > A("h3")-1.2); V[0, ~ISA] *= ss(T["a2"]-.3, T["a2"]+.3, t)
    if t < T["c3"]+.6: x0 = X[:len(ROLES)]; X[:len(ROLES)] = x0-x0[ISA].mean(0)*(1-se(T["a2"]-.3, T["l2"]+.3, t))
    extra = []; 
    if t < T["j1"]+2.6:
        X0 = X[:len(ROLES)]; ax1 = nrm(X0[RI["xc"]]-X0[RI["ms"]]); R0 = align(ax1, [1, .12, 0]); w = 1-se(T["j1"]+1.6, T["a2"]+.4, t); Rm = qslerp(np.eye(3), R0, w); X[:len(ROLES)] = X0@Rm.T; X0 = X[:len(ROLES)]; ga = X0[RI["ms"]]; X0[gi] += np.array([-.62, .10, 0])*(1-j); X0[si] += np.array([.42, 0, 0])*(1-j); ga = X0[RI["ms"]]; aa = X0[RI["aa"]]; up = -nrm(nrm(X0[RI["nx"]]-ga)+.9*nrm(np.array([1, .1, 0]))); sd = -nrm(nrm(X0[RI["ba"]]-aa)+nrm(X0[RI["okA"]]-aa))
        gc = ga+.152*nrm(up)+(np.array([-.5, -.9, -.2]))*lv; l = ss(.0, .4, lv); o1, o2 = coo(gc, up, np.array([0, 0, 1.])); axg = nrm(o1-o2); gO = [gc+lerp(o1-gc, axg*.118, l), gc+lerp(o2-gc, -axg*.118, l)]; cx, ce, cs = coa(); so = aa+sd*.177+np.array([1.1, -1.5, .4])*lv; cX = cx@rot([0, 0, 1], -.3*lv).T+so
        extra = [(np.array([gc]+gO), ["C", "O", "O"], 1-ss(.5, 1, lv)), (cX, ce, 1-ss(.5, 1, lv))]
    els = np.tile(EL, 4); cols = col.reshape(-1, 3); Vf = V.reshape(-1)
    if extra: 
        for x, e, v in extra: X = np.concatenate([X, x]); els = np.concatenate([els, e]); cols = np.concatenate([cols, np.stack([C(CC[q]) for q in e])]); Vf = np.concatenate([Vf, np.full(len(x), v)])
    # iron
    fd = se(T["fe"]-.9, T["fe2"]+.1, t); fz = np.array([0, 0, 0.])+np.array([.5, 1.3, -.9])*(1-fd)
    if t > T["fe"]-1.6: k_ = ss(T["fe"]-1.6, T["fe"]-.9, t); X = np.concatenate([X, fz[None]]); els = np.append(els, "FE"); cols = np.concatenate([cols, C(CC["FE"])[None]]); Vf = np.append(Vf, k_)
    # step 7: six hydrogens leave (four bridge carbons, two nitrogens)
    h7 = se(T["t7"]-.1, T["t7"]+1.9, t)
    if ST[5]+.2 < t < T["t7"]+2: src = [Q[i, RI["ms"]] for i in range(4)]+[Q[0, RI["N"]], Q[2, RI["N"]]]; b_ = [nrm(p)*.7+np.array([0, 0, -1.]) for p in src[:4]]+[np.array([0, 0, -1.])]*2; hX = np.array([p+.105*nrm(d_)+(nrm(d_)*1.0+np.array([0, .3, -.3]))*h7 for p, d_ in zip(src, b_)]); hv = ss(ST[5]+.2, ST[5]+1, t)*(1-ss(.55, 1, h7)); X = np.concatenate([X, hX]); els = np.concatenate([els, ["H"]*6]); cols = np.concatenate([cols, np.ones((6, 3))]); Vf = np.concatenate([Vf, np.full(6, hv)]); f.spr(hX@G.T, .09, np.array([.6, .8, 1.])*hv*h7*(1-h7)*4, 2)
    Y = X@G.T; sc = 1.22; sticks(f, Y, els, cols, Vf, sc, em=.10+.34*glow*(1-.3*hem)); 
    if glow > 0:  # delocalised electrons racing round the macrocycle
        order = []; 
        for i in range(4): order += [Q[i, RI["ms"]], Q[i, RI["aa" if i < 3 else "ap"]], Q[i, RI["N"]], Q[i, RI["ap" if i < 3 else "aa"]]]
        L_ = catmull(np.array(order+order[:1]), 400)@G.T; n = 26; ph = (np.arange(n)/n+t*.32) % 1; act = pulse(T["col"]+.6, T["col"]+1.6, T["fe"]-.4, T["fe"]+.6, t); f.spr(L_[(ph*399).astype(int)], .075, np.array([1.5, .55, .75])*act, 1.6); f.spr([0, 0, .15], .95, np.array([.6, .03, .07])*glow*.22, 2.2)
    if t > T["fe"]-1.6: f.spr(fz@G.T, .20, np.array([1, .55, .12])*(.55+.9*pulse(T["fe2"]-.1, T["fe2"]+.1, T["fe2"]+.2, T["fe2"]+1.2, t)), 2.); fl = pulse(T["fe2"]-.05, T["fe2"]+.1, T["fe2"]+.15, T["fe2"]+1.3, t); f.spr([0, 0, -.1], 1.7, np.array([1., .3, .1])*fl*.4, 2)
    lb = lambda p, n, sub_, a, dx, dy, c="#ffffff": ov(lambda o: o.label(f, p, n, sub_, a, dx, dy, c, 36))
    lb(Y[RI["ms"]], "Glycine", "the simplest amino acid", pulse(W("h1", "glycine")-.1, W("h1", "glycine")+.4, T["j1"]-.5, T["j1"], t), -150, -170, "#9fc0ff"); lb(Y[RI["me"]], "Succinyl-CoA", "from the energy cycle", pulse(W("h1", "CoA")-.5, W("h1", "CoA"), T["j1"]-.5, T["j1"], t), 170, -170, "#ffd97a"); lb(Y[RI["aa"]], "ALA", "aminolevulinic acid", pulse(W("h1", "called"), W("h1", "called")+.5, T["a2"]-.4, T["a2"], t), 190, -170)
    lb(Y[RI["N"]], "Pyrrole ring", None, pulse(T["r2"]+.9, T["r2"]+1.4, A("h3")-.5, A("h3")-.1, t), 230, -170); lb(Y[3*18+RI["N"]], "flipped", None, pulse(T["flip"]+.3, T["flip"]+.8, T["t5"]-.9, T["t5"]-.4, t), -260, 60, "#b9adff"); 
    if t > T["t5"]-.5: lb(Y[18*1+RI["xc"]], "CO2", "four trimmed away", pulse(T["t5"]+.1, T["t5"]+.4, T["t5"]+.9, T["t5"]+1.2, t), 150, -60); lb(Y[RI["cg"]], "CO2", "two more", pulse(T["t6"]+.1, T["t6"]+.4, T["t6"]+.8, T["t6"]+1.1, t), 150, -60)
    lb(fz@G.T, "Iron", None, pulse(T["fe"]-1.1, T["fe"]-.6, T["fe2"], T["fe2"]+.4, t), 170, -90, "#ffc45a"); b8 = pulse(W("h8", "")+.45, W("h8", "")+1.1, t9-.5, t9-.1, t); ov(lambda o: (o.text("HEME", 960, 190, 104, b8, "#ff7a62", "outfit-600", "c", 24), o.fade(max(1-ss(t1, t1+.4, t), ss(t9-.35, t9, t)))))
def _matrix(f, t, ov, t0, t1, t9, te):
    from sc_iron import mito, PENV; from sc_cells import hemebig; first = t < t1; s = t-(t0 if first else t9)
    e0, g0 = ((-28+5*s, -182+3*s, -84+7*s), (4, -178, 10)) if first else ((14-2.2*s, -172+2.*s, -52-1.0*s), (6, -150+1.*s, 10)); f.begin(e0, g0, fov=.72, aperture=.55, sh_r=80, **{**PENV, "fog": (.09, .03, .015), "bg_top": (.09, .03, .02), "bg_bot": (.12, .04, .015), "glowc": (.35, .12, .04), "fog0": 60, "fog1": 260, "ao_r": 3.}); mito(f, t); r = np.random.default_rng(5); n = 26; q = r.uniform(-1, 1, (n, 3))*[70, 34, 22]+[0, -186, 26]; q += 1.5*np.sin(t*.6+r.uniform(0, 6, (n, 3)))
    for i, c in enumerate(("6HRH", "2AEX", "3NKS", "2QD1")): f.draw(prot(c, None, dict(zip(("6HRH", "2AEX", "3NKS", "2QD1"), ("#c65fb0", "#d8845a", "#d8a84a", "#c9504a")))[c]), inst(q[i::4], rotfield(q[i::4], t*.2+i), 1.15)); 
    n = 40; h = r.uniform(-1, 1, (n, 3))*[17, 24, 14]+[8, -170, 12]; h += 1.2*np.sin(t*.8+r.uniform(0, 6, (n, 3))); 
    if not first: h[:, 1] += np.minimum(s*2.2*r.uniform(.4, 1.3, n), np.maximum(-141.5-h[:, 1]-0, 0)); f.draw(hemebig(), inst(h, rotfield(h, t*.7+h[:, 0]), 2.6, em=.35)); f.spr(h, 2.6, np.array([.9, .12, .06])*.55, 2); a = pulse(t9+1.4, t9+2, te-.6, te-.1, t); ov(lambda o: (o.label(f, np.array([10, -140, 2]), "The way out?", "still being worked out", a, 260, 150, "#ffb98a", 38), o.text("?", 960, 300, 190, a*.95, "#ffd9b0", "outfit-300", "c")))
    dust(f, t, (0, -180, 0), (60, 34, 40), 150, .35, (.9, .45, .15)); ov(lambda o: o.fade(ss(t1-.35, t1, t) if first else 1-ss(t9, t9+.4, t)))
