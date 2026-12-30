"""Iron: transferrin capture, endocytosis, release, hand-off to the mitochondrion. Units: nanometres."""
from assets import *
from timeline import *
from scipy.ndimage import gaussian_filter1d
R0 = 36.; RHO0 = 2*R0
def profile(c, y_off=0.):
    """revolved membrane profile. The patch rho<RHO0 keeps its area while it curls from flat (c=0) to a closed sphere (c=1)"""
    rho = np.linspace(0, 230, 1400); th0 = max(c, 1e-3)*np.pi; R = RHO0/(2*np.sin(th0/2)); inn = rho <= RHO0; th = 2*np.arcsin(np.minimum(rho/(2*R), 1)); r = np.where(inn, R*np.sin(th), np.sqrt(np.maximum(rho**2-RHO0**2+(R*np.sin(th0))**2, 0))); y = np.where(inn, R*(np.cos(th0)-np.cos(th)), 0.)
    if c < .985:
        w = 42; a = np.concatenate([[-r[w:0:-1], y[w:0:-1]], [r, y]], 1); a = gaussian_filter1d(a, 11, axis=1, mode="nearest")[:, w:]; b = ss(0, 40, np.abs(rho-RHO0)); r, y = a[0]*(1-b)+r*b, a[1]*(1-b)+y*b; r[0] = 0
    dr, dy = np.gradient(r), np.gradient(y); 
    if c >= .985: k = np.searchsorted(rho, RHO0); dr[k], dy[k] = 1, 0; dr[k-1], dy[k-1] = dr[k-2], dy[k-2]
    dy[:12] *= np.linspace(0, 1, 12); l = np.hypot(dr, dy)+1e-9; return rho, r, y+np.where(inn, y_off, 0), -dy/l, dr/l
@memo
def sheet():  # lipid sites on the back half (we look at the cut face)
    r = np.random.default_rng(0); s = 1.32; g = np.stack(np.meshgrid(np.arange(-215, 215, s), np.arange(0, 120, s), indexing="ij"), -1).reshape(-1, 2); g = g+r.normal(size=g.shape)*.22; g[:, 1] = np.abs(g[:, 1]); rho = np.linalg.norm(g, axis=1); k = rho < 222; return rho[k], np.arctan2(g[k, 1], g[k, 0]), r.uniform(.86, 1.1, k.sum())
def place(prof, rho, ph, h=0.): R_, r, y, nr, ny = prof; a, b, c, d = (np.interp(rho, R_, q) for q in (r, y, nr, ny)); cs, sn = np.cos(ph), np.sin(ph); N = np.stack([c*cs, d, c*sn], -1); return np.stack([a*cs, b, a*sn], -1)+N*np.asarray(h)[..., None], N
def bilayer(f, key, P, N, v, ch="#3f9a94", ct="#e6d9a2", s=1.): 
    from sc_gene import dyn
    n = len(P); f.draw(dyn(key, np.concatenate([P+N*2.0, P-N*2.0, P+N*.75, P-N*.75]), np.concatenate([np.full(2*n, .84*s), np.full(2*n, .66*s)]), np.concatenate([C(ch)*v[:, None]]*2+[C(ct)*v[:, None]]*2)), inst([0, 0, 0]))
@memo
def tfc():
    d = cached("1SUV_h", lambda: load("1SUV", het=True)); d = dict(d); x = d["x"]; tf = ~np.isin(d["ch"], ["A", "B"]); ax = x[np.isin(d["ch"], ["A", "B"])].mean(0); X = np.stack([x[:, 0]-ax[0], -(x[:, 2]-ax[2]), x[:, 1]-ax[1]], 1); lo = X[:, 1].min(); X[:, 1] -= lo-1.2; a = np.arctan2(X[d["ch"] == "A"][:, 2].mean(), X[d["ch"] == "A"][:, 0].mean()); X = X@rot([0, 1, 0], a+.5).T; fe = d["el"] == "FE"; hal = [np.isin(d["ch"], q) & ~fe for q in (["C", "E"], ["D", "F"])]; out = {}
    rc = ~tf; out["R"] = Model(X[rc], d["r"][rc], tone(sub(d, rc), CO["tfr"], .14)); cr = coarse(sub(dict(d, x=X), rc)); out["Rc"] = Model(cr["x"], cr["r"], tone(cr, CO["tfr"], .14)); out["cen"] = []; out["fe"] = []; out["T"] = []; out["Tc"] = []
    for i, q in enumerate(hal): c0 = X[q].mean(0); out["cen"].append(c0); out["T"].append(Model(X[q]-c0, d["r"][q], tone(sub(d, q), CO["tf"], .16))); co = coarse(sub(dict(d, x=X-c0), q)); out["Tc"].append(Model(co["x"], co["r"], tone(co, CO["tf"], .16))); F_ = X[fe & np.isin(d["ch"], (["C", "E"], ["D", "F"])[i])]; out["fe"].append(F_)
    return out
SITES = [(3, 1.5), (27, .55), (27, 2.55), (44, 1.35), (50, 2.3), (52, .35), (60, 1.75), (57, 2.95), (68, 1.0), (92, .4), (100, 2.75), (120, 1.7), (125, .7), (112, 2.3)]
def rnd(i, k=0): x = np.sin(i*91.7+k*47.3)*43758.5453; return x-np.floor(x)
YV = -84.
def mito(f, t, glow=0.):
    r = np.random.default_rng(2)
    def build():
        x = np.linspace(-1, 1, 900)*175; out = np.stack([x, -126-.0011*x**2], 1); inn = []; X0 = -172.
        for k, cx in enumerate((-128, -76, -24, 34, 88, 140)): dep = (58, 78, 62, 84, 66, 56)[k]; w = 6.5; top = lambda q: -138.5-.0011*q*q; inn += [(cx-15, top(cx-15)), (cx-w-2, top(cx)-1.5), (cx-w, top(cx)-9), (cx-w+1, top(cx)-dep+8), (cx-w*.7, top(cx)-dep), (cx+w*.7, top(cx)-dep), (cx+w-1, top(cx)-dep+8), (cx+w, top(cx)-9), (cx+w+2, top(cx)-1.5), (cx+15, top(cx+15))]
        return out, catmull(inn, 2600)
    if "mito" not in _m:
        A_, B_ = build(); M = []
        for P, ch, sg in ((A_, "#b8683a", 1), (B_, "#e08a4e", 1)):
            l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = int(l[-1]*66/1.32**2); u = np.arange(n)*.6180339 % 1*l[-1]; z = (np.arange(n)+.5)/n*66; p = np.stack([np.interp(u, l, P[:, i]) for i in (0, 1)], 1); T = nrm(np.gradient(P, axis=0)); tt = nrm(np.stack([np.interp(u, l, T[:, i]) for i in (0, 1)], 1)); N = np.stack([-tt[:, 1], tt[:, 0], 0*z], 1); Q = np.concatenate([p, z[:, None]], 1); v = r.uniform(.86, 1.1, n)[:, None]
            M.append(Model(np.concatenate([Q+N*2, Q-N*2, Q+N*.75, Q-N*.75]), np.concatenate([np.full(2*n, .86), np.full(2*n, .66)]), np.concatenate([C(ch)*v]*2+[C("#f0dcae")*v]*2)))
        _m["mito"] = M
    for m in _m["mito"]: f.draw(m, inst([0, 0, 0]))
    q = np.array([(-100, -170, 26), (-50, -178, 34), (6, -172, 22), (62, -182, 30), (116, -172, 26), (-150, -168, 30), (-52, -205, 20), (10, -205, 30), (112, -204, 26)]); 
    for i, p in enumerate(q): f.draw(prot(("6HRH", "2QD1", "3NKS", "6HRH")[i % 4], None, ("#c65fb0", "#d8b04a", "#7f8fe0", "#c65fb0")[i % 4]), inst(p+np.sin(t*.6+i*np.array([1, 2, 3])), rot([1, i, .4], i+t*.15), 1.2))
_m = {}
PENV = dict(fog=(.05, .018, .05), bg_top=(.09, .018, .03), bg_bot=(.05, .02, .055), glowc=(.18, .06, .10), glowr=.6, amb_hi=(.62, .58, .74), amb_lo=(.28, .17, .26), rimc=(.9, .7, 1.), spec=.3)
def ironat(f, p, k=1., s=.42, em=1.0): 
    p = np.atleast_2d(p); f.draw(dotm(), inst(p, s=s*k, tint=C("#ffb040"), mix=1, em=em), 0); f.spr(p, 2.3*k*s/.42, np.array([.75, .38, .08])*.55, 2.2)
def sc_iron(f, t, ov):
    t0, te = SC["iron"]; t2 = A("i2")-.3; ov(lambda o: o.chapter("4", "The iron", pulse(t0-.1, t0+.6, te-.6, te-.1, t)))
    if t < t2:
        s = t-t0; from sc_cells import hemebig; dz = se(A("i1")+3.2, W("i1", "billion")+1.2, t); f.begin((0, .25, -3.2+.12*s-13*dz), (0, 0, 0), fov=.6, aperture=.03, sh_r=4, **{**PENV, "bg_top": (.03, .012, .04), "bg_bot": (.05, .014, .03), "fog0": 10+18*dz, "fog1": 40+30*dz, "ao_r": .2, "ao_i": .8}); R = rot([1, 0, 0], .55)@rot([0, 1, 0], .3+.22*s); f.draw(hemebig(), inst([0, 0, 0], R, 1., em=.12)); f.spr([0, 0, 0], .42, np.array([1., .55, .12])*(.8+.2*np.sin(t*3)), 2.)
        r = np.random.default_rng(1); q = r.uniform(-1, 1, (420, 3))*[16, 9, 16]+[0, 0, 13]; q = q[np.linalg.norm(q[:, :2], axis=1) > 1.6]; g = randrot(r, len(q)); f.draw(hemebig(), inst(q+[0, 0, 48*(1-dz)]+.12*np.sin(t+q*3), rotfield(np.array(q)+.1, t*.3+q[:, 0])@g, 1., em=.1, keep=1.), 0) if dz > 0 else None; f.spr(q+[0, 0, 48*(1-dz)], .3, np.array([1., .55, .12])*.7*dz, 2.); dust(f, t, (0, 0, 2), (4, 2.4, 3), 80, .012, (.5, .3, .3))
        a = pulse(W("i1", "iron")-.3, W("i1", "iron")+.3, W("i1", "need")-.6, W("i1", "need"), t); b = pulse(W("i1", "billion")-.7, W("i1", "billion")-.1, t2-.4, t2, t); n = int(1.08e9*se(W("i1", "billion")-1.0, W("i1", "billion")+.7, t)); ov(lambda o: (o.label(f, np.zeros(3), "Iron", "one atom", a, 210, -170, "#ffc45a", 40), o.text(f"{n:,}", 960, 565, 140, b, font="outfit-600", al="c"), o.text("iron atoms, for one cell  (270 million × 4)", 960, 630, 34, b, "#ffe3c8", "inter-400", "c"), o.fade(ss(t2-.3, t2, t))))
        return
    t3 = A("i3"); tfold = W("i3", "folds")-.3; tp = W("i3", "pinches"); tac, tfr = W("i4", "acid")-.2, W("i4", "falls")-.5; tel, tout = W("i5", "electron"), W("i5", "lets"); tdk, tps = W("i6", "dock"), W("i6", "pass")
    c = keys(t, (tfold, 0.), (tp-.1, .86), (tp+.6, 1.)); c = c if t < tp+.6 else 1.; dn = se(tp+.5, tp+3.4, t); dk = se(tdk-1.6, tdk+.6, t); yv = lerp(0, YV+R0, dn)+0.; ydk = -126+2.6+R0+2.9; yo = lerp(0., -26., dn); yo = lerp(yo, ydk-(-R0)-0., dk) if dn > 0 else 0.
    pr = profile(c, yo if c >= .985 else 0.); vc = np.array([0, -R0+yo, 0]) if c >= .985 else np.array([0, -R0, 0])
    eye = keys(t, (t2, (7, 21, -30)), (t3-1.2, (5, 22, -36)), (tfold-.2, (16, 46, -78)), (tp, (24, 6, -165)), (tac-1.2, (6, -62, -118)), (tfr+.2, (4, -58, -84)), (tel, (10, -66, -78)), (tdk-1.5, (26, -86, -150)), (te+.5, (8, -110, -132))); tg = keys(t, (t2, (0, 13, 4)), (t3-1.2, (0, 11, 4)), (tfold-.2, (0, 6, 4)), (tp, (0, -30, 5)), (tac-1.2, (0, -62, 5)), (tfr+.2, (0, -62, 5)), (tel, (0, -68, 5)), (tdk-1.5, (0, -98, 10)), (te+.5, (2, -124, 10))); D = np.linalg.norm(eye-tg)
    f.begin(eye, tg, fov=.66, aperture=np.interp(D, [30, 160], [.35, .75]), sh_r=max(30, D*.75), **{**PENV, "fog0": D+18, "fog1": D+240, "ao_r": np.interp(D, [30, 160], [1.6, 4.])})
    rho, ph, v = sheet(); k = np.ones(len(rho), bool); P, N = place(pr, rho, ph); near = np.linalg.norm(P-f.eye, axis=1) > 6; bilayer(f, "memb", P[near], N[near], v[near])
    if t > tp+1: mito(f, t)
    ac = ss(tac, tac+1.8, t); T = tfc(); fes = []; closeup = D < 62
    for i, (rh, p0) in enumerate(SITES):
        if i in (9, 10) and c > .4 and False: continue
        p, n = place(pr, np.array([rh]), np.array([p0])); p, n = p[0], n[0]; G = align([0, 1, 0], n)@rot([0, 1, 0], i*1.3+.05*np.sin(t+i)); base = p+n*2.4; hi = D < 62 and i in (0, 1, 2); f.draw(T["R" if hi else "Rc"], inst(base, G)); stalk = np.linspace(0, 1, 6)[:, None]*3.4; f.draw(dotm(), inst(np.concatenate([p+n*(stalk+1.5)+G@np.array([dx, 0, 0]) for dx in (.7, -.7)]), s=.5, tint=C(CO["tfr"])*.8, mix=1))
        for h in (0, 1):
            tb = (A("i2")+3.4 if (i, h) == (0, 0) else t3-1.6+3.0*rnd(i, h)+(0 if i else .2)); b = se(tb-2.6, tb, t); drift = np.array([lerp(-14, 14, rnd(i, h+3)), 16+18*rnd(i, h+5), lerp(-4, 14, rnd(i, h+7))]); 
            if (i, h) == (0, 0): b = se(t3-1.8, t3+.6, t); drift = np.array([-6.5, 9.5, -7.])
            c0 = base+G@T["cen"][h]; pt = c0+drift*(1-b)+np.sin(t*.9+i+h*2+np.arange(3))*.5*(1-b); GG = G@rot([.3, 1, .2], (1-b)*3+(.25*(t-t2) if (i, h) == (0, 0) else 0)*(1-b)); f.draw(T["T" if hi else "Tc"][h], inst(pt, GG))
            for q, fe in enumerate(T["fe"][h]): fes.append((i, h, q, pt+GG@(fe-T["cen"][h]), rh < RHO0))
    # iron atoms: held -> released into the lumen -> out through the transporter -> into the mitochondrion
    pump = vc+R0*np.array([.93, .30, .2]); tra = [vc+R0*nrm(np.array(q)) for q in ((-.30, -.95, .12), (.12, -.99, .10))]; mt = [np.array([q[0], -139.2, q[2]]) for q in tra]; IR = []
    for j, (i, h, q, p, ves) in enumerate(fes):
        if not ves: IR.append(p); continue
        rel = tfr+1.1*rnd(j, 1); w = se(rel, rel+1.8, t); lum = vc+np.array([(rnd(j, 2)-.5)*42, -6-15*rnd(j, 3), 2+14*rnd(j, 4)])+1.6*np.sin(t*np.array([1.1, .8, .9])+j); x = lerp(p, lum, w); first = j % 4 == 0; to = tout-.5+(j//4)*.3 if first else tps-1.2+.13*j; g = se(to, to+.8, t); e = se(to+.7, to+1.5, t); m_ = se(to+1.4, to+2.6, t); T_ = tra[j % 2]; dn_ = nrm(T_-vc)
        x = lerp(x, T_-dn_*4, g); x = lerp(x, T_+dn_*4, e); 
        if first: x = x+m_*np.array([(rnd(j, 5)-.5)*50, -3-6*rnd(j, 6), 6]); a2 = se(tps-1+.2*rnd(j, 8), tps+.6, t); x = lerp(x, mt[j % 2]+[0, 6, 0], a2); m2 = se(tps+.3, tps+1.6, t); x = lerp(x, mt[j % 2]+np.array([(rnd(j, 5)-.5)*34, -18-24*rnd(j, 6), 6]), m2)
        else: x = lerp(x, mt[j % 2]+np.array([(rnd(j, 5)-.5)*44, -14-34*rnd(j, 6), 4+12*rnd(j, 9)]), m_)
        IR.append(x)
    IR = np.array(IR); ironat(f, IR, 1., np.interp(D, [30, 90, 160], [.42, .62, .95]))
    f.spr(IR[:4]-f.fwd*2.5, np.interp(D, [30, 160], [1.6, 3.5]), np.array([.7, .34, .08])*.45*(1-ss(tfr, tfr+1, t)), 2.)
    if c >= .985:
        pp, _n = pump, nrm(pump-vc); f.draw(prot("6HCY", None, "#c98ae0"), inst(vc+R0*nrm(np.array([-.93, -.2, .25])), align([0, 1, 0], nrm(np.array([-.93, -.2, .25]))), 1.1)); 
        for q in tra: f.draw(prot("5M87", None, "#e7c15a"), inst(q, align([0, 1, 0], nrm(q-vc)), 1.25))
        f.draw(prot("6QDV", ("7", "A"), "#d06a9a") if False else prot("1OKC", None, "#d06a9a"), inst(pump, align([0, 1, 0], _n), 1.9))
        if dk > .1: [f.draw(prot("1OKC", None, "#66d0b0"), inst(q, rot([1, 0, 0], np.pi/2), 1.5)) for q in mt]
        n = 130; u = np.array([[rnd(k_, 11), rnd(k_, 12), rnd(k_, 13)] for k_ in range(n)]); ts = tac-.3+3.2*u[:, 0]; life = se(0, 1, (t-ts)/1.6)[:, None]; q = pump+(vc+(nrm(u-.5)*(R0*.8*u[:, 1:2]**.4))*[1, 1, .4]-pump)*life; q = q+1.1*np.sin(t*2+np.arange(n)[:, None]*np.array([1, 2, 3])); on = t > ts
        if on.any(): f.spr(q[on], 1.0, np.array([.75, .95, .25])*.75, 1.8)
        f.spr(vc+[0, 0, 12], R0*.95, np.array([.22, .20, .02])*ac*.35*(1-.6*dk), 2.2)
    el = pulse(tel-1.4, tel-.6, tel+.6, tel+1.6, t)
    if el > .01: n = 46; q = IR[np.arange(n) % len(IR)]; a_ = np.arange(n)*2.4+t*5; f.spr(q+np.stack([np.cos(a_), np.sin(a_), 0*a_], 1)*2.4, .55, np.array([.35, .7, 1.4])*el, 1.5)
    if t > tdk-.2: g = pulse(tps-.8, tps, te, te+1, t); f.spr([0, -172, 14], 46, np.array([.55, .20, .05])*g*.5, 2.5)
    # clathrin cage
    cg = pulse(tfold+.8, tfold+2.2, tp+1.1, tp+2.4, t)
    if cg > .01: X = cage(); th = np.arccos(np.clip(-X[:, 1]/np.linalg.norm(X, axis=1), -1, 1)); lim = c*np.pi*.94; k = (th < lim) & (X[:, 2] > -2); Rr = RHO0/(2*np.sin(max(c, .02)*np.pi/2)); 
    if cg > .01 and c < .985 and k.any(): sc_ = Rr/R0; t2_ = 2*np.arcsin(np.minimum(R0*2*np.sin(th/2)/(2*Rr), 1)); az = np.arctan2(X[:, 2], X[:, 0]); y0 = Rr*np.cos(c*np.pi); rr = Rr+8; Q = np.stack([rr*np.sin(t2_)*np.cos(az), y0-rr*np.cos(t2_), rr*np.sin(t2_)*np.sin(az)], 1); f.draw(dotm(), inst(Q[k], s=.95, tint=C("#b7a2f0"), mix=1, keep=1))
    elif cg > .01 and k.any(): Q = X*(R0+8)/R0+vc; rr_ = np.random.default_rng(0).uniform(size=len(Q)) < cg; f.draw(dotm(), inst((Q+nrm(X)*18*(1-cg))[k & rr_], s=.95, tint=C("#b7a2f0"), mix=1))
    crowd(f, t, (0, -95, 105), np.array([200, 85, 25]), 90, hole=0, seed=7); dust(f, t, tg, (D*.8, D*.45, D*.4), 150, .0035*D, (.6, .35, .35))
    a = pulse(W("i2", "transferrin", 0) if any("ransferrin" in w[0] for w in WORDS["i2"]) else A("i2")+4., A("i2")+4.6, t3-.4, t3, t); hp = IR[0]*0+fes[0][3]
    ov(lambda o: (o.label(f, hp+f.u*2.4, "Transferrin", "carries two iron atoms", a, 190, -90, "#8fe39a"), o.fade(1-ss(t2, t2+.4, t))))
    b = pulse(W("i3", "receptors")-.1, W("i3", "receptors")+.5, tfold-.1, tfold+.3, t); q0, n0 = place(pr, np.array([3.]), np.array([1.5])); ov(lambda o: o.label(f, q0[0]+n0[0]*6, "Transferrin receptor", None, b, -230, -60, "#8fbcff"))
    cl_ = pulse(tfold+1.6, tfold+2.1, tp+.4, tp+.9, t); ov(lambda o: o.label(f, np.array([22, pr[2].min()-3 if c < .985 else -70, 4]), "Clathrin coat", "shapes the bubble", cl_, 220, 60, "#cdbdff"))
    d1 = pulse(tac, tac+.5, tfr+1.2, tfr+1.7, t); ov(lambda o: o.label(f, pump, "Proton pump", "acidifies the bubble", d1, -330, -120, "#e6ff8a")) if c >= .985 else None
    d2 = pulse(tel-.6, tel, tout-.2, tout+.2, t); ov(lambda o: o.caption("One electron turns Fe3+ into Fe2+", d2, 1000, 38)); d3 = pulse(tout-.1, tout+.4, tdk-1.2, tdk-.7, t); ov(lambda o: o.label(f, tra[1], "DMT1", "iron transporter", d3, 260, 70, "#ffd97a"))
    d4 = pulse(W("i6", "mitochond")-.3, W("i6", "mitochond")+.3, te-.6, te-.1, t); ov(lambda o: (o.label(f, np.array([-46, -129, 2]), "Mitochondrion", None, d4, -190, -120, "#ffb98a"), o.label(f, mt[1], "Mitoferrin", "iron carrier, inner membrane", pulse(tps-.2, tps+.4, te-.6, te-.1, t), 230, 110, "#8ff0d0")))
@memo
def cage():
    from scipy.spatial import ConvexHull
    n = 62; i = np.arange(n)+.5; a = np.arccos(1-2*i/n); b = np.pi*(1+5**.5)*i; V = np.stack([np.cos(b)*np.sin(a), np.cos(a), np.sin(b)*np.sin(a)], 1)
    for _ in range(60): d = V[:, None]-V[None]; l = np.linalg.norm(d, axis=2)+np.eye(n)*9; V = nrm(V+.02*(d/l[..., None]**3).sum(1))
    S_ = ConvexHull(V).simplices; cen = nrm(V[S_].mean(1)); E = {}
    for k, s in enumerate(S_):
        for e in ((0, 1), (1, 2), (0, 2)): E.setdefault(tuple(sorted((s[e[0]], s[e[1]]))), []).append(k)
    out = []; u = np.linspace(0, 1, 12)[:, None]
    for a_, b_ in E.values():
        q = cen[a_]*(1-u)+cen[b_]*u; o = nrm(np.cross(cen[a_], cen[b_])); [out.append(nrm(q+sg*.018*o)*R0*(1+.02*np.sin(u*6.28)*sg)) for sg in (1, -1)]
    return np.concatenate(out)
