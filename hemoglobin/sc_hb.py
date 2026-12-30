"""Assembly of hemoglobin, the heme feedback loop, enucleation, oxygen binding, credits."""
from assets import *
from timeline import *
from sc_ribo import CYT, foldrig, ribm, rib, basis, mrnapath, trna, onpath
from sc_gene import rnabeads, dyn, rigid
from sc_heme import sticks
@memo
def ch_(c, part):  # part: 'p' protein, 'h' heme;  coordinates stay in the tetramer frame, relative to the chain centre
    d = hbdata(); from sc_cells import hemecol; m = (d["ch"] == c); c0 = d["x"][m & (d["an"] == "CA") & (d["res"] != "HEM")].mean(0); m &= (d["res"] == "HEM") == (part == "h"); q = sub(d, m); col = hemecol(q) if part == "h" else tone(q, CO["alpha"] if c in "AC" else CO["beta"]); return Model(q["x"]-c0, q["r"]*(1.02 if part == "h" else 1), col), c0, q
@memo
def ahsp():
    d = dict(cached("1Y01_", lambda: load("1Y01"))); q = hbdata(); s = lambda D, c: {k: x for k, x, a, h in zip(D["seq"], D["x"], D["an"], D["ch"]) if a == "CA" and h == c}; a, b = s(d, "B"), s(q, "A"); k = sorted(set(a) & set(b)); R, t = rigid(np.stack([a[i] for i in k]), np.stack([b[i] for i in k])); m = d["ch"] == "A"; return Model(d["x"][m]@R.T+t-ch_("A", "p")[1], d["r"][m], tone(sub(d, m), CO["ahsp"], .16))
def pocketG():
    d, X0, *_, c0 = foldrig("A"); q = hbdata(); hx = q["x"][(q["ch"] == "A") & (q["res"] == "HEM")]-c0; hc = hx.mean(0); vd = nrm(hc); G = align(vd, [0, .12, -1]); prop = hx[np.argsort(-np.linalg.norm(hx, axis=1))[:6]].mean(0)-hc; w = G@prop; G = rot([0, 0, 1], -np.arctan2(w[1], w[0])+np.pi/2)@G; return align(G@nrm(prop+vd*1.1), [0, .1, -1])@G, hc, nrm(prop+vd*1.1)
AENV = lambda D: {**CYT, "fog0": D+7, "fog1": D+75, "ao_r": .75, "ao_i": 1.1}
def sc_assembly(f, t, ov):
    t0, te = SC["assembly"]; ov(lambda o: o.chapter("6", "The assembly", pulse(t0-.1, t0+.6, te-.6, te-.1, t))); G, hc, pdir = pocketG(); t2, t3, t4, t5, t6 = (A(x) for x in ("a2", "a3", "a4", "a5", "a6"))
    sl = se(W("a1", "slides")-.6, W("a1", "pocket")+.1, t); ins = pulse(t2-.5, t2+1.0, t3-.9, t3+.4, t); q = hbdata(); pc = {c: ch_(c, "p")[1] for c in "ABCD"}; o = pc["A"]
    # heme plane geometry for the close-up: look edge-on, proximal histidine down, open side up
    h = sub(q, (q["ch"] == "A") & (q["res"] == "HEM")); H8 = (q["ch"] == "A") & (q["seq"] == 87) & (q["res"] == "HIS"); H7 = (q["ch"] == "A") & (q["seq"] == 58) & (q["res"] == "HIS"); fe = h["x"][h["el"] == "FE"][0]; up = nrm(fe-q["x"][H8 & (q["an"] == "NE2")][0]); vw = nrm(np.cross(up, np.cross(pdir, up))); Ge = np.stack([np.cross(up, -vw), up, -vw]); Ge = Ge if np.linalg.det(Ge) > 0 else Ge*[[-1], [1], [1]]; Ge = rot([1, 0, 0], -.30)@Ge
    Gt = rot([0, 1, 0], .5)  # tetramer pose
    R = qslerp(G, Ge, se(t2-.6, t2+1.6, t)); R = qslerp(R, Gt, se(t3-.9, t4+.6, t)); R = rot([0, 1, 0], .25*np.sin((t-t0)*.5)*(1-ins)+max(0, t-t5)*.22)@R
    bi = se(t4-1.4, W("a4", "lock")+.1, t); d2 = se(t5-.6, W("a5", "together")+.35, t); dimer = (pc["A"]+pc["B"])/2; foc = lerp(lerp(o, fe, ins), dimer, se(t4-1., t4+2., t)); foc = lerp(foc, np.zeros(3), se(t5-.5, t5+1.8, t))
    D = keys(t, (t0, 9.2), (t2-.5, 8.4), (t2+1.2, 3.1), (t3-1.0, 2.9), (t3+.8, 13), (t4+1, 15.5), (t5, 15), (t5+1.6, 18), (te, 15.5)); f.begin((0, .15*(1-ins), -D), (0, 0, 0), fov=.6, aperture=lerp(.12, .035, ins), sh_r=lerp(9, 3.4, ins), **{**AENV(D), "ao_r": lerp(.75, .35, ins)}); pos = lambda p: R@(np.asarray(p)-foc)
    crowd(f, t, (0, 0, 32), np.array([46, 25, 12]), 60, hole=0); dust(f, t, (0, 0, 2), (D, D*.6, D*.6), 140, .004*D+.01, (.6, .4, .5))
    ph4, pfe, pone = W("a6", "hemes")-.3, W("a6", "atoms")-.2, W("a6", "One")-.3 if any(w[0].lower().startswith("one") for w in WORDS["a6"]) else Z("a6")-1.2; xr = pulse(ph4-.3, ph4+.5, pone-.2, pone+.6, t); heme_out = np.array([0, 0, 0]) if sl == 1 else G.T@(np.array([3.0, 1.0, -.8])*(1-sl)+np.array([0, 0, -1.6])*np.sin(np.pi*min(sl*1.05, 1))); gl = 1+0*t
    def chain_(c, off=np.zeros(3), Rl=np.eye(3), hx=np.zeros(3), keep=1., mul=1.):
        p, c0, _ = ch_(c, "p"); hm, _, _ = ch_(c, "h"); P_ = pos(c0+off)
        kp = 1-ss(.12, .5, xr); keep = min(keep, kp) if xr > 0 else keep
        if keep > .01: f.draw(p, inst(P_, R@Rl, keep=keep, mul=mul))
        if xr > .05: f.draw(trace(c), inst(P_, R@Rl, keep=ss(.05, .4, xr)))
        f.draw(hm, inst(P_+R@hx, R@Rl, em=.55+.8*xr+.25*(1-sl)*(c == "A"))); x = pos(c0+off)+R@Rl@(q["x"][(q["ch"] == c) & (q["el"] == "FE")][0]-c0)+R@hx; g = pulse(pfe, pfe+.3, pone, pone+.6, t); f.spr(x-f.fwd*.4, 1.1, np.array([1, .6, .15])*g*1.1, 2) if g > 0 else None; f.spr(x-f.fwd*.3, 1.5, np.array([.9, .12, .05])*(.35*(1-sl)*(c == "A")+.45*xr), 2); return x
    if ins < 1:  # whole protein; its front half dissolves for the close-up
        fx = chain_("A", hx=heme_out, keep=1-ss(.25, .8, ins))
    if ins > .3:
        a = ss(.3, .9, ins); k = (q["ch"] == "A") & (q["res"] != "HEM"); z = (q["x"]-fe)@(Ge.T@np.array([0, 0, 1.])); dist = np.linalg.norm(q["x"]-fe, axis=1); kk = k & (z > .55) & ~H8 & ~H7; f.draw(ch_sub("back", kk, o), inst(pos(o), R, mul=.55, keep=a))
        m = ((q["ch"] == "A") & (q["res"] == "HEM")) | (H8 & ~np.isin(q["an"], ["N", "C", "O"])) | (H7 & ~np.isin(q["an"], ["N", "C", "O"])); X = q["x"][m]; el = q["el"][m]; hem = q["res"][m] == "HEM"; col = np.array([C(dict(C="#e02a1c", N="#7f9cff", O="#ff8a6a", FE="#ffb040")[e]) if b else C(dict(C="#e9e3d2", N="#6f8cff", O="#ff5a48")[e]) for e, b in zip(el, hem)]); sticks(f, (X-foc)@R.T, el, col, np.full(len(X), a), 1.15, em=.12, bondmax=.172); f.spr(pos(fe), .22, np.array([1, .55, .12])*.6*a, 2); 
        ne = q["x"][H8 & (q["an"] == "NE2")][0]; u = np.linspace(.2, .8, 6)[:, None]; g = ss(W("a2", "grips")-.3, W("a2", "grips")+.3, t); f.draw(dotm(), inst((ne*(1-u)+fe*u-foc)@R.T, s=.022, tint=C("#ffd97a"), mix=1, em=.8*g, keep=float(g > .05))) if g > .05 else None
        ho = pulse(W("a2", "open")-.5, W("a2", "open")+.2, t3-.8, t3-.2, t); o2 = [fe+up*.19, fe+up*.27+nrm(np.cross(up, vw))*.09]; f.spr((np.array(o2)-foc)@R.T, .16+.02*np.sin(t*5), np.array([.25, .6, 1.2])*ho*.8, 1.2)
        ov(lambda o_: (o_.label(f, pos(q["x"][H8].mean(0)), "Histidine", "grips the iron", pulse(W("a2", "histidine")-.2, W("a2", "histidine")+.3, t3-.8, t3-.3, t), 210, 90, "#ffe9b8"), o_.label(f, pos(o2[1]), "Open side", "where oxygen will bind", pulse(W("a2", "open")-.3, W("a2", "open")+.2, t3-.8, t3-.3, t), 260, -110, "#8fd0ff")))
    # chaperone, then partner chain
    ca = se(t3+.3, W("a3", "holds")+.4, t); cl = se(t4-1.1, t4+.9, t)
    if ca > 0 and cl < 1: off = Gt.T@(np.array([-9, 5, -2.])*(1-ca)**1.3+np.array([-10, -6, 3.])*cl**1.5); f.draw(ahsp(), inst(pos(o+off), R@rot([.2, 1, .3], (1-ca)*2+cl*1.5))); ov(lambda o_: o_.label(f, pos(o+off)+R@(ahsp().p.mean(0)), "AHSP", "chaperone", pulse(W("a3", "chaperone"), W("a3", "chaperone")+.5, t4-1.2, t4-.7, t), -170, -130, "#c4b2ff"))
    if t > t4-1.5: off = Gt.T@(np.array([11, 4, -1.])*(1-bi)); chain_("B", off, rot([.3, 1, .2], (1-bi)*1.6))
    if t > t5-1.: 
        off = Gt.T@(np.array([13, -5, 5.])*(1-d2)); Rl = rot([0, 1, .3], (1-d2)*1.2); piv = (pc["C"]+pc["D"])/2
        for c in "CD": chain_(c, off+(Rl@(pc[c]-piv)+piv-pc[c]), Rl)
    cg = pulse(W("a4", "opposite")-.4, W("a4", "opposite")+.3, W("a4", "lock"), W("a4", "lock")+.8, t)
    if cg > 0: r = np.random.default_rng(2); [f.spr(np.array([pos(pc[c]+off_)+nrm(v)*2.3 for v in r.normal(size=(16, 3))*[1, 1, .6]-[0, 0, .6]]), .36, np.array(cc)*cg*(.8+.2*np.sin(t*6)), 1.4) for c, cc, off_ in (("A", (.2, .5, 1.5), 0), ("B", (1.5, .25, .2), Gt.T@(np.array([11, 4, -1.])*(1-bi))))]
    ov(lambda o_: (o_.label(f, pos(pc["A"])-f.r*1.2+f.u*1.2, "Alpha", "net positive", cg, -190, -110, "#8fbcff"), o_.label(f, pos(pc["B"]+Gt.T@(np.array([11, 4, -1.])*(1-bi)))+f.r*1.2+f.u*1.2, "Beta", "net negative", cg, 190, -110, "#ff9b86")))
    lk = W("a4", "lock")+.05; fl = pulse(lk-.1, lk+.1, lk+.15, lk+1, t)+pulse(t5+1.05, t5+1.2, t5+1.25, t5+2.1, t); f.spr(pos(dimer if t < t5 else np.zeros(3)), 4.5, np.array([1, .6, .3])*.4*fl, 2) if fl > 0 else None
    w4 = [("4 chains", t6), ("4 hemes", ph4+.3), ("4 iron atoms", pfe+.2)]; ov(lambda o_: [o_.text(n, 560+400*i, 1000, 46, pulse(x-.1, x+.3, pone-.1, pone+.3, t), ("#ffb49f", "#ff6a55", "#ffc45a")[i], "outfit-600", "c") for i, (n, x) in enumerate(w4)]); ov(lambda o_: o_.text("1 hemoglobin", 960, 1000, 64, pulse(pone+.2, pone+.7, te-.5, te-.05, t), font="outfit-600", al="c"))
_cs = {}
@memo
def trace(c): q = hbdata(); m = (q["ch"] == c) & (q["an"] == "CA") & (q["res"] != "HEM"); x = q["x"][m]; P = catmull(x-x.mean(0), len(x)*7); return Model(P, .10, C(CO["alpha"] if c in "AC" else CO["beta"]))
def ch_sub(key, k, o):
    if key not in _cs: q = hbdata(); s = sub(q, k); _cs[key] = Model(s["x"]-o, s["r"], tone(s, CO["alpha"]))
    return _cs[key]
# ---- feedback
def heme_lvl(t): lo, hi = W("b2", "low"), A("b3")+.2; return 1-se(lo-1.2, lo+.6, t)+se(hi, hi+1.8, t)
@memo
def phase_tab(): T = np.arange(SC["balance"][0]-2, SC["balance"][1]+2, .02); v = np.array([ss(.25, .75, heme_lvl(x-.7)) for x in T]); return T, np.cumsum(v)*.02
def sc_balance(f, t, ov):
    from sc_cells import hemebig; t0, te = SC["balance"]; ov(lambda o: o.chapter("7", "The balance", pulse(t0-.1, t0+.6, te-.6, te-.1, t))); t2 = A("b2")-.35; r = np.random.default_rng(4)
    if t < t2:
        s = t-t0; f.begin((-1.5+.5*s, 2, -33+.5*s), (0, 0, 0), fov=.62, aperture=.22, sh_r=24, **AENV(33)); crowd(f, t, (0, 0, 40), np.array([56, 30, 14]), 70, hole=0); dust(f, t, (0, 0, 4), (30, 16, 14), 140, .1, (.6, .4, .5)); g, h = ss(W("b1", "globin")-.8, W("b1", "globin")+.2, t), ss(W("b1", "heme")-.8, W("b1", "heme")+.2, t); cl = se(W("b1", "clumps")-.6, W("b1", "clumps")+1.1, t)
        for i in range(11): c = "AB"[i % 2]; a = np.array([-9.5, 0, 0]); far = r.normal(size=3)*[4.6, 5.2, 4]; nr = nrm(r.normal(size=3))*[2.9, 3.1, 2.6]*(.4+.6*(i > 0)); p = a+lerp(far*1.1+.4*np.sin(t+i*np.array([1, 2, 3])), nr, cl); f.draw(ch_(c, "p")[0], inst(p, rot(r.normal(size=3), i+.3*t*(1-.8*cl)), tint=C("#4a3a34"), mix=.55*cl, mul=.35+.65*g))
        n = 34; p = r.uniform(-1, 1, (n, 3))*[6.5, 6.5, 5]+[10, 0, 0]+.5*np.sin(t*.9+r.uniform(0, 6, (n, 3))); f.draw(hemebig(), inst(p, rotfield(r.normal(size=(n, 3)), t*.8+np.arange(n)), 1.9, em=.3+.3*h, mul=.35+.65*h)); tx = ss(W("b1", "toxic")-.3, W("b1", "toxic")+.4, t); f.spr(p, 1.6, np.array([.9, .1, .04])*(.25*h+.5*tx), 1.8); f.spr(p+.6*r.normal(size=(n, 3))*np.sin(t*9+np.arange(n))[:, None], .3, np.array([.8, 1., .3])*1.2*tx, 1.)
        ov(lambda o: (o.text("Too much globin", 500, 930, 44, g, "#ffb49f", "outfit-600", "c"), o.text("clumps", 500, 980, 32, cl, "#e8ecf8", "inter-400", "c"), o.text("Too much heme", 1420, 930, 44, h, "#ff6a55", "outfit-600", "c"), o.text("toxic", 1420, 980, 32, tx, "#e8ecf8", "inter-400", "c"), o.fade(ss(t2-.3, t2, t)))); return
    s = t-t2; lv = heme_lvl(t); al = 1-ss(.25, .75, heme_lvl(t-.35)); run = 1-ss(.25, .75, 1-heme_lvl(t-.7)); ph = np.interp(t, *phase_tab()); f.begin((-24+2.2*s, 22, -118+1.*s), (2, 1, 0), fov=.62, aperture=.6, sh_r=85, **{**CYT, "fog0": 130, "fog1": 380, "ao_r": 2.4, "keyc": tuple(lerp(np.array([1.3, 1.5, 2.1]), np.array([2.3, 2.15, 2.0]), run)), "glowc": tuple(lerp(np.array([.05, .06, .2]), np.array([.2, .07, .12]), run))})
    x = np.linspace(-1, 1, 1400); P = np.stack([x*120, -10+9*np.sin(x*3.4+.5)+2*np.sin(x*8+ph*.2), 18*np.cos(x*3.0)-4], 1); l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); b = rnabeads(onpath(P, l, np.arange(int(l[-1]/.55))*.55), C(CO["rna"]), 0, .8); f.draw(dyn("poly2", *b), inst([0, 0, 0])); B = (ribm("L", "co"), ribm("S", "co")); tr = np.load(f"{PDB}/fold_A.npy")[-1]; pth = (rib()["path"]-rib()["cca"])@np.stack(basis()).T; ac = trna()[3]
    for i in range(-1, 6):
        u = .06+.165*i+.022*ph; 
        if not 0 < u < 1: continue
        p = onpath(P, l, np.array([u*l[-1]]))[0]; T = nrm(onpath(P, l, np.array([u*l[-1]+1]))[0]-p); up = nrm(np.array([0, 1., 0])-T*T[1]); M = np.stack([T, up, np.cross(T, up)], 1)@rot([1, 0, 0], .7+.5*np.sin(i*2.1)); o = p-M@ac
        for m in B: f.draw(m, inst(o, M, mul=lerp(.5, 1, run), tint=C("#3a4a78"), mix=.4*(1-run)))
        na = min(int(150*u), 141); k = max(na-30, 0); e = pth[-1]; Y = [e*(1-q)+(e+np.array([.6, -2.2, 0]))*q for q in np.linspace(0, 1, 10)]; Y = np.array(Y) if k < 5 else np.concatenate([np.array(Y), (tr[:k]-tr[:k].mean(0))*1.15+e+[0, -3.4, 0]]); f.draw(dotm(), inst(Y@M.T+o, s=.62, tint=C("#ff7a5c"), mix=1, em=.25))
    hp = np.array([10, 25, -22.]); K = prot("2A19", "B", "#9aa4c8", False); f.draw(K, inst(hp+.4*np.sin(t*np.array([.8, 1, .7])), rot([.2, 1, .1], .5*np.sin(t*.4)+.6), 2.6, tint=C("#ff3a28"), mix=.7*al, em=.35*al)); f.spr(hp-f.fwd*6, 15, np.array([1., .12, .06])*al*.55*(.85+.15*np.sin(t*7)), 2)
    if al > .02:  # inhibition signal spreading to the ribosomes
        for j in range(3): w = ((t*.7+j/3) % 1); n = 50; a = np.linspace(0, 6.28, n, endpoint=False); f.spr(hp+np.stack([np.cos(a), np.sin(a)*.55-.35, 0*a], 1)*(6+46*w)-[0, 14*w, 0], 1.2, np.array([1, .2, .1])*al*(1-w)*.9, 1.5)
    n = 90; p = r.uniform(-1, 1, (n, 3))*[74, 34, 26]+[0, 6, -14]+2*np.sin(t*.7+r.uniform(0, 6, (n, 3))); on = r.uniform(size=n) < lv*1.02; p = p[on & (np.linalg.norm(p-hp, axis=1) > 13)]; f.draw(hemebig(), inst(p, rotfield(p, t*.8+p[:, 0]), 3.2, em=.5), 0); f.spr(p, 3.4, np.array([.95, .13, .05])*.55, 2); crowd(f, t, (0, 0, 70), np.array([160, 75, 45]), 80, hole=0); dust(f, t, (0, 0, -10), (90, 45, 40), 140, .35, (.5, .35, .5))
    a = pulse(W("b2", "sensor")-.2, W("b2", "sensor")+.4, te-.6, te-.1, t); m = pulse(t2+.4, t2+1, te-.6, te-.1, t); ov(lambda o: o.label(f, hp+f.r*5, "HRI", "ON: ribosomes stall" if al > .5 else "off", a, 190, -70, "#ff8a7a" if al > .5 else "#cdd6f2", 38))
    def meter(o): x, y, h = 1790, 330, 420; o.c.drawRRect(__import__("skia").RRect.MakeRectXY(__import__("skia").Rect.MakeXYWH(x-16, y, 32, h), 16, 16), __import__("skia").Paint(Color=__import__("overlay").col("#0a0614", .6*m), AntiAlias=True)); q = max(h*lv, 32); o.c.drawRRect(__import__("skia").RRect.MakeRectXY(__import__("skia").Rect.MakeXYWH(x-16, y+h-q, 32, q), 16, 16), __import__("skia").Paint(Color=__import__("overlay").col("#ff5a44", m), AntiAlias=True)); o.text("Heme", x, y+h+48, 32, m, font="outfit-500", al="c")
    ov(meter); ov(lambda o: o.fade(1-ss(t2, t2+.35, t)))
# ---- filling up and ejecting the nucleus (micrometres)
from sc_cells import MENV, marrow_bg, vessel_view, vax, hbcrowd, HBENV, rbcmesh, REDENV
def smin(a, b, k): h = np.maximum(k-np.abs(a-b), 0)/k; return np.minimum(a, b)-h*h*h*k/6
def iso(key, sdf, c, R, n=58):
    from skimage.measure import marching_cubes
    x = np.linspace(-R, R, n); X = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1); v = sdf(X+np.asarray(c)); 
    if v.min() > 0: return None
    p, fc, _, _ = marching_cubes(v, 0., spacing=(x[1]-x[0],)*3); p = p-R+np.asarray(c); return dynmesh(p, fc, key=key)
def lite(f, t, p, R, red, i, nk=1.):
    c = lerp(C("#7f86d8"), C("#d0201a"), red); f.mesh(ball(3, .035, 4.), p, rot([1, i, .3], i+.1*t), R*.60*nk, lerp(C("#5a46b8"), C("#3b1a58"), red), 1, bump=.16, bf=4, em=.12); r = np.random.default_rng(i)
    for j in range(7): u = nrm(r.normal(size=3)); f.mesh(mitomesh(j % 4), p+u*R*.80, randrot(r, 1)[0], R*.14, C(CO["mito"]), 1, em=.25)
    f.mesh(ball(i % 4, .02, 2.4), p, rot([.3, 1, 0], i+.1*t), R, c, 1, ghost=.04+.40*red, edge=.95, pw=lerp(3.4, 2., red), em=.35)
def sc_fill(f, t, ov):
    t0, te = SC["fill"]; ov(lambda o: o.chapter("8", "The factory shuts down", pulse(t0-.1, t0+.6, te-.6, te-.1, t))); t2, t4 = A("f2")-.35, A("f4")-.3
    if t < t2:
        td = W("f1", "divides")-.7; g = clamp((t-td)/(t2-1.0-td))*4.; gi = int(min(g, 3.999)); u = se(.15, .9, g-gi); D = keys(t, (t0, 34), (td, 36), (t2, 68)); f.begin((6*np.sin((t-t0)*.12), 5, -D), (0, 0, 0), fov=.64, aperture=.16, **{**MENV, "fog0": D+22, "fog1": D+110}); marrow_bg(f, t, 30, 5)
        ax = [np.array(v, float) for v in ([8.8, .4, 1.], [.4, 8.8, -1.], [4.4, .3, 1.6], [.3, 4.4, -1.6])]; r = np.random.default_rng(8); cells = [(np.zeros(3), 0)]; Rg = [6.6, 5.9, 5.2, 4.6, 4.1]
        for k in range(gi+1 if g < 4 else 4): 
            w = 1. if k < gi else u; nx = []
            for j, (p, i) in enumerate(cells): a = ax[k]+.55*np.sin(i*7.1+np.array([1, 2, 3])); nx += [(p+a*w, i*2), (p-a*w, i*2+1)]
            cells = nx if w > .01 else cells
        Rn = lerp(Rg[gi], Rg[gi+1], u); red = clamp((g-.3)/4)
        for p, i in cells: lite(f, t, p+.2*np.sin(t*.8+i+np.arange(3)), Rn, red, i, 1-.10*g)
        dust(f, t, (0, 0, 0), (40, 22, 26), 130, .13, (.7, .3, .35)); a = pulse(td-.2, td+.3, t2-.5, t2-.1, t); ov(lambda o: (o.caption(f"{2**(gi+(u > .5))} cells", a, 985, 44), o.fade(ss(t2-.3, t2, t))))
        return
    if t < t4:
        tn, tm = W("f2", "throws")-.6, A("f3")+.1; e = se(tn, tn+2.6, t); eat = se(tm, tm+2.2, t); s = t-t2; c0 = np.array([-5.5, 0, 0]); Rc = lerp(4.3, 3.9, e); n0 = c0+np.array([lerp(1.0, 7.3, e), .3*e, 0])+np.array([3.6, .2, .6])*eat+.12*np.sin(t*np.array([1, 1.3, .8])); Rn = 2.05; M0 = np.array([15.5, .6, 3.5]); kk = lerp(2.6, 1.0, ss(.55, .95, e)); f.begin((lerp(-4, 3, se(0, 6, s)), 2.5, -26-3*eat), (lerp(-3, 2.6, se(1, 6.5, s)), 0, 0), fov=.62, aperture=.13, **{**MENV, "fog0": 46, "fog1": 130}); marrow_bg(f, t, 30, 5)
        cellf = lambda X: smin(np.linalg.norm((X-c0)*[1+.10*np.sin(e*3.14), 1, 1], axis=-1)-Rc, np.linalg.norm(X-n0, axis=-1)-(Rn+.28), kk) if eat < .3 or True else None
        m = iso("ej", cellf, (-1, 0, 0), 11.5); f.mesh(ball(3, .05, 4.), n0, rot([0, .3, 1], -.4*t), Rn, C("#4a2f9a"), 1, bump=.18, bf=4, em=.18); f.mesh(m, (0, 0, 0), None, 1, C("#c81a18"), 1, ghost=.34, edge=.96, pw=2.0, em=.35)
        r = np.random.default_rng(3); q = nrm(r.normal(size=(420, 3)))*(Rc*r.uniform(.3, .88, 420))[:, None]+c0; f.draw(dotm(), inst(q+.05*np.sin(t*1.3+q*5), s=.07, tint=C("#ffb59a"), mix=1, em=.35), 0); [f.mesh(mitomesh(j % 4), c0+nrm(r.normal(size=3))*Rc*.68, randrot(r, 1)[0], .62, C(CO["mito"]), 1, em=.25) for j in range(7)]
        def mac(X):
            d = np.linalg.norm((X-M0)/[1, 1.1, 1], axis=-1)-7.6-.35*np.sin(X[..., 1]*.9+t*.6)*np.cos(X[..., 2]*.8); reach = se(tm-1.6, tm+.6, t)
            for sy in (1, -1): pa, pb = M0+np.array([-5., sy*3.6, -.8]), M0+np.array([-6.0-4.4*reach, sy*3.5*lerp(1, .8, eat), -1.4]); ba = pb-pa; hh = clamp(((X-pa)@ba)/(ba@ba+1e-6)); d = smin(d, np.linalg.norm(X-pa-hh[..., None]*ba, axis=-1)-1.45*ss(0, .3, reach), 2.6)
            return smin(d, np.linalg.norm(X-n0, axis=-1)-(Rn+.8)*eat, 2.2) if eat > .05 else d
        mm = iso("mc", mac, (13, 0, 2), 14.5, 62); f.mesh(mm, (0, 0, 0), None, 1, C("#d8a05e"), 1, ghost=.20, edge=.95, pw=1.9, em=.3, bump=.12, bf=.8); f.mesh(ball(1, .06, 3.), M0+[2.2, .6, 1.5], None, 3.0, C("#7a5a9a"), 1, bump=.16, bf=3.)
        dust(f, t, (0, 0, 0), (26, 14, 16), 130, .09, (.7, .3, .35)); a = pulse(tn+1.0, tn+1.6, A("f3")-.1, A("f3")+.4, t); ov(lambda o: (o.label(f, n0, "Nucleus", "ejected, wrapped in membrane", a, 60, -230, "#c4b2ff"), o.label(f, M0-[2, -5, 3], "Macrophage", None, pulse(A("f3")+.1, A("f3")+.6, t4-.5, t4-.1, t), 150, -120, "#ffd9a0"), o.fade(max(1-ss(t2, t2+.35, t), ss(t4-.3, t4, t))))); return
    tm, tr = W("f5", "mitochondria"), W("f5", "ribosomes"); sh = se(tr+.8, tr+3.2, t); mi, rb = 1-ss(tm-.9, tm+.9, t), 1-ss(tr-.5, tr+.9, t); s = t-t4; from sc_cells import rbc_verts; f.begin((0, .4, -14.5-.15*s), (0, 0, 0), fov=.62, aperture=.10, **{**MENV, "fog0": 32, "fog1": 120, "sh_r": 12}); marrow_bg(f, t, 26, 5); so = ss(tr+3.2, tr+4.2, t); R3 = rot([1, 0, .2], -.95*se(tr+.3, tr+3, t))@rot([0, 1, 0], .25*s)
    cell(f, t, R=3.55, shape=sh, red=lerp(.82, 1, ss(0, 5, s)), nuc=0, mito=.6*mi, ribo=rb, R3=R3, ghost=max(.5+3.4*so*2 if so < .5 else 0, 0), seed=5) if so < .5 else (f.mesh(rbcmesh(), (0, 0, 0), R3, 1, C("#9c1218"), 1, bump=.018, bf=1.6, cast=0), f.mesh(rbcmesh(), (0, 0, 0), R3, 1.004, C("#d81f1a"), 1, ghost=2*(1-so), edge=2*(1-so), pw=2.4, em=.35)); act = 1-ss(tm-1, tm, t); r = np.random.default_rng(6); q = nrm(r.normal(size=(60, 3)))*r.uniform(1, 2.9, (60, 1)); tw = np.maximum(np.sin(t*3+np.arange(60)*2.4), 0)**4; f.spr(q@R3.T, .30, np.array([1, .55, .3])*act*tw[:, None]*.9, 1.5)
    gone = (1-mi)*mi*4+(1-rb)*rb*4; f.spr(q@R3.T, .5, np.array([1., .7, .4])*gone*.3, 2); dust(f, t, (0, 0, 0), (13, 8, 9), 130, .05, (.7, .3, .35)); a = pulse(A("f4")+.2, A("f4")+.8, A("f5")-.3, A("f5")+.1, t); b = pulse(tr+2.3, tr+2.9, te-.5, te-.1, t); ov(lambda o: (o.label(f, f.u*3.2+f.r*1.2, "Reticulocyte", "no nucleus, still building", a, 170, -70, "#ffb49f"), o.label(f, f.u*2.2+f.r*1.6, "Red blood cell", None, b, 190, -110, "#ff9b86"), o.fade(1-ss(t4, t4+.35, t))))
# ---- payoff
@memo
def tr_():
    a = hbdata(); b = cached("2DN1a", lambda: load("2DN1", het=True, assembly=True)); chs = list(dict.fromkeys(b["ch"].tolist())); best = None
    key = lambda d, c: {(s, n): x for s, n, x, h, r in zip(d["seq"], d["an"], d["x"], d["ch"], d["res"]) if h == c and r not in ("OXY", "MBN")}
    import itertools; Ka = {c: key(a, c) for c in "ABCD"}; Kb = {c: key(b, c) for c in chs}; al = [c for c in chs if sum(1 for k in Kb[c] if k[1] == "CA") <= 141]; be = [c for c in chs if c not in al]
    for pa in itertools.permutations(al): 
        for pb in itertools.permutations(be):
            m = dict(zip("ACBD", list(pa)+list(pb))); A_, B_ = [], []
            for c in "ABCD": k = [q for q in Ka[c] if q in Kb[m[c]] and q[1] == "CA"]; A_ += [Ka[c][q] for q in k]; B_ += [Kb[m[c]][q] for q in k]
            A_, B_ = np.array(A_), np.array(B_); R, tt = rigid(B_, A_); e = np.sqrt(((B_@R.T+tt-A_)**2).sum(1).mean()); best = (e, m, R, tt) if best is None or e < best[0] else best
    e, m, R, tt = best; X1 = a["x"].copy()
    for i, (s, n, c) in enumerate(zip(a["seq"], a["an"], a["ch"])): 
        v = Kb[m[c]].get((s, n)); X1[i] = v@R.T+tt if v is not None else np.nan
    bad = np.isnan(X1[:, 0]); 
    for i in np.where(bad)[0]: j = np.where((a["ch"] == a["ch"][i]) & ~bad)[0]; j = j[np.argsort(np.linalg.norm(a["x"][j]-a["x"][i], axis=1))[:4]]; X1[i] = a["x"][i]+(X1[j]-a["x"][j]).mean(0)
    O2 = np.array([[(b["x"][(b["ch"] == m[c]) & (b["res"] == "OXY") & (b["an"] == n)][0])@R.T+tt for n in ("O1", "O2")] for c in "ABCD"]); return a, X1, O2, e
@memo
def hbdyn(): a = hbdata(); return Model(a["x"], a["r"], hbcol(a))
def sc_payoff(f, t, ov):
    t0, te = SC["payoff"]; a, X1, O2, _ = tr_(); t2 = A("p2"); tin = W("p2", "Two") if any("Two" in w[0] for w in WORDS["p2"]) else W("p2", "270")-.2; tcell = W("p2", "hemoglobins")-.3 if any("hemoglobins" in w[0] for w in WORDS["p2"]) else W("p2", "every", 1)-1.2; t3 = A("p3")-.35
    if t < tcell:
        s = t-t0; tb = [W("p1", "binds")-.5, W("p1", "shifts")+.3, W("p1", "next")+.2, W("p1", "easier")+.7]; b = [se(x-1.5, x, t) for x in tb]; mo = .30*se(tb[0], tb[0]+.8, t)+.3*se(tb[1], tb[1]+.8, t)+.2*se(tb[2], tb[2]+.6, t)+.2*se(tb[3], tb[3]+.6, t); wob = se(t2+.4, tin+.6, t); D = keys(t, (t0, 14), (t2, 12.8), (tin-.2, 14), (tcell+.4, 46)); R = rot([0, 1, 0], .35+.14*s)@rot([1, 0, 0], .15); f.begin((0, 0, -D), (0, 0, 0), fov=.62, aperture=.14, **{**HBENV, "fog0": D+5, "fog1": D+70, "sh_r": 14+wob*10, "ao_r": .9})
        Y = lerp(a["x"], X1, mo); m = hbdyn(); m.set(Y, m.r, m.c); f.draw(m, inst([0, 0, 0], R)); hbcrowd(f, t, np.array([0, 0, 0.]), np.zeros(3), 7.4, mul=lerp(.30, 1, wob)) if True else None
        for i in range(4):
            e = O2[i]; out = nrm(e.mean(0))*[1, 1, 1]; st = out*9+np.array([(-1)**i*2, 3, 0]); p = (e+st*(1-b[i])**1.4)@R.T; f.draw(dotm(), inst(p, s=.17, tint=C("#cfeaff"), mix=1, em=.9)); f.spr(p.mean(0)-f.fwd*.9, 1.15, np.array([.2, .45, .95])*.75*(1-wob*.6), 2.)
            g = pulse(tb[i]-.05, tb[i]+.1, tb[i]+.15, tb[i]+1.0, t); fe = Y[(a["ch"] == "ABCD"[i]) & (a["el"] == "FE")][0]@R.T; f.spr(fe-f.fwd*1.2, 2.6, np.array([1, .35, .15])*g*.8, 2)
        r = np.random.default_rng(3); q = r.uniform(-1, 1, (16, 3))*[10, 6, 4]-[0, 0, 5]+.6*np.sin(t*.8+r.uniform(0, 6, (16, 3))); q = q[np.linalg.norm(q[:, :2], axis=1) > 4]; f.draw(dotm(), np.concatenate([inst(q, s=.15, tint=C("#cfeaff"), mix=1, em=.7), inst(q+[.12, .03, 0], s=.15, tint=C("#cfeaff"), mix=1, em=.7)]))
        l1 = pulse(tb[0]-1.2, tb[0]-.6, tb[1]-.3, tb[1]+.1, t); p0 = (O2[0].mean(0)+(nrm(O2[0].mean(0))*9+[2, 3, 0])*(1-b[0])**1.4)@R.T; ov(lambda o: (o.label(f, p0, "Oxygen", None, l1, -170, -110, "#a8dcff"), o.caption(f"{sum(x > .97 for x in b)} of 4 oxygens bound", pulse(tb[0]-.2, tb[0]+.2, tin-.6, tin-.1, t), 990, 40), o.fade(1-ss(t0-.4, t0+.3, t), "#1a0406"), o.fade(ss(tcell-.35, tcell, t), "#5a0508")))
    elif t < t3:
        s = t-tcell; f.begin((0, .3, -8.4-1.9*s), (0, 0, 0), fov=.62, **{**REDENV, "sh_r": 9, "fog0": 60, "fog1": 200, "bg_top": (.03, .008, .014), "bg_bot": (.05, .006, .01), "glowc": (.28, .04, .04), "ao_r": 1.4}); f.mesh(rbcmesh(), (0, 0, 0), rot([1, 0, .2], -.95)@rot([0, 1, 0], .3*s), 1, C("#9c1218"), 1, bump=.018, bf=1.6, cast=0); dust(f, t, (0, 0, 2), (14, 8, 9), 140, .05, (.8, .25, .15)); q = pulse(tcell+.15, tcell+.6, t3-.35, t3, t); ov(lambda o: (o.text("270,000,000", 960, 930, 96, q, font="outfit-600", al="c"), o.text("hemoglobins in every cell", 960, 985, 34, q, "#ffd9cc", "inter-400", "c"), o.fade(1-ss(tcell, tcell+.5, t), "#5a0508"), o.fade(ss(t3-.3, t3, t))))
    else: _stream(f, t, ov, t3, te)
def _stream(f, t, ov, t3, te):
    s = t-t3; z = 40+2.2*s; eye = vax(np.array(z))+[2.5*np.sin(s*.25), 1.8*np.sin(s*.2+1), 0]; vessel_view(f, t, eye, vax(np.array(z+26)), 24*t, fov=1.0, aperture=.08); t4 = A("p4"); ps = W("p3", "two")-.2 if any("two" in w[0] for w in WORDS["p3"]) else W("p3", "2")-.2; a = pulse(ps, ps+.5, t4-.6, t4-.1, t); n = int(2.4e6*se(ps-.3, ps+1.6, t)); pb = A("p4")+.1; b = pulse(pb, pb+.6, te-.7, te-.1, t); m = 600e12*se(pb-.2, pb+2.0, t); ov(lambda o: (o.fade(.32*max(a, b)), o.text(f"{n:,}", 960, 545, 150, a, font="outfit-600", al="c"), o.text("new red blood cells, every second", 960, 612, 38, a, "#ffe3d8", "inter-400", "c"), o.text(f"{int(m/1e9)*10**9:,}"+("+" if m > 599.9e12 else ""), 960, 545, 124, b, font="outfit-600", al="c"), o.text("hemoglobin molecules, every second", 960, 612, 38, b, "#ffe3d8", "inter-400", "c"), o.fade(1-ss(t3, t3+.4, t))))
def sc_credits(f, t, ov):
    t0, te = SC["credits"]; s = t-t0; f.begin((0, 0, -17.5), (3.9, 0, 0), fov=.6, aperture=.0, sh_r=9, fog0=30, fog1=90, bg_top=(.012, .008, .025), bg_bot=(.035, .008, .015), glowc=(.16, .03, .04), glowpos=(.27, .5), glowr=.45, ao_r=.9); f.draw(hb(), inst([-1.2, 0, 0], rot([.15, 1, .1], .5+.3*s))); dust(f, t, (2, 0, 2), (14, 8, 9), 150, .035, (.7, .25, .2)); a = pulse(t0+.3, t0+1., te-1., te-.2, t)
    L_ = [("Built from real molecular structures", "outfit-600", 44, "#ffffff"), ("Protein Data Bank entries", "outfit-500", 25, "#ffb347"), ("Hemoglobin 2DN2, 2DN1   ·   Nucleosome 1KX5   ·   GATA 3VD6", "inter-400", 23, "#d5dcec"), ("RNA polymerase II 5FLM   ·   Spliceosome 6QDV   ·   Nuclear pore 5A9Q", "inter-400", 23, "#d5dcec"), ("Ribosome 5AJ0   ·   tRNA sites 4V5D   ·   EPO receptor 1EER", "inter-400", 23, "#d5dcec"), ("Transferrin receptor 1SUV   ·   AHSP 1Y01", "inter-400", 23, "#d5dcec"), ("Heme enzymes 6HRH, 1E51, 5M7F, 1JR2, 1URO, 2AEX, 3NKS, 2QD1", "inter-400", 23, "#d5dcec"), ("Shown with related stand-ins", "outfit-500", 25, "#ffb347"), ("DMT1 5M87, STEAP 6HCY, HRI kinase 2A19, pump and mitoferrin 1OKC", "inter-400", 23, "#d5dcec"), ("Motion, colors, crowding and some sizes are simplified", "inter-400", 23, "#d5dcec"), ("Narration: Kokoro-82M", "inter-400", 23, "#d5dcec")]
    def go(o):
        y = 300
        for i, (x, fn, sz, c) in enumerate(L_): y += {44: 0, 25: 66, 23: 40}[sz]+(0); o.text(x, 960, y, sz, a*ss(t0+.3+.12*i, t0+.9+.12*i, t), c, fn)
    ov(go)
