"""Cell-scale scenes: blood vessel, marrow, enucleation. Units: micrometres."""
from assets import *
from timeline import *
VR = 15.
def vax(z): return np.stack([5*np.sin(z/38), 3.5*np.sin(z/51+1), z], -1)
@memo
def vessel_cells():
    r = np.random.default_rng(4); n = 250; Lz = 170.; p = np.stack([np.sqrt(r.uniform(0, 1, n))*(VR-3.4), r.uniform(0, 6.283, n), r.uniform(0, Lz, n)], 1); x = np.stack([p[:, 0]*np.cos(p[:, 1]), p[:, 0]*np.sin(p[:, 1]), p[:, 2]], 1)
    for _ in range(160):
        d = x[:, None]-x[None]; d[..., 2] = (d[..., 2]+Lz/2) % Lz-Lz/2; l = np.linalg.norm(d, axis=2)+np.eye(n)*99; m = np.maximum(6.3-l, 0)/l*.25; x += (d*m[..., None]).sum(1); q = np.linalg.norm(x[:, :2], axis=1); k = q > VR-3.2; x[k, :2] *= ((VR-3.2)/q[k])[:, None]
    return x, nrm(r.normal(size=(n, 3))), r.uniform(0, 6.28, n), r.uniform(.25, .8, n), Lz
@memo
def rbclo(): T_, P_, F_ = grid(36, 24); h = .5*np.sqrt(np.maximum(1-np.sin(T_)**2, 0))*(.81+7.83*np.sin(T_)**2-4.39*np.sin(T_)**4); v = np.stack([3.91*np.sin(T_)*np.cos(P_), np.sign(np.cos(T_))*h, 3.91*np.sin(T_)*np.sin(P_)], 1); return Mesh(v, vnorm(v, F_), F_)
@memo
def vesselmesh():
    z = np.linspace(-30, 260, 200); v, n, f = tube(vax(z), VR, 90, bump=.022); return Mesh(v, n, f)
REDENV = dict(fog=(.075, .006, .008), fog0=18, fog1=120, bg_top=(.10, .008, .01), bg_bot=(.06, .004, .008), glowc=(.5, .07, .03), glowr=.34, amb_hi=(.62, .36, .36), amb_lo=(.24, .08, .10), keyc=(2.5, 2.0, 1.75), rim=(.2, .5, .9), rimc=(1.1, .42, .32), ao_r=2.6, spec=.28, wrap=.45, sh_r=42, bloom=.6)
def vessel_view(f, t, eye, tgt, flow, skip=None, **kw):
    x, ax, ph, w, Lz = vessel_cells(); z = (x[:, 2]-flow-eye[2]+22) % Lz-22+eye[2]; P = np.concatenate([x[:, :2], z[:, None]], 1); C0 = vax(z); P[:, :2] += C0[:, :2]
    e_ = np.asarray(eye, float); dz = P[:, 2]-e_[2]; lat = P[:, :2]-(e_[:2]+(vax(P[:, 2])[:, :2]-vax(e_[2:3])[:, :2])); ll = np.linalg.norm(lat, axis=1)+1e-6; w_ = 1-ss(9, 34, np.abs(dz)); P[:, :2] += lat/ll[:, None]*((np.sqrt(ll**2+6.6**2)-ll)*w_)[:, None]
    env = {**REDENV, **kw}; f.begin(eye, tgt, sh_c=np.asarray(eye)+[0, 0, 30], **env)
    d = P-f.eye; vis = (d@f.fwd > -5); R = rotfield(ax, ph+t*w)
    ds = np.linalg.norm(d, axis=1)
    for i in np.array(sorted(np.where(vis)[0], key=lambda q: ds[q]), int):
        if skip is not None and np.linalg.norm(P[i]-skip) < 7.6: continue
        f.mesh(rbcmesh() if ds[i] < 26 else rbclo(), P[i], R[i], 1, C("#9c1218"), 1, bump=.018, bf=1.6)
    f.mesh(vesselmesh(), tint=C("#c4434a"), mix=1, bump=.35, bf=1.6, cast=0)
    r = np.random.default_rng(8); n = 26; pz = (r.uniform(0, Lz, n)-flow*1.05-eye[2]+20) % Lz-20+eye[2]; a = r.uniform(0, 6.28, n); q = vax(pz); q[:, 0] += (VR-2.2)*np.cos(a); q[:, 1] += (VR-2.2)*np.sin(a)
    for i in range(n):
        if np.linalg.norm(q[i]-f.eye) > 5: f.mesh(ball(5, .12, 3.), q[i], rot([1, .3, .2], t*.5+i), 1.0, C("#e8c9a0"), 1, bump=.2, bf=3)
    dust(f, t, np.asarray(eye)+[0, 0, 22], (12, 10, 22), 120, .07, (.9, .28, .12), v=(0, 0, -3))
T_IN = W("v2", "packed"); T_CR = T_IN+1.5
def sc_vessel(f, t, ov):
    if t < T_CR+.6: _ves(f, t, ov)
    if t >= T_CR+.6: _in(f, t, ov)
def _ves(f, t, ov):
    hero = vax(np.array(62.)); s = se(T_IN-3.6, T_CR+.5, t); zc = 0+t*3.4; e0 = vax(np.array(zc))+[2.*np.sin(t*.3), 1.4*np.sin(t*.23+1), 0]
    e1 = hero+[.2, .35, -1.7]; eye = lerp(e0, e1, s**1.6); tg = lerp(vax(np.array(zc+26)), hero, ss(T_IN-5, T_IN-1.5, t))
    vessel_view(f, t, eye, tg, 26*t*(1-.0*s), hero, fov=lerp(1.0, .75, s), aperture=.10*(1-s)+.02, expo=1+1.2*ss(T_CR-.3, T_CR+.5, t))
    if t > T_IN-6.5: f.mesh(rbcmesh(), hero, rot([1, 0, .25], -1.15+.12*t*.8)@rot([0, 1, 0], t*.3), 1, C("#9c1218"), 1, bump=.018, bf=1.6)
    ov(lambda o: o.fade(ss(T_CR-.2, T_CR+.6, t), "#5a0508"))
@memo
def hbbox():  # real packing: ~7 nm between neighbours (270 million in 90 fL)
    r = np.random.default_rng(2); g = np.stack(np.meshgrid(np.arange(-7, 8), np.arange(-4, 5), np.arange(-3, 17), indexing="ij"), -1).reshape(-1, 3)*7.0; g[:, 0] += (g[:, 1]//7 % 2)*3.5; return g+r.uniform(-1.3, 1.3, g.shape), randrot(r, len(g)), nrm(r.normal(size=(len(g), 3))), r.uniform(0, 6.28, (len(g), 3))
HBENV = dict(fog=(.12, .008, .01), fog0=14, fog1=88, bg_top=(.12, .008, .012), bg_bot=(.07, .004, .01), glowc=(.32, .05, .03), glowr=.4, amb_hi=(.66, .52, .52), amb_lo=(.3, .13, .16), keyc=(2.5, 2.2, 2.), rimc=(1., .5, .4), ao_r=1.1, sh_r=26, spec=.4)
def hbcrowd(f, t, off, skip=None, rad=6.6, mul=1.):
    P, R0, ax, ph = hbbox(); P = P+off; Lz = 20*7.; P[:, 2] = (P[:, 2]-f.eye[2]+14) % Lz-14+f.eye[2]; P = P+.45*np.sin(t*.9+ph)
    if skip is not None: P = P[(k := np.linalg.norm(P-skip, axis=1) > rad)]; R0, ax, ph = R0[k], ax[k], ph[k]
    q = inst(P, rotfield(ax, ph[:, 0]+.5*np.sin(t*.45+ph[:, 1]))@R0, mul=mul); q = q[(np.linalg.norm(P-f.eye, axis=1) > 9)]; lod(f, [hb(), hblo(), hbvlo()], q, (19, 46))
def _in(f, t, ov):
    t1, t2 = A("v4")-.4, A("v7")-.3
    if t < t1:
        s = t-T_CR; h = np.array([1.4, -.3, 12.]); eye = keys(t, (T_CR, (-6, 3.5, -34)), (A("v3")+.3, (-4, 1.5, -8)), (t1+.5, (-2, .6, -2.2))); f.begin(eye, lerp(np.array([0, 0, 12.]), h, .8), **{**HBENV, "aperture": .16, "fov": .82, "expo": 1.0})
        dm = ss(A("v3")-.3, A("v3")+1., t); hbcrowd(f, t, np.array([0, 0, 0.]), h, mul=1-.72*dm); f.draw(hb(), inst(h, rot([.2, 1, .1], .35*t), mul=1+.15*dm))
        k = ss(A("v3")+.4, A("v3")+1.8, t); r = np.random.default_rng(1)
        for i in range(8):  # oxygen drifting in
            p = h+nrm(r.normal(size=3)*[1, 1, .6]-[0, 0, .5])*(4.4+6*(1-k)); p = p+.3*np.sin(t+i*np.array([1, 2, 3])); f.draw(dotm(), np.concatenate([inst(p-[.09, 0, 0], s=.2, tint=C("#dff1ff"), mix=1, em=.9*k, keep=float(k > .02)), inst(p+[.09, .05, 0], s=.2, tint=C("#dff1ff"), mix=1, em=.9*k)])) if k > .02 else None; f.spr(p, 1.1, np.array([.10, .2, .34])*k)
        a = pulse(W("v2", "270")-.1, W("v2", "270")+.5, A("v3")-.5, A("v3"), t); n = int(270e6*se(W("v2", "270")-.2, W("v2", "copies")+.3, t))
        ov(lambda o: (o.text(f"{n:,}", 960, 560, 150, a, font="outfit-600", al="c"), o.text("hemoglobin molecules in one red blood cell", 960, 625, 36, a, "#ffe3d8", "inter-400", "c")))
        b = pulse(A("v3")+.1, A("v3")+.8, t1-.3, t1, t); ov(lambda o: o.label(f, h+f.u*2.6+f.r*2.2, "Hemoglobin", "shown at atomic resolution, from its crystal structure", b, 120, -90)); ov(lambda o: o.fade(1-ss(T_CR+.5, T_CR+1.3, t), "#5a0508")); ov(lambda o: o.fade(ss(t1-.35, t1, t)))
    else:
        rw = ss(t2+3.0, t2+7.4, t); m = [W("v5", "nucleus"), W("v5", "ribosomes"), W("v5", "mitochondria")]; g = [pulse(x-.75, x-.35, x+.25, x+.85, t) for x in m]
        yaw = .25*t-3.5*rw*1.3; R3 = rot([1, 0, .2], -.95+.4*rw)@rot([0, 1, 0], yaw); d = lerp(15.5, 23, rw)
        f.begin((0, .1, -d), (0, -1.05-.5*rw, 0), fov=.66, fog0=60, fog1=200, bg_top=(.012, .012, .035), bg_bot=(.035, .008, .02), glowc=(.10, .03, .07), glowr=.5, ao_r=1.6, sh_r=12, spec=.32, bloom=.9, aperture=.0)
        dust(f, t, (0, 0, 4), (16, 9, 14), 160, .05, (.35, .16, .3)); so = ss(m[0]-1.4, m[0]-.6, t); sh = 1-rw
        if not solid(so >= .5): f.mesh(rbcmesh(), (0, 0, 0), R3, 1, C("#9c1218"), 1, bump=.018, bf=1.6, cast=0)
        else: cell(f, t, R=lerp(3.4, 6.2, rw), shape=sh, red=sh, nuc=max(g[0]*.52*sh, rw), nucR=lerp(.42, .62, rw), mito=max(g[2]*sh, rw), ribo=max(g[1]*sh, rw), R3=R3, ghost=.1, edge=.95)
        for i, (x, n) in enumerate(zip(m, ("nucleus", "ribosomes", "mitochondria"))):
            a = pulse(x-.3, x+.05, A("v7")-.5, A("v7")-.1, t); cut = se(x+.15, x+.6, t); X = 960+(i-1)*430
            ov(lambda o, a=a, cut=cut, X=X, n=n: (o.text(n, X, 930, 44, a*(1-.35*cut), font="outfit-500", al="c"), o.line(X-o.width(n, 44, "outfit-500")/2-10, 916, X-o.width(n, 44, "outfit-500")/2-10+(o.width(n, 44, "outfit-500")+20)*cut, 916, a*(cut > 0), "#ff5a48", 5)))
        a = pulse(t2+2.8, t2+3.3, Z("v7")+.2, Z("v7")+.8, t); nd = round(7*rw); ov(lambda o: (o.text(f"{"−" if nd else ""}{nd} day{"" if nd == 1 else "s"}", 960, 960, 64, a, font="outfit-600", al="c"), o.ring(960, 1010, 0, 0)))
        ov(lambda o: o.fade(1-ss(t1, t1+.5, t)))
# ---- marrow
@memo
def island():
    r = np.random.default_rng(12); u = nrm(np.array([[-1, .2, -.5], [-.35, .9, -.3], [.55, .75, -.1], [1, .1, -.35], [.6, -.75, -.4], [-.3, -.9, -.4], [-1, -.4, .5], [1, .5, .8], [0, .4, 1], [.1, -.4, 1.2]])); return u, r.uniform(5.2, 6.6, len(u)), r
def marrow_bg(f, t, n=34, seed=3, tint="#7d3f63"):
    r = np.random.default_rng(seed)
    for i in range(n):
        p = np.array([r.uniform(-75, 75), r.uniform(-40, 40), r.uniform(26, 95)]); s = r.uniform(4.5, 8); p = p+.8*np.sin(t*.25+i*np.array([1, 2, 3])); c = lerp(C(tint), C("#c05060") if i % 3 else C("#d6b27a"), r.uniform(0, .6)); f.mesh(ball(i % 4, .05, 2.6), p, rot([0, 1, .2], i+t*.05), s, c, 1, bump=.25, bf=3, cast=0)
MENV = dict(fog=(.045, .012, .035), fog0=45, fog1=130, bg_top=(.03, .010, .035), bg_bot=(.06, .012, .03), glowc=(.22, .07, .10), glowr=.55, amb_hi=(.62, .5, .7), amb_lo=(.3, .14, .22), keyc=(2.4, 2.1, 1.9), rimc=(1., .6, .8), ao_r=3., sh_r=42, spec=.35, wrap=.4)
HC = np.array([-15.8, 3.1, -9.])  # the erythroblast we follow
def sc_title(f, t, ov): _island(f, t, ov)
def _island(f, t, ov):
    a, b = SC["title"]; s = se(b-1.6, A("m1")+3.0, t); eye = lerp(np.array([10-1.2*(t-a), 6, -58+1.6*(t-a)]), HC+[1.5, 1., -21], s); f.begin(eye, lerp(np.array([0, 0, 0.]), HC, s), fov=.72, aperture=.18, **MENV); marrow_bg(f, t); u, R, r = island()
    mv = lump(GS*[1.25, 1, 1], .09, 3.2, 2, t*.4)*9.5; f.mesh(dynmesh(mv, key="mac"), tint=C("#c98a62"), mix=1, bump=.4, bf=.35)
    for i in range(len(u)):
        p = u[i]*(9.5+R[i]*.95)*[1.22, 1, 1]+.25*np.sin(t*.5+i*np.array([1, 2, 3]))
        if i == 0: continue
        k = i/len(u); f.mesh(ball(i % 4, .03, 2.4), p, rot([.3, 1, 0], i+t*.08), R[i], lerp(C("#8a72d8"), C("#d8453f"), k), 1, bump=.13, bf=2.2)
    cell(f, t, HC, R=6.2, seed=1, ghost=lerp(1.6, .1, ss(.35, 1, s)))
    q = pulse(a+.5, a+1.5, b-.7, b, t); ov(lambda o: o.fade(q*.38)); ov(lambda o: (o.text("How a Red Blood Cell", 960, 500, 112, q, font="outfit-300", al="c"), o.text("Builds Its Hemoglobin", 960, 622, 112, ss(a+.9, a+1.9, t)*(1-ss(b-.7, b, t)), "#ff6a55", "outfit-600", "c")))
    q2 = pulse(a+.2, a+.8, b-.6, b-.1, t); ov(lambda o: o.text("BONE MARROW  ·  SEVEN DAYS EARLIER", 960, 360, 26, q2, "#ffd9b0", "outfit-500", "c", 5))
def lipids(P, N, tail=1.1, head=.42):  # both leaflets for surface points P with normals N
    return np.concatenate([P+N*2.1, P-N*2.1, P+N*tail, P-N*tail]), np.concatenate([np.full(2*len(P), head), np.full(2*len(P), .34)])
@memo
def patch(w=46, d=30, seed=0, jit=.16):
    r = np.random.default_rng(seed); g = np.stack(np.meshgrid(np.arange(-w, w, .82), np.arange(-d, d, .82), indexing="ij"), -1).reshape(-1, 2); g = g+r.normal(size=g.shape)*jit; P = np.stack([g[:, 0], 0*g[:, 0], g[:, 1]], 1); X, R = lipids(P, np.array([0, 1., 0])); n = len(P); c = np.concatenate([np.tile(C(CO["memb"]), (2*n, 1)), np.tile(C(CO["tail"]), (2*n, 1))])*r.uniform(.85, 1.12, (4*n, 1)); return Model(X, R, c)
@memo
def epo():
    d = cached("1EER_n", lambda: load("1EER")); d = dict(d); m = np.isin(d["ch"], ["B", "C"]); u = nrm(d["x"][~m].mean(0)-d["x"][m].mean(0)); R = align(u, [0, 1, 0]); x = (d["x"]-d["x"][m].mean(0))@R.T; w = x[d["ch"] == "B"].mean(0)-x[d["ch"] == "C"].mean(0); x = x@rot([0, 1, 0], np.arctan2(w[2], w[0])+.35).T; x[:, 1] -= x[m, 1].min(); return Model(x[~m]-x[~m].mean(0), d["r"][~m], tone(sub(d, ~m), CO["epo"])), Model(x[m], d["r"][m], tone(sub(d, m), CO["tfr"])), x[~m].mean(0)
def sc_marrow(f, t, ov):
    t3, t4 = W("m3", "called")-1.9, A("m4")-.4
    if t < t3:
        _island(f, t, ov); b = pulse(A("m1")+1.0, A("m1")+1.6, A("m2")-.3, A("m2"), t); ov(lambda o: o.label(f, HC+f.u*5.9, "Erythroblast", "a red blood cell in the making", b, 130, -60))
        L3 = [("Nucleus", HC, W("m2", "nucleus"), (330, -210)), ("Mitochondria", HC+[-3.6, -1.6, -2.6], W("m2", "machinery")-.2, (-330, -120)), ("Ribosomes", HC+[2.4, -4.0, -2.5], W("m2", "machinery")+.35, (300, 120))]
        for n, p, x, (dx, dy) in L3: a = pulse(x-.1, x+.5, t3-.5, t3-.1, t); ov(lambda o, n=n, p=p, a=a, dx=dx, dy=dy: o.label(f, p, n, None, a, dx, dy))
        ov(lambda o: o.fade(ss(t3-.4, t3, t)))
    elif t < t4:
        s = t-t3; e, rc, c0 = epo(); bind = W("m3", "called")+.7; k = se(bind-2.2, bind, t); f.begin((lerp(-9, -3, ss(0, 7, s)), 8, -27+s*.55), (0, 6.2, 0), fov=.66, aperture=.22, fog0=18, fog1=75, fog=(.05, .015, .03), bg_top=(.05, .012, .03), bg_bot=(.03, .012, .04), glowc=(.25, .07, .06), ao_r=.9, sh_r=22, rimc=(.8, .6, .8))
        f.draw(patch(), inst([0, 0, 6]), 0); g = ss(bind, bind+.8, t); f.draw(rc, inst([0, 2.4, 0], mul=1+.35*g, em=.15*g)); r = np.random.default_rng(3)
        for i in range(7): f.draw(rc, inst([[-17, 2.4, 14], [15, 2.4, 9], [26, 2.4, 20], [-28, 2.4, 26], [4, 2.4, 26], [-8, 2.4, 33], [17, 2.4, 33]][i], rot([0, 1, 0], i*1.7+.1*np.sin(t+i))))
        p = c0+[0, 2.4, 0]+np.array([5, 11, -4])*(1-k)+.25*np.sin(t*np.array([1.1, 1.4, .9]))*(1-k); f.draw(e, inst(p, rot([.4, 1, .2], (1-k)*2.5)))
        for i in range(5): f.draw(e, inst(np.array([[-14, 15, 12], [11, 13, 18], [20, 17, 26], [-22, 13, 24], [3, 19, 22]][i])+.6*np.sin(t*.7+i*np.array([1, 2, 3])), rot([1, i, .3], t*.4+i)))
        if g > 0: f.spr(np.array([0, -1.5-6*((t-bind)*.6 % 1), 0]), 5, np.array([.6, .4, .1])*g*(1-(t-bind)*.6 % 1))
        dust(f, t, (0, 9, 6), (26, 10, 18), 110, .12, (.6, .25, .3)); a1 = pulse(W("m3", "called"), W("m3", "called")+.6, W("m3", "Now")+.6, W("m3", "Now")+1.2, t); ov(lambda o: (o.label(f, p+[.6, 1.2, 0], "EPO", "the hormone erythropoietin", a1, 170, -90), o.label(f, np.array([-2.6, 5.4, 0]), "EPO receptor", None, a1, -170, -50)))
        a2 = pulse(W("m3", "commits")-.2, W("m3", "commits")+.5, t4-.6, t4-.1, t); ov(lambda o: o.caption("One job: hemoglobin", a2)); ov(lambda o: o.fade(max(1-ss(t3, t3+.5, t), ss(t4-.4, t4, t))))
    else: _two(f, t, ov, t4)
def chain(which="A", hm=False):
    return _chain(which, hm)
@memo
def _chain(which, hm):
    d = hbdata(); m = (d["ch"] == which) & ((d["res"] == "HEM") == hm); d = sub(d, m); c0 = hbdata()["x"][(hbdata()["ch"] == which) & (hbdata()["res"] != "HEM")].mean(0); c = tone(d, CO["alpha"] if which in "AC" else CO["beta"]) if not hm else hemecol(d)
    return Model(d["x"]-c0, d["r"], c)
def hemecol(d): c = np.tile(C("#e8261c"), (len(d["x"]), 1)); c[d["el"] == "N"] = C("#6f8cff"); c[d["el"] == "O"] = C("#ff8a6a"); c[d["el"] == "FE"] = C(CO["iron"]); return c
def _two(f, t, ov, t4):
    tg, th, ta = A("m5"), A("m6"), A("m7"); s = t-t4; f.begin((0, .3, -13.5), (0, 0, 0), fov=.6, aperture=.0, fog0=30, fog1=90, bg_top=(.012, .012, .04), bg_bot=(.03, .01, .035), glowc=(.06, .05, .16), glowr=.6, ao_r=.6, sh_r=8, spec=.5, bloom=1.)
    dust(f, t, (0, 0, 3), (12, 7, 10), 160, .035, (.3, .3, .6)); g, h, e = ss(tg-.5, tg+.6, t), ss(th-.4, th+.8, t), se(ta+1.0, ta+4.6, t); R = rot([.15, 1, .1], .55*s)
    if g > .01: f.draw(_chain("A", False), inst([lerp(-3.4, 0, e), .3, lerp(3, 0, g)-1.5*e], R, 1.0, keep=1., mul=g))
    if h > .01: 
        d = hbdata(); m = Rh = rot([0, 1, 0], .75*np.sin(.7*s-1.))@rot([1, 0, 0], .35); f.draw(hemebig(), inst([lerp(3.6, 11, e), .3, 0], Rh, 3.1, mul=h, em=.25*h)); f.spr([lerp(3.6, 11, e), .3, .5], 3.4, np.array([.3, .05, .02])*h*.5, 2.5)
    a = pulse(tg, tg+.6, ta+.8, ta+1.4, t); b = pulse(th+.6, th+1.2, ta+.8, ta+1.4, t); ov(lambda o: (o.text("GLOBIN", 480, 905, 54, a, "#ff9b86", "outfit-600", "c", 6), o.text("the protein", 480, 950, 30, a, "#d5dcec", "inter-400", "c"), o.text("HEME", 1440, 905, 54, b, "#ffc45a", "outfit-600", "c", 6), o.text("the iron-holder (shown larger)", 1450, 950, 30, b, "#d5dcec", "inter-400", "c"), o.text("+", 960, 560, 90, b*.9, font="outfit-300", al="c")))
    ov(lambda o: o.fade(1-ss(t4, t4+.5, t)))
@memo
def hemebig():
    d = hbdata(); d = sub(d, (d["ch"] == "A") & (d["res"] == "HEM")); x = d["x"]-d["x"][d["el"] == "FE"]; U, _, Vt = np.linalg.svd(x-x.mean(0), full_matrices=False); x = x@Vt.T; B = [(i, j) for i in range(len(x)) for j in range(i) if np.linalg.norm(x[i]-x[j]) < (.22 if "FE" in (d["el"][i], d["el"][j]) else .17)]; c = hemecol(d); P, R, K = [x], [np.where(d["el"] == "FE", .07, .043)], [c]
    for i, j in B: s = np.linspace(.1, .9, 9)[:, None]; P.append(x[i]*(1-s)+x[j]*s); R.append(np.full(9, .021)); K.append(np.where(s < .5, c[i], c[j]))
    return Model(np.concatenate(P)*1.0, np.concatenate(R), np.concatenate(K))
