"""Thin Python layer over engine.cpp: camera, instances, colours, easing."""
import ctypes, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
L = ctypes.CDLL(os.path.join(HERE, "libengine.so"))
fp = np.ctypeslib.ndpointer(np.float32, flags="C"); ip = np.ctypeslib.ndpointer(np.int32, flags="C")
F, I = ctypes.c_float, ctypes.c_int
L.add_model.argtypes = [I, fp, fp, fp, I]; L.add_mesh.argtypes = [I, fp, fp, fp, I, ip, I]
L.begin.argtypes = [fp]*5; L.draw.argtypes = [I, I, fp, I, I]; L.sprites.argtypes = [I, fp]
L.draw_mesh.argtypes = [I, fp, F, F, F, F, F, F, I]; L.finish.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)

def hexc(h, lin=True):
    h = h.lstrip("#"); c = np.array([int(h[i:i+2], 16)/255 for i in (0, 2, 4)])
    return c**2.2 if lin else c
def C(x): return hexc(x) if isinstance(x, str) else np.asarray(x, float)
def clamp(x, a=0., b=1.): return np.minimum(np.maximum(x, a), b)
def lerp(a, b, t): return a + (b-a)*t
def ss(a, b, x):  # smoothstep
    t = clamp((x-a)/(b-a+1e-9)); return t*t*(3-2*t)
def se(a, b, x):  # smootherstep
    t = clamp((x-a)/(b-a+1e-9)); return t*t*t*(t*(t*6-15)+10)
def pulse(a, b, c, d, x): return ss(a, b, x)*(1-ss(c, d, x))
def nrm(v): v = np.asarray(v, float); return v/(np.linalg.norm(v, axis=-1, keepdims=True)+1e-12)
def rot(axis, ang):
    a = nrm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3)+np.sin(ang)*K+(1-np.cos(ang))*K@K
def randrot(rng, n):
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(n, 3, 3)
def rotfield(axes, ang):  # n axes, n angles -> n matrices
    a = nrm(axes); ang = np.broadcast_to(ang, (len(a),)); K = np.zeros((len(a), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -a[:, 2], a[:, 1], a[:, 2], -a[:, 0], -a[:, 1], a[:, 0]
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]; return np.eye(3)+s*K+(1-c)*(K@K)
def align(a, b):  # rotation taking a -> b
    a, b = nrm(a), nrm(b); v = np.cross(a, b); c = a@b
    if c < -.9999: return rot(np.cross(a, [1, .1, .3]), np.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+K+K@K/(1+c)
def qslerp(R0, R1, t):
    from scipy.spatial.transform import Rotation as R, Slerp
    return Slerp([0, 1], R.from_matrix([R0, R1]))(float(clamp(t))).as_matrix()
def noise1(t, seed=0):  # smooth quasi-random in [-1,1]
    return (np.sin(t*1.0+seed*12.99)+np.sin(t*1.83+seed*7.23+1.3)*.7+np.sin(t*2.71+seed*3.77+4.1)*.45)/2.15
def catmull(P, n):
    P = np.asarray(P, float); m = len(P); Q = np.vstack([2*P[0]-P[1], P, 2*P[-1]-P[-2]]); u = np.linspace(0, m-1-1e-9, n); i = u.astype(int); t = (u-i)[:, None]
    a, b, c, d = Q[i], Q[i+1], Q[i+2], Q[i+3]
    return .5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3)
def keys(t, *kv):  # keyframes [(time, value)...], smootherstep between
    if t <= kv[0][0]: return np.asarray(kv[0][1], float)
    for (a, x), (b, y) in zip(kv, kv[1:]):
        if t < b: return lerp(np.asarray(x, float), np.asarray(y, float), se(a, b, t))
    return np.asarray(kv[-1][1], float)

SOLID = [None]  # render.py dissolves glass <-> solid cells by rendering both
def solid(x): return x if SOLID[0] is None else SOLID[0]
class Model:
    def __init__(s, p, r, c, dyn=False):
        p = f32(p); s.n = len(p); r = f32(np.broadcast_to(r, (s.n,))); c = f32(np.broadcast_to(c, (s.n, 3))); s.p, s.r, s.c = p, r, c
        s.id = L.add_model(s.n, p, r, c, -1)
    def set(s, p, r=None, c=None):
        p = f32(p); s.n = len(p); s.r = f32(np.broadcast_to(s.r if r is None else r, (s.n,))); s.c = f32(np.broadcast_to(s.c if c is None else c, (s.n, 3))); s.p = p
        L.add_model(s.n, p, s.r, s.c, s.id); return s
class Mesh:
    def __init__(s, v, n, f, c=(1, 1, 1)): s.id = -1; s.set(v, n, f, c)
    def set(s, v, n, f, c=(1, 1, 1)):
        s.v = f32(v); s.nn = f32(n); s.f = np.ascontiguousarray(f, np.int32); s.c = f32(np.broadcast_to(c, (len(s.v), 3))); s.id = L.add_mesh(len(s.v), s.v, s.nn, s.c, len(s.f), s.f, s.id); return s
def inst(pos, R=None, s=1., tint=(1, 1, 1), mix=0., em=0., mul=1., keep=1.):
    pos = np.atleast_2d(np.asarray(pos, np.float32)); n = len(pos); q = np.zeros((n, 20), np.float32)
    q[:, :9] = np.eye(3).ravel() if R is None else np.asarray(R).reshape(-1, 9)
    q[:, 9:12] = pos; q[:, 12] = s; q[:, 13:16] = tint; q[:, 16] = mix; q[:, 17] = em; q[:, 18] = mul; q[:, 19] = keep; return q

FIELDS = [("fov", 1), ("key", 3), ("keyc", 3), ("amb_hi", 3), ("amb_lo", 3), ("rim", 3), ("rimc", 3), ("fog", 3), ("fog0", 1), ("fog1", 1), ("bg_top", 3), ("bg_bot", 3), ("glowpos", 2), ("glowc", 3), ("glowr", 1),
  ("ao_r", 1), ("ao_i", 1), ("sh_c", 3), ("sh_r", 1), ("sh_on", 1), ("focus", 1), ("aperture", 1), ("bloom", 1), ("bloom_th", 1), ("expo", 1), ("spec", 1), ("wrap", 1), ("vign", 1), ("outline", 1), ("sat", 1), ("grain", 1), ("nearz", 1)]
BASE = dict(fov=.6, key=(-.5, .8, -.55), keyc=(2.3, 2.15, 2.0), amb_hi=(.55, .62, .8), amb_lo=(.22, .18, .28), rim=(.7, .3, .8), rimc=(.5, .7, 1.1), fog=(.02, .03, .06), fog0=20, fog1=80, bg_top=(.01, .015, .035), bg_bot=(.03, .02, .05),
  glowpos=(.5, .45), glowc=(.03, .05, .1), glowr=.6, ao_r=1., ao_i=1., sh_c=(0, 0, 0), sh_r=20, sh_on=.85, focus=30, aperture=0, bloom=.8, bloom_th=1.1, expo=1., spec=.35, wrap=.25, vign=.55, outline=.35, sat=1.12, grain=1., nearz=.05)
class Frame:
    def __init__(s, w, h, ss):
        s.W, s.H = w, h; L.init(w, h, ss); assert L.env_size() == sum(n for _, n in FIELDS)
    def begin(s, eye, target, up=(0, 1, 0), roll=0., **env):
        e = {**BASE, **env}; s.env = e; s.eye = np.asarray(eye, float); s.fwd = nrm(np.asarray(target, float)-s.eye); r = nrm(np.cross(np.asarray(up, float), s.fwd)); u = np.cross(s.fwd, r)
        c, q = np.cos(roll), np.sin(roll); s.r, s.u = r*c+u*q, u*c-r*q
        if "focus" not in env: e["focus"] = float(np.linalg.norm(np.asarray(target, float)-s.eye))
        if "sh_c" not in env: e["sh_c"] = np.asarray(target, float)
        # light directions are given in camera space (x right, y up, z away) so framing always stays well lit
        for k in ("key", "rim"): v = e[k]; e[k] = s.r*v[0]+s.u*v[1]+s.fwd*v[2]
        s.F = .5*s.H/np.tan(e["fov"]/2); L.begin(f32(s.eye), f32(s.r), f32(s.u), f32(s.fwd), f32(np.concatenate([np.atleast_1d(e[k]) for k, _ in FIELDS])))
    def draw(s, m, q, cast=1): 
        if len(q): L.draw(m.id, len(q), f32(q), 20, cast)
    def mesh(s, m, pos=(0, 0, 0), R=None, sc=1., tint=(1, 1, 1), mix=0., mul=1., ghost=-1., edge=1., pw=2.5, em=0., bump=0., bf=1., cast=1):
        L.draw_mesh(m.id, inst(pos, R, sc, tint, mix, 0, mul)[0], ghost, edge, pw, em, bump, bf, cast)
    def spr(s, pos, r, col, soft=1.5):
        pos = np.atleast_2d(np.asarray(pos, np.float32)); n = len(pos)
        if n: d = np.zeros((n, 8), np.float32); d[:, :3] = pos; d[:, 3] = r; d[:, 4:7] = col; d[:, 7] = soft; L.sprites(n, d)
    def proj(s, p):
        d = np.asarray(p, float)-s.eye; z = d@s.fwd; return np.array([s.W/2+s.F*(d@s.r)/z, s.H/2-s.F*(d@s.u)/z, z])
    def end(s):
        out = np.empty((s.H, s.W, 4), np.uint8); L.finish(out.ctypes.data, None); return out
