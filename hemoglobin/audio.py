"""Original score + sound design, synthesised from scratch, ducked under the narration. usage: audio.py out.wav"""
import sys, numpy as np, soundfile as sf
from scipy.signal import fftconvolve, butter, sosfilt, resample_poly
from timeline import *
SR = 48000; N = int(END*SR)+SR; rng = np.random.default_rng(0); T = np.arange(N)/SR
hz = lambda m: 440*2**((m-69)/12)
def put(buf, x, t0, pan=0., g=1.):
    i = int(t0*SR); a, b = max(i, 0), min(i+len(x), N)
    if b > a: y = x[a-i:b-i]*g; buf[a:b, 0] += y*np.cos((pan+1)*np.pi/4); buf[a:b, 1] += y*np.sin((pan+1)*np.pi/4)
def env(n, a, r): e = np.ones(n); k = min(int(a*SR), n//2); q = min(int(r*SR), n//2); e[:k] = np.sin(np.linspace(0, np.pi/2, k))**2; e[n-q:] *= np.cos(np.linspace(0, np.pi/2, q))**2; return e
def pad(m, d, bright):
    n = int(d*SR); t = np.arange(n)/SR; o = np.zeros(n); f = hz(m)
    for dt in (-.0035, 0, .0038):
        for h in range(1, 9): o += np.sin(2*np.pi*f*h*(1+dt)*t+rng.uniform(0, 6.28))*h**-(2.6-1.1*bright)*(1+.25*np.sin(2*np.pi*(.07+.03*h)*t+h))
    return o*env(n, 1.8, 2.2)/3
def pluck(m, d=2.2, b=1.): n = int(d*SR); t = np.arange(n)/SR; f = hz(m); return (np.sin(2*np.pi*f*t+b*1.4*np.exp(-t*7)*np.sin(2*np.pi*f*2*t))*np.exp(-t*2.6)+.25*np.sin(2*np.pi*f*3.01*t)*np.exp(-t*7))*np.minimum(t*250, 1)*env(n, .001, .2)
def bell(m, d=3.5): n = int(d*SR); t = np.arange(n)/SR; f = hz(m); return sum(a*np.sin(2*np.pi*f*r*t)*np.exp(-t*q) for r, a, q in ((1, 1, 1.5), (2.0, .5, 2.4), (2.76, .3, 3.4), (5.4, .13, 6)))*np.minimum(t*400, 1)*env(n, .001, .3)
def whoosh(d=1.8, lo=180, hi=2400):
    n = int(d*SR); w = rng.normal(size=n); o = np.zeros(n); k = 24; e = np.linspace(0, 1, n)
    for i in range(k): c = lo*(hi/lo)**(i/k); s = butter(2, [c, min(c*1.35, 20000)], "band", fs=SR, output="sos"); o += sosfilt(s, w)*np.exp(-((np.sin(e*np.pi)*.95-i/k)/.13)**2)
    return o*np.sin(e*np.pi)**1.6*1.4
def boom(d=3.): n = int(d*SR); t = np.arange(n)/SR; return np.sin(2*np.pi*(38*t+34*(1-np.exp(-t*9))/9))*np.exp(-t*1.7)*np.minimum(t*200, 1)
def heart():
    n = int(.9*SR); t = np.arange(n)/SR; g = lambda t0, a: a*np.sin(2*np.pi*(46*(t-t0)+2.2*(1-np.exp(-(t-t0)*28))))*np.exp(-(t-t0)*13)*(t > t0); return g(0, 1.)+g(.27, .65)
music, wet, fx = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)); BAR = 60/76*4
#            root chords per scene (midi), brightness, arpeggio level
Dm = [(38, 57, 62, 65, 69), (34, 58, 62, 65, 70), (41, 57, 60, 65, 72), (36, 55, 60, 64, 67)]; Bb = [(34, 58, 62, 65, 69), (41, 57, 60, 65, 69), (43, 58, 62, 67, 70), (39, 58, 63, 67, 70)]; G = [(43, 59, 62, 66, 69), (40, 59, 62, 67, 71), (36, 60, 64, 67, 71), (38, 57, 62, 66, 69)]
MOOD = dict(vessel=(Dm, .25, .0), title=(G, .9, .5), marrow=(G, .5, .35), gene=(Dm, .4, .55), splice=(Dm, .5, .7), ribosome=(Bb, .55, .8), iron=(Dm, .45, .55), heme=(Bb, .55, .8), assembly=(G, .7, .6), balance=(Dm, .4, .7), fill=(Bb, .5, .45), payoff=(G, .85, .9), credits=(G, .5, .3))
t = 0.; b = 0
while t < END:
    nm = next((n for n, a, z in SCENES if a <= t+.6 < z), "credits"); ch, br, ar = MOOD[nm]; c = ch[b//1 % 4] if nm in ("title", "payoff") else ch[(b//2) % 4]
    for m in c[1:]: put(wet, pad(m, BAR+2.2, br), t-.2, rng.uniform(-.6, .6), .050)
    put(music, pad(c[0], BAR+1.6, .1), t-.1, 0, .13); 
    if ar:
        for k in range(8):
            if rng.uniform() < .84: m = c[1:][(k*3+b) % 4]+12*(1+(k % 4 == 3)); put(wet, pluck(m, b=br), t+k*BAR/8+rng.uniform(-.006, .006), .7*np.sin(k*2.4+b), .045*ar*(1. if k % 2 == 0 else .7))
    t += BAR; b += 1
for n in ("vessel",): 
    x = .6
    while x < W("v2", "packed")+1.2: put(music, heart(), x, 0, .50); x += .92
x = A("p3")
while x < END-10: put(music, heart(), x, 0, .38); x += .92
# ---- effects tied to picture
wh = whoosh(); put(fx, whoosh(2.6, 140, 1800), W("v2", "packed")-.6, 0, .30)
for n, a, z in SCENES[1:]: put(fx, wh, a-.95, .3*(-1)**len(n), .16)
put(wet, boom(), SC["title"][0]+.7, 0, .75); [put(wet, bell(m), SC["title"][0]+.7+i*.09, (-1)**i*.4, .075) for i, m in enumerate((67, 74, 78, 83))]
def hit(t, m, g=.07, p=0): put(wet, bell(m), t, p, g)
for x, m in ((W("m3", "called")+.7, 74), (W("g2", "GATA")+.6, 69), (A("g3")+4.5, 72), (W("s2", "cuts"), 77), (W("s2", "joins"), 81), (W("s3", "cap"), 74), (W("r3", "delivers"), 70), (W("r6", "empty"), 65), (W("i4", "falls"), 77), (W("i5", "electron"), 82), (W("i6", "pass"), 74), (W("a4", "lock"), 71), (W("a5", "together")+.4, 74), (W("b3", "returns"), 77), (W("f2", "throws")+1, 62)): hit(x, m)
import sc_heme as H_
ST = H_.stept(); [hit(ST[i]+.1, (65, 67, 70, 72, 74, 77, 79, 82)[i], .085, (i-3.5)/6) for i in range(8)]; [hit(W("h6", "color")+i*.12, m, .06, (-1)**i*.5) for i, m in enumerate((70, 74, 77, 81, 86, 89))]
q = W("h7", "center")+.05; put(wet, boom(), q, 0, .6); [hit(q+i*.05, m, .075, (-1)**i*.4) for i, m in enumerate((62, 69, 74, 77, 81, 86))]
q = Z("a6")-.7; put(wet, boom(), q, 0, .5); [hit(q+i*.05, m, .07, (-1)**i*.4) for i, m in enumerate((67, 71, 74, 78, 83))]
for i, x in enumerate((W("p1", "binds")-.5, W("p1", "shifts")+.3, W("p1", "next")+.2, W("p1", "easier")+.7)): hit(x, (71, 74, 78, 83)[i], .08)
put(wet, boom(), A("p4")+2.0, 0, .55); put(fx, whoosh(2.2, 140, 1800), W("p2", "hemoglobins")-1.4 if any("hemoglobins" in w[0] for w in WORDS["p2"]) else A("p2")+4, 0, .28)
n = int(3.4*SR); ir = rng.normal(size=(n, 2))*np.exp(-np.arange(n)/SR*2.1)[:, None]; ir = sosfilt(butter(2, [220, 5200], "band", fs=SR, output="sos"), ir, axis=0); ir /= np.sqrt((ir**2).sum(0)); rv = np.stack([fftconvolve(wet[:, i]+.35*fx[:, i], ir[:, i])[:N] for i in (0, 1)], 1); bed = music+wet*.75+fx+rv*.55
bed = sosfilt(butter(2, 28, "high", fs=SR, output="sos"), bed, axis=0)
# ---- narration, gently compressed and de-boomed; the bed ducks beneath it
vo = np.zeros(N)
for cid, (a, z) in CUE.items():
    if z > a: x, sr = sf.read(f"{VO}/{cid}.wav"); x = resample_poly(x, 2, 1) if sr == 24000 else x; i = int(a*SR); vo[i:i+len(x)] += x
vo = sosfilt(butter(2, 75, "high", fs=SR, output="sos"), vo); w = int(.02*SR); e = np.sqrt(np.convolve(vo**2, np.ones(w)/w, "same"))+1e-6; th = .10; vo = vo*np.where(e > th, (e/th)**-.35, 1.); vo *= .15/np.sqrt((vo[np.abs(vo) > .01]**2).mean())
act = np.convolve((e > .008).astype(float), np.hanning(int(.55*SR)), "same"); act = np.clip(act/(.12*SR), 0, 1); g = 1-.62*act; bed *= (.060/np.sqrt((bed**2).mean()))*g[:, None]
fade = np.clip(T/1.0, 0, 1)*np.clip((END-.1-T)/3., 0, 1); mix = (bed*fade[:, None]+vo[:, None])[:int(END*SR)]; mix = np.tanh(mix*1.15)/1.15; mix *= .89/np.abs(mix).max(); sf.write(sys.argv[1], mix.astype(np.float32), SR); print("audio", len(mix)/SR, "vo/bed rms", np.sqrt((vo[vo != 0]**2).mean()), np.sqrt((bed**2).mean()))
