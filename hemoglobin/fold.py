"""Structure-based (Go-model) Langevin folding of a globin chain, C-alpha level, using native contacts from PDB 2DN2."""
import sys, numpy as np, os
os.environ.setdefault("PDB_DIR", "pdb")
from assets import hbdata, PDB
ch = sys.argv[1]; d = hbdata(); m = (d["ch"] == ch) & (d["an"] == "CA"); X0 = d["x"][m]*10; X0 = X0-X0.mean(0); N = len(X0); r = np.random.default_rng(3)
D0 = np.linalg.norm(X0[:, None]-X0[None], axis=2); I, J = np.triu_indices(N, 3); nat = D0[I, J] < 10.; Ic, Jc, dc = I[nat], J[nat], D0[I, J][nat]; Ir, Jr = I[~nat], J[~nat]
K = [(np.arange(N-k), np.arange(k, N), D0[np.arange(N-k), np.arange(k, N)], s) for k, s in ((1, 60.), (2, 12.), (3, 5.), (4, 3.))]
s = np.arange(N); X = np.stack([s*3.1-N*1.55, 6*np.sin(s*.19), 6*np.cos(s*.13)], 1)+r.normal(size=(N, 3))*.5; V = np.zeros_like(X); dt, g = .02, .35; out = []; STEPS = 60000
def add(F, i, j, fv): 
    for a in range(3): F[:, a] += np.bincount(i, fv[:, a], N)-np.bincount(j, fv[:, a], N)
for k in range(STEPS):
    T = 1.0*(1-k/STEPS)+.1; F = np.zeros_like(X); ramp = min(1, k/8000)
    for q, (i, j, d0, kk) in enumerate(K): v = X[i]-X[j]; l = np.linalg.norm(v, axis=1); kk = kk if q == 0 else kk*ramp*.6; add(F, i, j, (-kk*(l-d0)/l)[:, None].clip(-60, 60)*v)
    v = X[Ic]-X[Jc]; l2 = (v*v).sum(1); x = dc*dc/l2; x10 = x**5; f = 60*1.4*x10*(x-1)/l2; l = np.sqrt(l2); f = np.where(l > dc*1.05, f-ramp*.55*np.exp(-(l-dc)/16.)/l, f); add(F, Ic, Jc, f.clip(-20, 20)[:, None]*v)
    v = X[Ir]-X[Jr]; l2 = (v*v).sum(1); c = l2 < 36; x = 20./l2[c]; add(F, Ir[c], Jr[c], (12*x**6/l2[c]).clip(0, 20)[:, None]*v[c])
    V = V*(1-g*dt)+F*dt+np.sqrt(2*g*T*dt)*r.normal(size=X.shape); X = X+V*dt
    if k % 100 == 0: out.append(X.copy())
def fit(A, B): a, b = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A-a).T@(B-b)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T@U.T))]); R = Vt.T@D@U.T; return (A-a)@R.T+b
O_ = [fit(out[-1], X0)]
for A in out[-2::-1]: O_.append(fit(A, O_[-1]))
O_ = np.array(O_[::-1]); print(ch, "final RMSD to crystal structure (A):", np.sqrt(((O_[-1]-X0)**2).sum(1).mean()), "native contacts:", (np.linalg.norm(O_[-1][Ic]-O_[-1][Jc], axis=1) < dc*1.2).mean())
np.save(f"{PDB}/fold_{ch}.npy", (O_/10).astype(np.float32))
