"""Python port of relay_case_study (ND-WCA, WCA, PSO, GWO, WOA, HHO) + main experiment.
Run: python relay_all.py
"""
import math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hho_relay import relay_scenario, relay_objective, HHO

OUT = os.path.dirname(os.path.abspath(__file__))


class Tracker:
    def __init__(self, fobj, lb, MaxFEs):
        self.fobj, self.FEs, self.bsf, self.bx = fobj, 0, np.inf, np.array(lb, float)
        self.curve = np.full(MaxFEs, np.nan)

    def __call__(self, x):
        f = self.fobj(x); self.FEs += 1
        if f < self.bsf:
            self.bsf = f; self.bx = np.array(x, float)
        self.curve[self.FEs - 1] = self.bsf
        return f


# ----------------------------------------------------------------- WCA core
def wca_core(fobj, lb, ub, dim, MaxFEs, Npop, rng, mode, alpha=2.0, beta=1.5, dinit=1e-3, stats=None):
    Nsr, C, dmin, PR = 4, 2.0, 1e-12, 0.1
    Nst = Npop - Nsr
    lb = np.asarray(lb, float).ravel(); ub = np.asarray(ub, float).ravel()
    T = Tracker(fobj, lb, MaxFEs); ev = T
    MaxIter = MaxFEs / Npop
    pop = lb + rng.random((Npop, dim)) * (ub - lb)
    cost = np.array([ev(pop[i]) for i in range(Npop)])
    ix = np.argsort(cost, kind="stable"); cost = cost[ix]; pop = pop[ix]

    while T.FEs < MaxFEs:
        ref = cost[Nsr]; dif = np.abs(cost[:Nsr] - ref)
        if dif.sum() == 0:
            NS = (Nst // Nsr) * np.ones(Nsr, int)
        else:
            NS = np.floor(dif / dif.sum() * Nst + 0.5).astype(int)   # MATLAB round
        dN = Nst - NS.sum(); k = 0
        while dN != 0:
            s = int(np.sign(dN))
            if NS[k] + s >= 0:
                NS[k] += s; dN -= s
            k += 1
            if k >= Nsr: k = 0
        owner = np.repeat(np.arange(Nsr), NS)       # 0 = sea, 1..3 = rivers

        for j in range(Nst):
            r = Nsr + j; o = owner[j]
            if o == 0:
                pop[r] = pop[r] + rng.random() * C * (pop[0] - pop[r])
            else:
                pop[r] = pop[r] + rng.random(dim) * C * (pop[o] - pop[r])
        for k in range(1, Nsr):
            pop[k] = pop[k] + rng.random(dim) * C * (pop[0] - pop[k])
        pop = np.clip(pop, lb, ub)
        for i in range(1, Npop):
            if T.FEs >= MaxFEs: break
            cost[i] = ev(pop[i])
        if T.FEs >= MaxFEs: break

        for j in range(Nst):
            r = Nsr + j; o = owner[j]
            if cost[r] < cost[o]:
                pop[[r, o]] = pop[[o, r]]; cost[[r, o]] = cost[[o, r]]
        for k in range(1, Nsr):
            if cost[k] < cost[0]:
                pop[[k, 0]] = pop[[0, k]]; cost[[k, 0]] = cost[[0, k]]

        p = T.FEs / MaxFEs
        if mode == "nd":
            dmax = dmin + (dinit - dmin) * (1 - p ** alpha) ** beta
        else:
            dmax = dinit * (1 - 1 / MaxIter) ** (p * MaxIter)

        for k in range(1, Nsr):
            close = np.linalg.norm(pop[0] - pop[k]) < dmax
            rnd = (not close) and rng.random() < PR
            if stats is not None:
                stats["river_checks"] = stats.get("river_checks", 0) + 1
                stats["river_thr"] = stats.get("river_thr", 0) + int(close)
                stats["river_rnd"] = stats.get("river_rnd", 0) + int(rnd)
            if close or rnd:
                for j in np.where(owner == k)[0]:
                    if T.FEs >= MaxFEs: break
                    r = Nsr + j
                    pop[r] = lb + rng.random(dim) * (ub - lb); cost[r] = ev(pop[r])
        for j in np.where(owner == 0)[0]:
            if T.FEs >= MaxFEs: break
            r = Nsr + j
            if np.linalg.norm(pop[0] - pop[r]) < dmax:
                if stats is not None: stats["sea_thr"] = stats.get("sea_thr", 0) + 1
                pop[r] = lb + rng.random(dim) * (ub - lb); cost[r] = ev(pop[r])
    return T.bx, T.bsf, T.curve


def ND_WCA(fobj, lb, ub, dim, MaxFEs, Npop, rng, alpha=2.0, beta=1.5, dinit=1e-3, stats=None):
    return wca_core(fobj, lb, ub, dim, MaxFEs, Npop, rng, "nd", alpha, beta, dinit, stats)

def WCA(fobj, lb, ub, dim, MaxFEs, Npop, rng, dinit=1e-3, stats=None):
    return wca_core(fobj, lb, ub, dim, MaxFEs, Npop, rng, "std", dinit=dinit, stats=stats)


# ---------------------------------------------------------------------- PSO
def PSO(fobj, lb, ub, dim, MaxFEs, Npop, rng):
    lb = np.asarray(lb, float).ravel(); ub = np.asarray(ub, float).ravel()
    vmax = 0.2 * (ub - lb); T = Tracker(fobj, lb, MaxFEs); ev = T
    X = lb + rng.random((Npop, dim)) * (ub - lb); V = np.zeros((Npop, dim))
    pc = np.array([ev(X[i]) for i in range(Npop)])
    PB = X.copy(); ig = int(np.argmin(pc)); gc = pc[ig]; GB = X[ig].copy()
    while T.FEs < MaxFEs:
        w = 0.9 - 0.5 * T.FEs / MaxFEs
        for i in range(Npop):
            if T.FEs >= MaxFEs: break
            V[i] = w * V[i] + 2 * rng.random(dim) * (PB[i] - X[i]) + 2 * rng.random(dim) * (GB - X[i])
            V[i] = np.clip(V[i], -vmax, vmax)
            X[i] = np.clip(X[i] + V[i], lb, ub)
            f = ev(X[i])
            if f < pc[i]: pc[i] = f; PB[i] = X[i]
            if f < gc: gc = f; GB = X[i].copy()
    return T.bx, T.bsf, T.curve


# ---------------------------------------------------------------------- GWO
def GWO(fobj, lb, ub, dim, MaxFEs, Npop, rng):
    lb = np.asarray(lb, float).ravel(); ub = np.asarray(ub, float).ravel()
    T = Tracker(fobj, lb, MaxFEs); ev = T
    X = lb + rng.random((Npop, dim)) * (ub - lb)
    cost = np.array([ev(X[i]) for i in range(Npop)])
    while T.FEs < MaxFEs:
        ix = np.argsort(cost, kind="stable"); L = X[ix[:3]].copy()
        a = 2 * (1 - T.FEs / MaxFEs)
        for i in range(Npop):
            if T.FEs >= MaxFEs: break
            Xn = np.zeros((3, dim))
            for k in range(3):
                A = 2 * a * rng.random(dim) - a; Cc = 2 * rng.random(dim)
                D = np.abs(Cc * L[k] - X[i]); Xn[k] = L[k] - A * D
            X[i] = np.clip(Xn.mean(axis=0), lb, ub)
            cost[i] = ev(X[i])
    return T.bx, T.bsf, T.curve


# ---------------------------------------------------------------------- WOA
def WOA(fobj, lb, ub, dim, MaxFEs, Npop, rng):
    lb = np.asarray(lb, float).ravel(); ub = np.asarray(ub, float).ravel(); b = 1
    T = Tracker(fobj, lb, MaxFEs); ev = T
    X = lb + rng.random((Npop, dim)) * (ub - lb)
    for i in range(Npop): ev(X[i])
    while T.FEs < MaxFEs:
        a = 2 - 2 * T.FEs / MaxFEs; a2 = -1 - T.FEs / MaxFEs
        for i in range(Npop):
            if T.FEs >= MaxFEs: break
            Xb = T.bx.copy(); A = 2 * a * rng.random() - a; Cc = 2 * rng.random()
            l = (a2 - 1) * rng.random() + 1
            if rng.random() < 0.5:
                if abs(A) >= 1:
                    Xr = X[rng.integers(Npop)]; Xn = Xr - A * np.abs(Cc * Xr - X[i])
                else:
                    Xn = Xb - A * np.abs(Cc * Xb - X[i])
            else:
                Xn = np.abs(Xb - X[i]) * math.exp(b * l) * math.cos(2 * math.pi * l) + Xb
            X[i] = np.clip(Xn, lb, ub); ev(X[i])
    return T.bx, T.bsf, T.curve


# --------------------------------------------------------------- experiment
NAMES = ["ND-WCA", "WCA", "PSO", "GWO", "WOA", "HHO"]
MaxFEs, Npop, nRuns, dim = 30000, 30, 30, 2
ALPHA, BETA = 2.0, 1.5
SCEN = relay_scenario(2026)
LB, UB = [0, 0], [SCEN["area"]] * 2


def run_job(job):
    name, r, alpha, beta = job
    rng = np.random.default_rng(r)                  # paired seed across algorithms
    fobj = lambda x: relay_objective(x, SCEN)
    if name == "ND-WCA": res = ND_WCA(fobj, LB, UB, dim, MaxFEs, Npop, rng, alpha, beta)
    elif name == "WCA":  res = WCA(fobj, LB, UB, dim, MaxFEs, Npop, rng)
    elif name == "PSO":  res = PSO(fobj, LB, UB, dim, MaxFEs, Npop, rng)
    elif name == "GWO":  res = GWO(fobj, LB, UB, dim, MaxFEs, Npop, rng)
    elif name == "WOA":  res = WOA(fobj, LB, UB, dim, MaxFEs, Npop, rng)
    else:                res = HHO(fobj, LB, UB, dim, MaxFEs, Npop, rng)
    return name, r, res


def holm_adjust(p):
    p = np.asarray(p, float); m = len(p); ix = np.argsort(p); adj = (m - np.arange(m)) * p[ix]
    adj = np.minimum(1, np.maximum.accumulate(adj)); out = np.zeros(m); out[ix] = adj
    return out


if __name__ == "__main__":
    import pandas as pd
    from scipy.stats import wilcoxon, rankdata
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Pool() as pool:
        jobs = [(n, r, ALPHA, BETA) for r in range(1, nRuns + 1) for n in NAMES]
        res = pool.map(run_job, jobs)
        nA = len(NAMES)
        cap = np.zeros((nRuns, nA)); pos = np.zeros((nRuns, nA, 2)); curveSum = np.zeros((nA, MaxFEs))
        for name, r, (x, f, c) in res:
            a = NAMES.index(name); cap[r - 1, a] = -f; pos[r - 1, a] = x; curveSum[a] += c
        meanCurve = curveSum / nRuns

        df = pd.DataFrame(cap, columns=[n.replace("-", "_") for n in NAMES]); df.insert(0, "Run", range(1, nRuns + 1))
        df.to_csv(os.path.join(OUT, "relay_results_runs.csv"), index=False)
        S = pd.DataFrame({"Algorithm": NAMES, "Mean": cap.mean(0), "Std": cap.std(0, ddof=1), "Best": cap.max(0),
                          "Worst": cap.min(0), "Median": np.median(cap, 0)})
        S.to_csv(os.path.join(OUT, "relay_results_summary.csv"), index=False); print(S.to_string(index=False))

        p = np.ones(nA - 1); sgn = np.zeros(nA - 1)
        for a in range(1, nA):
            d = cap[:, 0] - cap[:, a]; nz = d != 0
            if nz.any():
                p[a - 1] = wilcoxon(cap[:, 0], cap[:, a], zero_method="wilcox").pvalue
                rk = rankdata(np.abs(d[nz])); dn = d[nz]
                sgn[a - 1] = np.sign(rk[dn > 0].sum() - rk[dn < 0].sum())
        padj = holm_adjust(p)
        sym = ["=" if padj[k] >= 0.05 else ("+" if sgn[k] > 0 else "-") for k in range(nA - 1)]
        W = pd.DataFrame({"Versus": NAMES[1:], "p_raw": p, "p_holm": padj, "Result": sym})
        W.to_csv(os.path.join(OUT, "relay_wilcoxon.csv"), index=False); print(W.to_string(index=False))

        ib = int(np.argmax(cap[:, 0])); bestRelay = pos[ib, 0]
        print(f"Best ND-WCA relay: ({bestRelay[0]:.2f}, {bestRelay[1]:.2f}), capacity {cap[ib, 0]:.3f} Mbps")

        # convergence figure
        plt.figure(figsize=(7, 4.5)); x = np.unique(np.round(np.logspace(0, np.log10(MaxFEs), 400)).astype(int))
        for a, st in zip(range(nA), ["-", "--", ":", "-.", "-", "--"]):
            plt.plot(x, -meanCurve[a, x - 1], st, lw=1.6, label=NAMES[a])
        plt.xscale("log"); plt.grid(alpha=.3); plt.xlabel("Function evaluations")
        plt.ylabel("Mean min-user capacity (Mbps)"); plt.title("Convergence on relay placement (30 runs)")
        plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig6_convergence.png"), dpi=200); plt.close()

        # relay map
        U = SCEN["users"]; bs = SCEN["bs"]
        dBS = np.linalg.norm(U - bs, axis=1); dR = np.linalg.norm(U - bestRelay, axis=1)
        crit = int(np.argmax(np.minimum(dBS, dR)))
        plt.figure(figsize=(6.5, 6))
        for i in range(len(U)):
            t = bestRelay if dR[i] < dBS[i] else bs
            plt.plot([U[i, 0], t[0]], [U[i, 1], t[1]], "--", color=".7", lw=.8)
        h1, = plt.plot(U[:, 0], U[:, 1], "o", ms=7, mfc="#3380e6", mec="k", ls="")
        h2, = plt.plot(*bs, "^", ms=12, mfc="r", mec="k", ls="")
        h3, = plt.plot(*bestRelay, "s", ms=12, mfc="g", mec="k", ls="")
        h4, = plt.plot(*U[crit], "o", ms=12, mfc="none", mec="m", mew=2, ls="")
        for i, (ux, uy) in enumerate(U, 1): plt.text(ux + 8, uy + 8, f"U{i}", fontsize=8)
        plt.xlim(0, 1000); plt.ylim(0, 1000); plt.gca().set_aspect("equal"); plt.xlabel("x (m)"); plt.ylabel("y (m)")
        plt.title("Relay placement found by ND-WCA")
        plt.legend([h1, h2, h3, h4], ["Users", "Base station", "Relay (ND-WCA)", "Critical user"], loc="center left", bbox_to_anchor=(1, .5))
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig7_relay_map.png"), dpi=200); plt.close()

        # sensitivity
        grid = [(2, 1), (2, 1.5), (1, 1), (3, 1.5), (2, 2)]
        sj = [("ND-WCA", r, g[0], g[1]) for g in grid for r in range(1, nRuns + 1)]
        sr = pool.map(run_job, sj)
        cs = np.array([-x[2][1] for x in sr]).reshape(len(grid), nRuns)
        Sens = pd.DataFrame({"alpha": [g[0] for g in grid], "beta": [g[1] for g in grid], "Mean": cs.mean(1),
                             "Std": cs.std(1, ddof=1), "Median": np.median(cs, 1)})
        Sens.to_csv(os.path.join(OUT, "relay_sensitivity.csv"), index=False); print(Sens.to_string(index=False))
