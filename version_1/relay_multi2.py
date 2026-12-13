"""Extended multi-relay study: several random layouts x K, adds DE and CMA-ES (own implementation) and ND-WCA beta=1 variant.
Run: python relay_multi2.py [quick]
"""
import os, sys, time, math
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relay_multi as rm
from relay_multi import make_scenario, objective, metrics, RandomSearch, AREA
from relay_all import ND_WCA, WCA, PSO, GWO, WOA, Tracker, holm_adjust
from hho_relay import HHO

OUT = os.path.dirname(os.path.abspath(__file__))


def DE(fobj, lb, ub, dim, MaxFEs, Npop, rng, F=0.5, CR=0.9):
    lb = np.asarray(lb, float); ub = np.asarray(ub, float); T = Tracker(fobj, lb, MaxFEs)
    X = lb + rng.random((Npop, dim)) * (ub - lb); cost = np.array([T(x) for x in X])
    while T.FEs < MaxFEs:
        for i in range(Npop):
            if T.FEs >= MaxFEs: break
            a, b, c = rng.choice([j for j in range(Npop) if j != i], 3, replace=False)
            v = np.clip(X[a] + F * (X[b] - X[c]), lb, ub)
            mask = rng.random(dim) < CR; mask[rng.integers(dim)] = True
            u = np.where(mask, v, X[i]); fu = T(u)
            if fu <= cost[i]: X[i] = u; cost[i] = fu
    return T.bx, T.bsf, T.curve


def CMAES(fobj, lb, ub, dim, MaxFEs, Npop, rng):
    """Standard (mu/mu_w, lambda)-CMA-ES (Hansen defaults), box handled by clipping before evaluation."""
    lb = np.asarray(lb, float); ub = np.asarray(ub, float); T = Tracker(fobj, lb, MaxFEs); n = dim
    lam = 4 + int(3 * math.log(n)); mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n); cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = lb + rng.random(n) * (ub - lb); sigma = 0.3 * (ub - lb).mean()
    pc = np.zeros(n); ps = np.zeros(n); Bm = np.eye(n); D = np.ones(n); C = np.eye(n); eig = 0; gen = 0
    while T.FEs < MaxFEs:
        Z = rng.standard_normal((lam, n)); Y = (Z * D) @ Bm.T; Xs = m + sigma * Y
        fs = []
        for x in Xs:
            if T.FEs >= MaxFEs: return T.bx, T.bsf, T.curve
            fs.append(T(np.clip(x, lb, ub)))
        ix = np.argsort(fs)[:mu]; ym = w @ Y[ix]; m = m + sigma * ym
        invsqrtC = Bm @ np.diag(1 / D) @ Bm.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ ym)
        gen += 1
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * ym
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cmu * (Y[ix].T * w) @ Y[ix]
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1)); sigma = min(sigma, 1e4)
        C = (C + C.T) / 2; ev, Bm = np.linalg.eigh(C); D = np.sqrt(np.maximum(ev, 1e-20))
    return T.bx, T.bsf, T.curve


NAMES = ["ND-WCA", "ND-WCA(b=1)", "WCA", "PSO", "GWO", "WOA", "HHO", "DE", "CMA-ES", "RandomSearch"]
ALGS = {"ND-WCA": lambda *a: ND_WCA(*a, 2.0, 1.5), "ND-WCA(b=1)": lambda *a: ND_WCA(*a, 2.0, 1.0), "WCA": WCA,
        "PSO": PSO, "GWO": GWO, "WOA": WOA, "HHO": HHO, "DE": DE, "CMA-ES": CMAES, "RandomSearch": RandomSearch}
MaxFEs, Npop, nRuns = 30000, 30, 15
LAYOUTS, KS = 6, [4, 6]
SCEN = None


def run_job(job):
    name, r = job; s = SCEN; dim = 2 * s["K"]
    rng = np.random.default_rng(r)
    x, f, c = ALGS[name](lambda z: objective(z, s), [0] * dim, [AREA] * dim, dim, MaxFEs, Npop, rng)
    return name, r, x, f, c


if __name__ == "__main__":
    import pandas as pd
    from scipy.stats import wilcoxon, friedmanchisquare, rankdata
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if len(sys.argv) > 1 and sys.argv[1] == "quick": MaxFEs, nRuns, LAYOUTS = 3000, 3, 2
    nA = len(NAMES); rows, wrows, blocks, curves = [], [], [], {}
    for K in KS:
        for L in range(LAYOUTS):
            SCEN = make_scenario(K, 30, 2026 + L); t0 = time.time()
            with Pool() as pool:
                res = pool.map(run_job, [(n, r) for r in range(1, nRuns + 1) for n in NAMES])
            cap = np.zeros((nRuns, nA)); pos = np.zeros((nRuns, nA, 2 * K)); cs = np.zeros((nA, MaxFEs))
            for name, r, x, f, c in res:
                a = NAMES.index(name); cap[r - 1, a] = -f; pos[r - 1, a] = x; cs[a] += c
            blocks.append(cap); curves[(K, L)] = cs / nRuns
            for a, n in enumerate(NAMES):
                m = np.array([metrics(pos[r, a], SCEN) for r in range(nRuns)])
                rows.append(dict(K=K, Layout=L, Algorithm=n, Mean=cap[:, a].mean(), Std=cap[:, a].std(ddof=1), Best=cap[:, a].max(),
                                 Worst=cap[:, a].min(), Median=np.median(cap[:, a]), MinRate=m[:, 0].mean(), SumRate=m[:, 1].mean(), Jain=m[:, 2].mean()))
            p = np.ones(nA - 1); sg = np.zeros(nA - 1)
            for a in range(1, nA):
                d = cap[:, 0] - cap[:, a]; nz = np.abs(d) > 1e-9
                if nz.any():
                    p[a - 1] = wilcoxon(d[nz]).pvalue; rk = rankdata(np.abs(d[nz])); sg[a - 1] = np.sign(rk[d[nz] > 0].sum() - rk[d[nz] < 0].sum())
            padj = holm_adjust(p)
            for k in range(nA - 1):
                wrows.append(dict(K=K, Layout=L, Versus=NAMES[k + 1], p_raw=p[k], p_holm=padj[k],
                                  Result="=" if padj[k] >= 0.05 else ("+" if sg[k] > 0 else "-")))
            print(f"K={K} layout={L} [{time.time()-t0:.0f}s]  means: " + " ".join(f"{n}={cap[:,a].mean():.4f}" for a, n in enumerate(NAMES)), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "ext_results_summary.csv"), index=False)
            pd.DataFrame(wrows).to_csv(os.path.join(OUT, "ext_wilcoxon.csv"), index=False)

    allb = np.vstack(blocks); ranks = np.array([rankdata(-b) for b in allb]); avg = ranks.mean(0)
    chi, pf = friedmanchisquare(*[allb[:, a] for a in range(nA)])
    fr = pd.DataFrame({"Algorithm": NAMES, "AvgRank": avg}).sort_values("AvgRank"); fr.to_csv(os.path.join(OUT, "ext_friedman.csv"), index=False)
    W = pd.DataFrame(wrows); tab = W.groupby("Versus")["Result"].value_counts().unstack(fill_value=0)
    for c in "+=-":
        if c not in tab: tab[c] = 0
    tab = tab[["+", "=", "-"]].reindex(NAMES[1:]); tab.to_csv(os.path.join(OUT, "ext_win_tie_loss.csv"))
    # paired Wilcoxon across configs (config mean scores)
    S = pd.DataFrame(rows); cm = S.pivot_table(index=["K", "Layout"], columns="Algorithm", values="Mean")[NAMES]
    cp = []
    for a in NAMES[1:]:
        d = (cm["ND-WCA"] - cm[a]).values
        cp.append(dict(Versus=a, nConfigs=len(d), ND_WCA_better=int((d > 0).sum()), p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
    cp = pd.DataFrame(cp); cp["p_holm"] = holm_adjust(cp["p"].values); cp.to_csv(os.path.join(OUT, "ext_config_level_wilcoxon.csv"), index=False)
    print(f"\nFriedman chi2={chi:.2f}, p={pf:.3g}\n{fr.to_string(index=False)}\n\nWin/tie/loss of ND-WCA (per config, Holm):\n{tab}\n\nConfig-level paired Wilcoxon:\n{cp.to_string(index=False)}")

    x = np.unique(np.round(np.logspace(0, np.log10(MaxFEs), 300)).astype(int))
    mc = np.mean(list(curves.values()), axis=0)
    plt.figure(figsize=(7.5, 5))
    for a, n in enumerate(NAMES): plt.plot(x, -mc[a, x - 1], label=n, lw=1.4, ls="--" if n == "RandomSearch" else "-")
    plt.xscale("log"); plt.grid(alpha=.3); plt.legend(fontsize=8); plt.xlabel("Function evaluations"); plt.ylabel("Mean score (avg over layouts)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "ext_convergence.png"), dpi=170); plt.close()
    plt.figure(figsize=(8, 4.5)); plt.boxplot([ranks[:, a] for a in range(nA)], tick_labels=NAMES); plt.xticks(rotation=40)
    plt.ylabel("Rank per block (1 = best)"); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(OUT, "ext_rank_boxplot.png"), dpi=170)
