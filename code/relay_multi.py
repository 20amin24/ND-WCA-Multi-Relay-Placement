"""Multi-relay, two-hop (decode-and-forward, half-duplex) relay placement benchmark.
K relays -> dim = 2K.  Compares ND-WCA, WCA, PSO, GWO, WOA, HHO (+ random search reference).
Run: python relay_multi.py [quick]
"""
import os, sys, math, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relay_all import ND_WCA, WCA, PSO, GWO, WOA, Tracker, holm_adjust
from hho_relay import HHO

OUT = os.path.dirname(os.path.abspath(__file__))
AREA = 1000.0


# ------------------------------------------------------------------ scenario
def make_scenario(K, N=30, seed=2026):
    rs = np.random.RandomState(seed)
    ncl = 4
    centers = 150 + 700 * rs.rand(ncl, 2)
    lab = np.arange(N) % ncl
    users = np.clip(centers[lab] + 60 * rs.randn(N, 2), 0, AREA)      # clustered users
    def field(M=8):                                                    # smooth spatial shadowing field
        lam = rs.uniform(100, 300, M); th = rs.uniform(0, 2 * np.pi, M); ph = rs.uniform(0, 2 * np.pi, M)
        k = 2 * np.pi / lam
        return np.stack([k * np.cos(th), k * np.sin(th)], 1), ph
    return dict(K=K, users=users, bs=np.array([100.0, 150.0]),         # off-centre BS
                B=10e6, Pbs_dBm=40.0, Pr_dBm=33.0, noise=-174 + 10 * math.log10(10e6),   # relay power 2 W
                sig_acc=6.0, sig_bh=4.0, f_acc=field(), f_bh=field(), f_bs=6.0 * rs.randn(N),
                dmin_rr=60.0, dmin_rb=40.0, Rn=100.0, w=(0.6, 0.2, 0.2))


def shadow(f, pts, sigma):
    kv, ph = f
    return sigma * math.sqrt(2.0 / len(ph)) * np.cos(pts @ kv.T + ph).sum(-1)


def pathloss(d, scale):
    d = np.maximum(d, 1.0)
    pl = np.exp(-d / scale) + np.minimum(18.0 / d, 1.0) * (1 - np.exp(-d / scale))   # LoS probability
    los = 30 + 20 * np.log10(d); nlos = 30 + 35 * np.log10(d)                          # n=2.0 / 3.5
    return pl * los + (1 - pl) * nlos


def rates(x, s):
    """Per-user rate (Mbps) under greedy association; returns R, assignment."""
    K = s["K"]; U = s["users"]; R_ = np.asarray(x, float).reshape(K, 2)
    B = s["B"]; cap = lambda snr_db: B * np.log2(1 + 10 ** (snr_db / 10)) / 1e6
    d_bs = np.linalg.norm(U - s["bs"], axis=1)
    Rd = cap(s["Pbs_dBm"] - pathloss(d_bs, 36.0) - s["f_bs"] - s["noise"])               # direct BS->user
    d_bh = np.linalg.norm(R_ - s["bs"], axis=1)
    Rbh = cap(s["Pbs_dBm"] - pathloss(d_bh, 72.0) - shadow(s["f_bh"], R_, s["sig_bh"]) - s["noise"])   # BS->relay (elevated)
    dku = np.linalg.norm(U[:, None, :] - R_[None, :, :], axis=2)                          # N x K
    mid = 0.5 * (U[:, None, :] + R_[None, :, :])
    Rku = cap(s["Pr_dBm"] - pathloss(dku, 36.0) - shadow(s["f_acc"], mid, s["sig_acc"]) - s["noise"])  # relay->user
    nom = 0.5 * np.minimum(Rbh[None, :], Rku)                                            # half-duplex DF
    allr = np.concatenate([Rd[:, None], nom], axis=1)
    a = np.argmax(allr, axis=1)                                                           # 0 = direct
    nk = np.bincount(a, minlength=K + 1)[1:]
    R = Rd.copy()
    idx = np.where(a > 0)[0]
    if idx.size:
        k = a[idx] - 1
        R[idx] = 0.5 * np.minimum(Rbh[k] / nk[k], Rku[idx, k])                            # backhaul shared among served users
    return R, a


def violation(x, s):
    K = s["K"]; R_ = np.asarray(x, float).reshape(K, 2); v = 0.0
    if K > 1:
        dd = np.linalg.norm(R_[:, None] - R_[None], axis=2)[np.triu_indices(K, 1)]
        v += np.sum(np.maximum(0, s["dmin_rr"] - dd))
    v += np.sum(np.maximum(0, s["dmin_rb"] - np.linalg.norm(R_ - s["bs"], axis=1)))
    return v


def metrics(x, s):
    R, _ = rates(x, s)
    jain = R.sum() ** 2 / (len(R) * (R ** 2).sum())
    return R.min(), R.sum(), jain


def objective(x, s):
    """f = -(0.6*minR/Rn + 0.2*meanR/Rn + 0.2*Jain)  (+ infeasibility penalty). Minimise."""
    v = violation(x, s)
    if v > 0:
        return 1.0 + v / 100.0
    R, _ = rates(x, s)
    jain = R.sum() ** 2 / (len(R) * (R ** 2).sum())
    w = s["w"]
    return -(w[0] * R.min() / s["Rn"] + w[1] * R.mean() / s["Rn"] + w[2] * jain)


# ------------------------------------------------------------ random search
def RandomSearch(fobj, lb, ub, dim, MaxFEs, Npop, rng):
    lb = np.asarray(lb, float); ub = np.asarray(ub, float); T = Tracker(fobj, lb, MaxFEs)
    for _ in range(MaxFEs): T(lb + rng.random(dim) * (ub - lb))
    return T.bx, T.bsf, T.curve


NAMES = ["ND-WCA", "WCA", "PSO", "GWO", "WOA", "HHO", "RandomSearch"]
ALGS = {"ND-WCA": lambda *a: ND_WCA(*a, 2.0, 1.5), "WCA": WCA, "PSO": PSO, "GWO": GWO, "WOA": WOA,
        "HHO": HHO, "RandomSearch": RandomSearch}
MaxFEs, Npop, nRuns = 30000, 30, 30
SCEN = None


def run_job(job):
    name, r = job
    s = SCEN; dim = 2 * s["K"]
    rng = np.random.default_rng(r)                         # paired seed across algorithms
    x, f, c = ALGS[name](lambda z: objective(z, s), [0] * dim, [AREA] * dim, dim, MaxFEs, Npop, rng)
    return name, r, x, f, c


if __name__ == "__main__":
    import pandas as pd
    from scipy.stats import wilcoxon, friedmanchisquare, rankdata
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        MaxFEs, nRuns = 3000, 4
    Ks = [3, 4, 5, 6]; nA = len(NAMES)
    allcap = {}; allcurve = {}; allpos = {}; rows = []; wrows = []; mrows = []
    for K in Ks:
        SCEN = make_scenario(K); t0 = time.time()
        with Pool() as pool:
            res = pool.map(run_job, [(n, r) for r in range(1, nRuns + 1) for n in NAMES])
        cap = np.zeros((nRuns, nA)); pos = np.zeros((nRuns, nA, 2 * K)); cs = np.zeros((nA, MaxFEs))
        for name, r, x, f, c in res:
            a = NAMES.index(name); cap[r - 1, a] = -f; pos[r - 1, a] = x; cs[a] += c
        allcap[K] = cap; allcurve[K] = cs / nRuns; allpos[K] = pos
        print(f"\n=== K={K} (dim={2*K})  [{time.time()-t0:.0f}s] ===")
        for a, n in enumerate(NAMES):
            m = np.array([metrics(pos[r, a], SCEN) for r in range(nRuns)])
            rows.append(dict(K=K, dim=2 * K, Algorithm=n, Mean=cap[:, a].mean(), Std=cap[:, a].std(ddof=1),
                             Best=cap[:, a].max(), Worst=cap[:, a].min(), Median=np.median(cap[:, a])))
            mrows.append(dict(K=K, Algorithm=n, MinRate_Mbps=m[:, 0].mean(), SumRate_Mbps=m[:, 1].mean(), Jain=m[:, 2].mean()))
        p = np.ones(nA - 1); sg = np.zeros(nA - 1)
        for a in range(1, nA):
            d = cap[:, 0] - cap[:, a]; nz = np.abs(d) > 1e-9
            if nz.any():
                p[a - 1] = wilcoxon(cap[:, 0][nz], cap[:, a][nz]).pvalue if nz.sum() > 0 else 1.0
                rk = rankdata(np.abs(d[nz])); sg[a - 1] = np.sign(rk[d[nz] > 0].sum() - rk[d[nz] < 0].sum())
        padj = holm_adjust(p)
        for k in range(nA - 1):
            sym = "=" if padj[k] >= 0.05 else ("+" if sg[k] > 0 else "-")
            wrows.append(dict(K=K, Versus=NAMES[k + 1], p_raw=p[k], p_holm=padj[k], Result=sym))
        print(pd.DataFrame(rows[-nA:]).to_string(index=False))
        print(pd.DataFrame(wrows[-(nA - 1):]).to_string(index=False))

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "multi_results_summary.csv"), index=False)
    pd.DataFrame(mrows).to_csv(os.path.join(OUT, "multi_metrics.csv"), index=False)
    pd.DataFrame(wrows).to_csv(os.path.join(OUT, "multi_wilcoxon.csv"), index=False)
    pd.DataFrame({f"K{K}_{n}": allcap[K][:, a] for K in Ks for a, n in enumerate(NAMES)}).to_csv(
        os.path.join(OUT, "multi_results_runs.csv"), index=False)

    # Friedman over all (K, run) blocks (higher score = better rank 1)
    blocks = np.vstack([allcap[K] for K in Ks])
    ranks = np.array([rankdata(-b) for b in blocks]); avg = ranks.mean(0)
    chi, pf = friedmanchisquare(*[blocks[:, a] for a in range(nA)])
    fr = pd.DataFrame({"Algorithm": NAMES, "AvgRank": avg}).sort_values("AvgRank")
    fr.to_csv(os.path.join(OUT, "multi_friedman.csv"), index=False)
    print(f"\nFriedman chi2={chi:.2f}, p={pf:.3g}"); print(fr.to_string(index=False))

    # figures
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    x = np.unique(np.round(np.logspace(0, np.log10(MaxFEs), 300)).astype(int))
    for axx, K in zip(ax.ravel(), Ks):
        for a, n in enumerate(NAMES):
            axx.plot(x, -allcurve[K][a, x - 1], label=n, lw=1.4, ls="--" if n == "RandomSearch" else "-")
        axx.set_xscale("log"); axx.set_title(f"K={K} relays"); axx.grid(alpha=.3)
        axx.set_xlabel("Function evaluations"); axx.set_ylabel("Mean score")
    ax[0, 0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, "multi_convergence.png"), dpi=170); plt.close()

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for axx, K in zip(ax.ravel(), Ks):
        axx.boxplot([allcap[K][:, a] for a in range(nA)], tick_labels=NAMES); axx.set_title(f"K={K}")
        axx.tick_params(axis="x", rotation=40); axx.set_ylabel("Score (higher=better)"); axx.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "multi_boxplot.png"), dpi=170); plt.close()

    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    for axx, K in zip(ax.ravel(), Ks):
        s = make_scenario(K); ib = int(np.argmax(allcap[K][:, 0])); rel = allpos[K][ib, 0].reshape(K, 2)
        _, asg = rates(allpos[K][ib, 0], s)
        for i, u in enumerate(s["users"]):
            t = s["bs"] if asg[i] == 0 else rel[asg[i] - 1]
            axx.plot([u[0], t[0]], [u[1], t[1]], "--", color=".75", lw=.7)
        axx.plot(*s["users"].T, "o", ms=5, mfc="#3380e6", mec="k"); axx.plot(*s["bs"], "^", ms=12, mfc="r", mec="k")
        axx.plot(*rel.T, "s", ms=10, mfc="g", mec="k"); axx.set_xlim(0, AREA); axx.set_ylim(0, AREA); axx.set_aspect("equal")
        axx.set_title(f"ND-WCA best placement, K={K}")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "multi_relay_map.png"), dpi=170); plt.close()
