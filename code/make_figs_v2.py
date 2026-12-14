"""Tables (JSON) and figures for the revised study. Run after relay_v2.py tune/main."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
import relay_multi as rm, relay_v2 as v
from relay_all import ND_WCA, holm_adjust
OUT = v.OUT; FIG = os.path.join(OUT, "figs"); os.makedirs(FIG, exist_ok=True)
rows = [json.loads(l) for l in open(f"{OUT}/main_runs.jsonl")]; df = pd.DataFrame(rows); curves = np.array(df.pop("curve").tolist())
algs = list(dict.fromkeys(df.alg)); order_cols = algs
T = {}
sc = df.groupby(["K", "seed", "alg"]).score.mean().unstack("alg")[algs]
# block-level ranks
piv = df.pivot_table(index=["K", "seed", "run"], columns="alg", values="score")[algs]
rk = piv.rank(axis=1, ascending=False)
fr = friedmanchisquare(*[piv[a].values for a in algs]); T["friedman_blocks"] = [float(fr.statistic), float(fr.pvalue), len(piv), len(algs) - 1]
frs = friedmanchisquare(*[sc[a].values for a in algs]); T["friedman_scen"] = [float(frs.statistic), float(frs.pvalue)]
t1 = pd.DataFrame({"S4": sc.loc[4].mean(), "S6": sc.loc[6].mean(), "S": sc.mean(),
    "minR": df.groupby("alg").minR.mean(), "sumR": df.groupby("alg").sumR.mean(), "jain": df.groupby("alg").jain.mean(),
    "served": df.groupby("alg").served.mean(), "rank": rk.mean(), "sd": df.groupby(["K","seed","alg"]).score.std().groupby("alg").mean()}).loc[algs]
T["table1"] = t1.sort_values("rank").reset_index().to_dict("records")
T["served_by_K"] = df.groupby("K").served.agg(["mean", "min", "max"]).reset_index().to_dict("records")
# table 2: ND-WCA vs others
others = [a for a in algs if a != "ND-WCA"]; t2 = []
pr = {}
for (K, sd), g in df.groupby(["K", "seed"]):
    x = g[g.alg == "ND-WCA"].sort_values("run").score.values; ps = []
    for o in others:
        y = g[g.alg == o].sort_values("run").score.values; d = x - y
        ps.append(wilcoxon(x, y).pvalue if (d != 0).any() else 1.0)
    ph = holm_adjust(np.array(ps))
    for o, p_, h_, in zip(others, ps, ph):
        d = x.mean() - g[g.alg == o].sort_values("run").score.values.mean()
        pr.setdefault(o, []).append(("W" if (h_ < .05 and d > 0) else "L" if (h_ < .05 and d < 0) else "T"))
ps_s = np.array([wilcoxon(sc["ND-WCA"], sc[o]).pvalue if (sc["ND-WCA"] != sc[o]).any() else 1.0 for o in others]); ph_s = holm_adjust(ps_s)
for o, p_, h_ in zip(others, ps_s, ph_s):
    gain = 100 * (sc["ND-WCA"] - sc[o]) / sc["ND-WCA"]
    c = pr[o]; t2.append(dict(other=o, gain=gain.mean(), lo=gain.min(), hi=gain.max(), W=c.count("W"), T=c.count("T"), L=c.count("L"),
        higher=int((sc["ND-WCA"] > sc[o]).sum()), p_raw=p_, p_holm=h_))
T["table2"] = t2
# tuning
tr = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/tune_runs.jsonl")]).drop(columns="curve")
tr[["alg", "d"]] = tr.alg.str.split("|", expand=True); tr["d"] = tr.d.astype(float)
tm = tr.groupby(["K", "seed", "alg", "d"]).score.mean().reset_index()
t3 = []
for d in sorted(tr.d.unique()):
    a = tm[(tm.alg == "ND-WCA") & (tm.d == d)].sort_values(["K", "seed"]).score.values; b = tm[(tm.alg == "WCA") & (tm.d == d)].sort_values(["K", "seed"]).score.values
    t3.append(dict(d=d, nd=a.mean(), wca=b.mean(), diff=(a - b).mean(), wins=int((a > b).sum()), n=len(a)))
T["table3"] = t3
T["activation"] = pd.read_csv(f"{OUT}/activation_diag.csv").to_dict("records")
json.dump(T, open(f"{OUT}/tables_v2.json", "w"), indent=1, default=float)
print(json.dumps(T["table1"], default=float)[:1500]); print(T["friedman_blocks"], T["friedman_scen"]); print(T["served_by_K"])
for r in t2: print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})
print(t3)
# ---------------- figures
names = {"ND-WCA": "ND-WCA (d0=10 m)", "WCA": "WCA (d0=10 m)", "ND-WCA(d0=1e-3)": "ND-WCA (d0=1e-3)", "WCA(d0=1e-3)": "WCA (d0=1e-3)"}
mc = pd.DataFrame(curves).groupby(df.alg.values).mean()
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for a in t1.sort_values("rank").index:
    ax.plot(v.CURVE_IDX + 1, mc.loc[a].values, lw=1.6, label=names.get(a, a), ls="-" if t1.loc[a, "rank"] < 6 else "--")
ax.set_xscale("log"); ax.set_xlabel("Function evaluations"); ax.set_ylabel("Mean best score S"); ax.set_ylim(0.38, None); ax.grid(alpha=.3); ax.legend(fontsize=6.5, ncol=2); fig.tight_layout(); fig.savefig(f"{FIG}/fig5_convergence.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(6.6, 3.8)); o = list(t1.sort_values("rank").index)
ax.boxplot([rk[a].values for a in o], tick_labels=[names.get(a, a).replace(" (", "\n(") for a in o], showfliers=False); ax.set_ylabel("Rank per block (1 = best)"); plt.setp(ax.get_xticklabels(), rotation=60, fontsize=6.5); ax.grid(alpha=.3, axis="y"); fig.tight_layout(); fig.savefig(f"{FIG}/fig6_rank_boxplot.png", dpi=200); plt.close()
# schedule
p = np.linspace(0, 1, 500); Tt = v.MaxFEs / 30; dmin = 1e-12
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for di, col in [(1e-3, "C0"), (10.0, "C3")]:
    ax.plot(p, dmin + (di - dmin) * (1 - p ** 2) ** 1.5, "-", color=col, lw=1.8, label=f"ND-WCA, d_init = {di:g} m")
    ax.plot(p, di * (1 - 1 / Tt) ** (p * Tt), "--", color=col, lw=1.8, label=f"WCA, d_init = {di:g} m")
ax.set_yscale("symlog", linthresh=1e-3); ax.set_xlabel("Budget fraction p = FEs / MaxFEs"); ax.set_ylabel("Evaporation threshold d_max (m)"); ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{FIG}/fig2_schedule.png", dpi=200); plt.close()
# map
K = 6; s = v.scen(K, 2028); dim = 2 * K
x, f, _ = ND_WCA(lambda z: rm.objective(z, s), [0] * dim, [1000] * dim, dim, v.MaxFEs, 30, np.random.default_rng(1), 2.0, 1.5, 10.0)
rel = x.reshape(K, 2); R, asg = rm.rates(x, s); print("map score", -f, "served", int((asg > 0).sum()), "per relay", [int((asg == k).sum()) for k in range(1, K + 1)])
fig, ax = plt.subplots(figsize=(6.4, 6.2))
for i, u in enumerate(s["users"]):
    t = s["bs"] if asg[i] == 0 else rel[asg[i] - 1]; ax.plot([u[0], t[0]], [u[1], t[1]], "--" if asg[i] == 0 else "-", color=".75" if asg[i] == 0 else "g", lw=.8 if asg[i] == 0 else 1.6, zorder=1)
ax.scatter(*s["users"].T, s=40, c="#3380e6", edgecolor="k", zorder=3, label="Users (30, clustered)")
ax.scatter(*s["bs"], marker="^", s=170, c="r", edgecolor="k", zorder=4, label="Base station")
ax.scatter(*rel.T, marker="s", s=110, c="g", edgecolor="k", zorder=4, label="Relays (ND-WCA, K=6)")
cu = int(np.argmin(R)); ax.scatter(*s["users"][cu], s=230, facecolors="none", edgecolors="m", lw=2, zorder=5, label="Worst-served user")
for k, r_ in enumerate(rel, 1): ax.text(r_[0] + 12, r_[1] + 12, f"R{k}", fontsize=9, weight="bold")
ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper right", fontsize=8, framealpha=.9); fig.tight_layout(); fig.savefig(f"{FIG}/fig3_map.png", dpi=200); plt.close()
json.dump(dict(map_score=float(-f), map_served=int((asg > 0).sum()), per_relay=[int((asg == k).sum()) for k in range(1, K + 1)]), open(f"{OUT}/map_info.json", "w"))
