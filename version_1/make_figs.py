import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import relay_multi as rm
from relay_all import ND_WCA
# --- schedule figure
p = np.linspace(0, 1, 500); T = 1000; dinit, dmin = 1e-3, 1e-12
std = dinit * (1 - 1 / T) ** (p * T)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for a, b, st in [(2, 1.5, "-"), (2, 1.0, "--"), (1, 1, ":"), (3, 1.5, "-.")]:
    ax.plot(p, dmin + (dinit - dmin) * (1 - p ** a) ** b, st, lw=1.8, label=f"ND-WCA  α={a}, β={b}")
ax.plot(p, std, "k-", lw=1.8, label="WCA (geometric)")
ax.set_xlabel("Budget fraction p = FEs / MaxFEs"); ax.set_ylabel("Evaporation threshold d_max (m)")
ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("fig_schedule.png", dpi=200); plt.close()
# --- map of one ND-WCA solution, K=6, layout 0
K = 6; s = rm.make_scenario(K, 30, 2029); dim = 2 * K
best = None
for r in range(1, 2):
    x, f, _ = ND_WCA(lambda z: rm.objective(z, s), [0] * dim, [1000] * dim, dim, 30000, 30, np.random.default_rng(r))
    if best is None or f < best[1]: best = (x, f)
x = best[0]; rel = x.reshape(K, 2); R, asg = rm.rates(x, s); mn, sm, j = rm.metrics(x, s)
print("score", -best[1], "minR", mn, "sum", sm, "jain", j)
fig, ax = plt.subplots(figsize=(6.4, 6.2))
for i, u in enumerate(s["users"]):
    t = s["bs"] if asg[i] == 0 else rel[asg[i] - 1]
    ax.plot([u[0], t[0]], [u[1], t[1]], "--", color=".7", lw=.8, zorder=1)
ax.scatter(*s["users"].T, s=40, c="#3380e6", edgecolor="k", zorder=3, label="Users (30, clustered)")
ax.scatter(*s["bs"], marker="^", s=170, c="r", edgecolor="k", zorder=4, label="Base station")
ax.scatter(*rel.T, marker="s", s=110, c="g", edgecolor="k", zorder=4, label="Relays (ND-WCA, K=6)")
cu = int(np.argmin(R)); ax.scatter(*s["users"][cu], s=230, facecolors="none", edgecolors="m", lw=2, zorder=5, label="Worst-served user")
for k, r_ in enumerate(rel, 1): ax.text(r_[0] + 12, r_[1] + 12, f"R{k}", fontsize=9, weight="bold")
ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(loc="upper right", fontsize=8, framealpha=.9); fig.tight_layout(); fig.savefig("fig_map.png", dpi=200); plt.close()
