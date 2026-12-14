import os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v2", "figs"); os.makedirs(OUT, exist_ok=True)
def box(ax, x, y, w, h, title, sub="", hi=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc="#e4eefa" if hi else "white", ec="#2b7be4" if hi else "#b9b6a8", lw=1.6 if hi else 1))
    ax.text(x + .02, y + h - .035, title, fontsize=8.5, weight="bold", va="top")
    if sub: ax.text(x + .02, y + h - .085, sub, fontsize=7.2, va="top", color="#333")
def arrow(ax, x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#999", lw=1))
# ---- Fig 4 pipeline
fig, ax = plt.subplots(figsize=(7, 5.6)); ax.set_xlim(-.03, 1.03); ax.set_ylim(-.03, 1.06); ax.axis("off")
ax.text(.0, 1.05, "Every optimizer sees the same scenarios, seeds and objective", fontsize=10, weight="bold", va="top")
box(ax, .0, .78, .48, .16, "20 test scenarios", "K = 4 and 6 relays, 30 clustered users\nten layouts per K (seeds 2026 to 2035)")
box(ax, .52, .78, .48, .16, "10 paired runs per scenario", "run r uses seed r for every algorithm\n10,000 function evaluations per run")
box(ax, .0, .56, .48, .16, "Objective S(x)", "channel, two-hop rates, composite score\nrelay 40 dBm, BS 37 dBm")
box(ax, .52, .56, .48, .16, "11 optimizers", "ND-WCA, WCA (d_init = 10 m and 1e-3 m),\nPSO, GWO, WOA, HHO, DE, CMA-ES, Random")
box(ax, .0, .36, 1, .13, "Per scenario", "mean, std; paired Wilcoxon of ND-WCA against each method, Holm over ten comparisons")
box(ax, .0, .17, 1, .13, "Across scenarios", "Friedman ranks over 200 blocks; paired Wilcoxon on the 20 scenario means, Holm over ten comparisons")
box(ax, .0, .0, 1, .11, "Outputs", "Tables 1 to 4, Figures 5 and 6", hi=True)
for x in (.24, .76): arrow(ax, x, .78, x, .72); arrow(ax, x, .56, x, .49)
arrow(ax, .5, .36, .5, .30); arrow(ax, .5, .17, .5, .11)
fig.savefig(f"{OUT}/fig4_pipeline.png", dpi=200, bbox_inches="tight"); plt.close()
# ---- Fig 1 loop
fig, ax = plt.subplots(figsize=(7.4, 6.4)); ax.set_xlim(0, 1.25); ax.set_ylim(-0.03, 1.05); ax.axis("off")
ax.text(0, 1.04, "Only step 5 of the water-cycle loop differs between WCA and ND-WCA", fontsize=10, weight="bold", va="top")
steps = ["1. Initialise 30 positions and evaluate them", "2. Rank; assign streams to the sea and rivers", "3. Move streams and rivers, clip, evaluate",
         "4. Swap with the leader when a stream is better", "5. Compute d_max(p) from the schedule", "6. Evaporate: gap below d_max, or chance PR", "7. Rain: re-sample the evaporated streams"]
ys = [.92 - i * .125 for i in range(7)]
for i, (t, y) in enumerate(zip(steps, ys)):
    box(ax, .1, y - .045, .62, .075, "", hi=(i == 4)); ax.text(.41, y - .008, t, fontsize=8.5, ha="center", va="center", weight="bold" if i == 4 else "normal")
    if i < 6: arrow(ax, .41, y - .045, .41, ys[i + 1] + .03)
box(ax, .8, ys[4] - .2, .44, .26, "Only step 5 differs from WCA", "WCA: geometric threshold\nND-WCA: (1 - p^α)^β schedule\nα = 2, β = 1.5; d_init is a parameter\n(1e-3 m or 10 m here)", hi=True)
ax.annotate("", (.72, ys[4] - .008), (.8, ys[4] - .008), arrowprops=dict(arrowstyle="-", ls="--", color="#2b7be4"))
box(ax, .1, .0, .62, .07, ""); ax.text(.41, .035, "Budget left? yes: back to step 2;  no: return the sea", fontsize=8.5, ha="center", va="center")
arrow(ax, .41, ys[6] - .045, .41, .072)
ax.plot([.1, .03, .03], [.035, .035, ys[1] + .0], color="#999", lw=1); arrow(ax, .03, ys[1], .1, ys[1])
fig.savefig(f"{OUT}/fig1_loop.png", dpi=200, bbox_inches="tight"); plt.close()
