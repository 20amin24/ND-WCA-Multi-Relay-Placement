"""Revised multi-relay study (v2).

Changes with respect to the first version of the study
  * relay transmit power 33 -> 40 dBm and BS power 40 -> 37 dBm (more users are served by relays);
  * d_init of the evaporation condition is a parameter (fraction of the 1000 m box) and it is
    tuned on SEPARATE tuning layouts (seeds 9001+), never on the test layouts (seeds 2026+);
  * 20 test scenarios (K in {4,6} x 10 layouts) instead of 12;
  * every result is appended to a JSONL file, so the study can be stopped and resumed.

Usage
  python relay_v2.py tune  [budget_seconds]   # d_init sensitivity on tuning layouts
  python relay_v2.py main  [budget_seconds]   # main study on the 20 test scenarios
  python relay_v2.py report                   # tables, tests, figures from the JSONL files
(Each call runs pending jobs until the time budget is used and can be repeated.)
"""
import os, sys, time, json, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relay_multi as rm
from relay_multi import make_scenario, objective, metrics, RandomSearch, AREA
from relay_multi2 import DE, CMAES
from relay_all import ND_WCA, WCA, PSO, GWO, WOA, holm_adjust
from hho_relay import HHO

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v2")
os.makedirs(OUT, exist_ok=True)

PR_DBM, PBS_DBM = 40.0, 37.0
MaxFEs, Npop = 10000, 30
N_RUNS_TUNE, N_RUNS_MAIN = 8, 10
TUNE_DINITS = [1e-3, 10.0, 50.0, 150.0]          # 0.0001 %, 1 %, 5 %, 15 % of the box width
TUNE_SCEN = [(4, 9001), (4, 9002), (6, 9003), (6, 9004)]
TEST_SCEN = [(K, 2026 + L) for K in (4, 6) for L in range(10)]


def scen(K, seed):
    s = make_scenario(K, 30, seed); s["Pr_dBm"] = PR_DBM; s["Pbs_dBm"] = PBS_DBM
    return s


def tune_algs():
    A = {}
    for d in TUNE_DINITS:
        A[f"ND-WCA|{d:g}"] = (lambda d: lambda *a: ND_WCA(*a, 2.0, 1.5, d))(d)
        A[f"WCA|{d:g}"] = (lambda d: lambda *a: WCA(*a, d))(d)
    return A


def main_algs(dstar):
    return {"ND-WCA": lambda *a: ND_WCA(*a, 2.0, 1.5, dstar),
            "WCA": lambda *a: WCA(*a, dstar),
            "ND-WCA(d0=1e-3)": lambda *a: ND_WCA(*a, 2.0, 1.5, 1e-3),
            "WCA(d0=1e-3)": lambda *a: WCA(*a, 1e-3),
            "PSO": PSO, "GWO": GWO, "WOA": WOA, "HHO": HHO, "DE": DE, "CMA-ES": CMAES,
            "RandomSearch": RandomSearch}


def run_pending(stage, algs, scens, nruns, budget):
    path = os.path.join(OUT, f"{stage}_runs.jsonl")
    done = set()
    if os.path.exists(path):
        for ln in open(path):
            r = json.loads(ln); done.add((r["K"], r["seed"], r["alg"], r["run"]))
    jobs = [(K, sd, a, r) for (K, sd) in scens for r in range(1, nruns + 1) for a in algs
            if (K, sd, a, r) not in done]
    print(f"[{stage}] pending {len(jobs)} of {len(done) + len(jobs)}", flush=True)
    t0 = time.time(); cache = {}
    with open(path, "a") as fh:
        for (K, sd, a, r) in jobs:
            if time.time() - t0 > budget: break
            s = cache.setdefault((K, sd), scen(K, sd)); dim = 2 * K
            rng = np.random.default_rng(r)                        # paired seed across algorithms
            x, f, c = algs[a](lambda z: objective(z, s), [0] * dim, [AREA] * dim, dim, MaxFEs, Npop, rng)
            R, asg = rm.rates(x, s)
            m = metrics(x, s)
            fh.write(json.dumps(dict(K=K, seed=sd, alg=a, run=r, score=-float(f), minR=float(m[0]), sumR=float(m[1]),
                                     jain=float(m[2]), served=int((asg > 0).sum()),
                                     curve=[float(-c[i]) for i in CURVE_IDX])) + "\n"); fh.flush()
    left = len(jobs) - sum(1 for _ in [0])  # placeholder, recomputed below
    n_done = sum(1 for _ in open(path))
    total = len(scens) * nruns * len(algs)
    print(f"[{stage}] finished {n_done}/{total}  ({time.time()-t0:.0f}s)", flush=True)


CURVE_IDX = np.unique(np.round(np.logspace(0, np.log10(MaxFEs), 60)).astype(int)) - 1

if __name__ == "__main__":
    cmd = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 270
    if cmd == "tune":
        run_pending("tune", tune_algs(), TUNE_SCEN, N_RUNS_TUNE, budget)
    elif cmd == "main":
        dstar = float(open(os.path.join(OUT, "dstar.txt")).read())
        run_pending("main", main_algs(dstar), TEST_SCEN, N_RUNS_MAIN, budget)
