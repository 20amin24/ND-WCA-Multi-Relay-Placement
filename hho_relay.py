"""Python port of HHO.m + relay_objective.m + relay_scenario.m (relay_case_study).
Run:  python hho_relay.py
"""
import math
import numpy as np


# ---------------------------------------------------------------- scenario
def relay_scenario(seed=2026):
    # MATLAB: rng(seed); rand(15,2) fills column-major -> reshape with order='F'
    rs = np.random.RandomState(seed)
    users = 1000 * rs.rand(30).reshape((15, 2), order="F")
    return dict(users=users, bs=np.array([500.0, 500.0]), area=1000.0, B=10e6,
                PtW=10.0, G=1.0, N0dBmHz=-174.0, d0=1.0, PL0=30.0, n=3.0)


# --------------------------------------------------------------- objective
def relay_objective(x, scen):
    """f = -min_i R_i (Mbps)  -> minimisation of max-min capacity."""
    x = np.asarray(x, dtype=float).ravel()
    A = scen["area"]
    if np.any(x < 0) or np.any(x > A):
        return 1e3 + np.sum(np.maximum(0, -x) + np.maximum(0, x - A))
    PtdBm = 10 * math.log10(scen["PtW"] * 1e3)
    noise = scen["N0dBmHz"] + 10 * math.log10(scen["B"])

    def snr(d):
        pl = scen["PL0"] + 10 * scen["n"] * np.log10(np.maximum(d, scen["d0"]) / scen["d0"])
        return 10.0 ** ((PtdBm + 10 * math.log10(scen["G"]) - pl - noise) / 10)

    dBS = np.sqrt(np.sum((scen["users"] - scen["bs"]) ** 2, axis=1))
    dR = np.sqrt(np.sum((scen["users"] - x) ** 2, axis=1))
    R = scen["B"] * np.log2(1 + np.maximum(snr(dBS), snr(dR))) / 1e6
    return -np.min(R)


# --------------------------------------------------------------------- HHO
def HHO(fobj, lb, ub, dim, MaxFEs, Npop, rng):
    lb = np.asarray(lb, float).ravel(); ub = np.asarray(ub, float).ravel()
    st = {"FEs": 0, "bsf": np.inf, "bx": lb.copy()}
    curve = np.full(MaxFEs, np.nan)

    def ev(x):
        f = fobj(x); st["FEs"] += 1
        if f < st["bsf"]:
            st["bsf"] = f; st["bx"] = np.array(x, float)
        curve[st["FEs"] - 1] = st["bsf"]
        return f

    X = lb + rng.random((Npop, dim)) * (ub - lb)
    cost = np.zeros(Npop)
    for i in range(Npop):
        cost[i] = ev(X[i])
    bl = 1.5
    sg = (math.gamma(1 + bl) * math.sin(math.pi * bl / 2) /
          (math.gamma((1 + bl) / 2) * bl * 2 ** ((bl - 1) / 2))) ** (1 / bl)

    while st["FEs"] < MaxFEs:
        Xr = st["bx"].copy()
        for i in range(Npop):
            if st["FEs"] >= MaxFEs:
                break
            E0 = 2 * rng.random() - 1
            E = 2 * E0 * (1 - st["FEs"] / MaxFEs)
            J = 2 * (1 - rng.random())
            dive = False
            if abs(E) >= 1:
                if rng.random() < 0.5:
                    Xq = X[rng.integers(Npop)]
                    Xn = Xq - rng.random() * np.abs(Xq - 2 * rng.random() * X[i])
                else:
                    Xn = (Xr - X.mean(axis=0)) - rng.random() * (lb + rng.random(dim) * (ub - lb))
            else:
                r = rng.random()
                if r >= 0.5 and abs(E) >= 0.5:
                    Xn = (Xr - X[i]) - E * np.abs(J * Xr - X[i])
                elif r >= 0.5:
                    Xn = Xr - E * np.abs(Xr - X[i])
                else:
                    dive = True
                    if abs(E) >= 0.5:
                        Y = Xr - E * np.abs(J * Xr - X[i])
                    else:
                        Y = Xr - E * np.abs(J * Xr - X.mean(axis=0))
                    Z = Y + rng.random(dim) * (rng.standard_normal(dim) * sg /
                                               np.abs(rng.standard_normal(dim)) ** (1 / bl))
                    Y = np.clip(Y, lb, ub); Z = np.clip(Z, lb, ub)
                    if st["FEs"] >= MaxFEs:
                        break
                    fY = ev(Y)
                    if fY < cost[i]:
                        X[i] = Y; cost[i] = fY
                    else:
                        if st["FEs"] >= MaxFEs:
                            break
                        fZ = ev(Z)
                        if fZ < cost[i]:
                            X[i] = Z; cost[i] = fZ
            if not dive:
                X[i] = np.clip(Xn, lb, ub)
                cost[i] = ev(X[i])
    return st["bx"], st["bsf"], curve


# -------------------------------------------------------------------- main
if __name__ == "__main__":
    import csv, os, time
    MaxFEs, Npop, nRuns, dim = 30000, 30, 30, 2
    scen = relay_scenario(2026)
    fobj = lambda x: relay_objective(x, scen)
    lb = [0, 0]; ub = [scen["area"], scen["area"]]

    caps, poss, curves = [], [], []
    t0 = time.time()
    for r in range(1, nRuns + 1):
        rng = np.random.default_rng(r)
        x, f, c = HHO(fobj, lb, ub, dim, MaxFEs, Npop, rng)
        caps.append(-f); poss.append(x); curves.append(c)
        print(f"run {r}/{nRuns}: capacity = {-f:.4f} Mbps, relay = ({x[0]:.2f}, {x[1]:.2f})")
    caps = np.array(caps); curves = np.array(curves)
    print(f"\nHHO capacity (Mbps): mean={caps.mean():.4f} std={caps.std(ddof=1):.4f} "
          f"best={caps.max():.4f} worst={caps.min():.4f} median={np.median(caps):.4f}  [{time.time()-t0:.1f}s]")

    out = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out, "hho_relay_runs.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["Run", "Capacity_Mbps", "Relay_x", "Relay_y"])
        for i, (c, p) in enumerate(zip(caps, poss), 1):
            w.writerow([i, c, p[0], p[1]])
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot(-curves.mean(axis=0))
        plt.xlabel("Function evaluations"); plt.ylabel("Min user capacity (Mbps)")
        plt.title("HHO mean convergence (30 runs)"); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(out, "hho_convergence.png"), dpi=150)
    except ImportError:
        print("matplotlib not installed - skipped plot")
