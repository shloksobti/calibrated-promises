"""Does the predictive correction restore calibration on real data? Robustness without war-loser countries."""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
sys.path.insert(0, "experiments")
from e0_dayone_check import load, LEVELS, Z, cluster_ci

def run(series, n, T, mode):
    rows = []
    for c, r in series.items():
        x = r.values
        for s in range(n, len(x) - T + 1):
            past, fut = x[s-n:s], x[s:s+T]
            mu, sd = past.mean(), past.std(ddof=1)
            if mode == "plugin":
                q = Z * sd * np.sqrt(T)
            elif mode == "predictive":       # mu uncertainty
                q = Z * sd * np.sqrt(T) * np.sqrt(1 + T/n)
            else:                            # mu + sigma uncertainty: Student-t predictive
                q = tdist.ppf(LEVELS, n-1) * sd * np.sqrt(T) * np.sqrt(1 + T/n)
            rows.append((c, *(fut.sum() >= mu*T - q)))
    return pd.DataFrame(rows, columns=["country", *LEVELS])

series = load(sys.argv[1])
sets = {"all16": series,
        "ex_war": {c: s for c, s in series.items() if c not in ("Germany", "Japan", "Italy", "Spain", "Portugal")}}
for name, ss in sets.items():
    print(f"\n=== {name} ({len(ss)} countries)  realised hit rate at stated 50/80/90/95 [95% cluster CI at 90]")
    for n in (10, 20, 30):
        for T in (10, 20, 30):
            line = f"n={n:2d} T={T:2d}"
            for mode in ("plugin", "predictive", "pred_t"):
                df = run(ss, n, T, mode)
                m = df[LEVELS].values.mean(0); lo, hi = cluster_ci(df, 300)
                line += f" | {mode:10s} " + " ".join(f"{v:.2f}" for v in m[[0,3,4,5]]) + f" [{lo[4]:.2f},{hi[4]:.2f}]"
            print(line)
