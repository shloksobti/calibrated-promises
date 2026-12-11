"""E6: India. OECD Indian share-price index (FRED SPASTT01INM661N, Dec-Dec) + assumed 1.5% dividend yield, deflated by
CPI (INDCPIALLMINMEI). (a) return statistics; (b) replay of plug-in / predictive / drift (tau transported from the
16-country JST equity estimate) goal probabilities for lump-sum and SIP plans, n=20; (c) the '12% a year' SIP
calculator against history; (d) the honest-goal arithmetic for an Indian investor today.
Note: the dividend assumption shifts every annual return by the same constant, so it leaves (b) unchanged."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
from scipy.optimize import brentq
from cp.core import load_india, windows, pits, hits_from_pit, LEVELS, honest_goal_ratio, kappa

ind = load_india("data/raw/fred", div_yield=0.015)
r = ind["real"]
out = {"years": [int(r.index[0]), int(r.index[-1])], "N": int(len(r)),
       "real_mean": float(r.mean()), "real_sd": float(r.std(ddof=1)),
       "nominal_mean": float(ind.nominal.mean()), "nominal_sd": float(ind.nominal.std(ddof=1)),
       "infl_mean": float(ind.infl.mean())}
print(json.dumps(out, indent=1))

# (b) replay
tau_jst = pd.read_csv("results/e3_tau.csv")
rows = []
for kind in ("lump", "sip"):
    for T in (10, 15, 20):
        P = windows({"India": r}, 20, T)
        tq = tau_jst[(tau_jst.asset == "equity") & (tau_jst["sample"] == "all")]
        tau = float(np.interp(T, tq["T"], tq["tau"]))
        U = {"plugin": pits(P, kind, "plugin", seed=5), "pred": pits(P, kind, "pred", seed=5),
             "drift": pits(P, kind, "drift", seed=5, tau2=np.full(len(P), tau ** 2))}
        for m, u in U.items():
            h = hits_from_pit(u).mean(0)
            rows.append(dict(kind=kind, T=T, method=m, plans=len(P), first=P[0][1], last=P[-1][1],
                             **{f"hit{int(p*100)}": x for p, x in zip(LEVELS, h)}))
            print(f"{kind} T={T} {m:6s} plans={len(P)} ({P[0][1]}-{P[-1][1]}) hit50={h[0]:.2f} hit90={h[4]:.2f} hit95={h[5]:.2f}")
pd.DataFrame(rows).to_csv("results/e6_replay.csv", index=False)


# (c) the 12% calculator: annual SIP, nominal; share of historical windows whose IRR reaches 12%
def irr(flows_ret):
    """IRR of 1 invested at the start of each year, valued at the end of year T, given nominal log returns."""
    T = len(flows_ret)
    rc = np.cumsum(flows_ret[::-1])[::-1]
    W = np.exp(rc).sum()
    return brentq(lambda x: sum((1 + x) ** (T - t) for t in range(T)) - W, -0.99, 2.0)


calc = []
for dy in (0.01, 0.015, 0.02):
  nom = load_india("data/raw/fred", div_yield=dy)["nominal"].values
  for T in (10, 15, 20):
    irrs = np.array([irr(nom[i: i + T]) for i in range(len(nom) - T + 1)])
    calc.append(dict(div_yield=dy, T=T, windows=len(irrs), share_irr_ge_12=float((irrs >= 0.12).mean()),
                     median_irr=float(np.median(irrs)), p10_irr=float(np.percentile(irrs, 10))))
    print(f"12% SIP calculator, div={dy}, T={T}: {len(irrs)} windows, share reaching 12% = {(irrs >= .12).mean():.2f}, "
          f"median IRR {np.median(irrs):.3f}, 10th pct {np.percentile(irrs, 10):.3f}")
pd.DataFrame(calc).to_csv("results/e6_calculator.csv", index=False)

# (d) honest-goal arithmetic: how much smaller is an honest 90% lump-sum goal; extra SIP needed for the same goal
sig = out["real_sd"]
arith = []
for n in (20, 30, len(r)):
    for T in (10, 20, 30):
        ratio_pred = honest_goal_ratio(0.9, T, n, sig)
        tq = tau_jst[(tau_jst.asset == "equity") & (tau_jst["sample"] == "all")]
        tau = float(np.interp(T, tq["T"], tq["tau"]))
        gap = sig * np.sqrt(T) * (tdist.ppf(0.9, n - 1) * np.sqrt(1 + T / n + T * tau ** 2 / sig ** 2) - norm.ppf(0.9))
        arith.append(dict(n=n, T=T, sigma=sig, plugin_true_hit=float(tdist.cdf(norm.ppf(.9) / np.sqrt(1 + T / n), n - 1)),
                          honest_goal_ratio=ratio_pred, extra_savings_pct=100 * (1 / ratio_pred - 1),
                          honest_goal_ratio_drift=float(np.exp(-gap)), extra_savings_drift_pct=100 * (np.exp(gap) - 1)))
A = pd.DataFrame(arith)
A.to_csv("results/e6_arith.csv", index=False)
print(A.round(3).to_string(index=False))
json.dump(out, open("results/e6_stats.json", "w"), indent=1)
