"""E4: the optimizer's curse in goal-based allocation, on history.
Assets: real equity and real government bonds (JST), annually rebalanced; equity share e in {0, 0.1, ..., 1}.
For each country, start year and goal (real growth g per year, lump sum over T years):
  OPT  : choose e maximising the plug-in success probability, state that probability (what goal-based tools do).
  FIX  : fixed 60/40, state its plug-in probability.
  OPT-pred / FIX-pred : same choice, state the parameter-uncertainty predictive probability instead.
Reliability is reported by bins of stated probability."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
from cp.core import load_jst, boot_ci

jst = load_jst("data/raw/JSTdatasetR6.dta", require=("eq", "bond"))
E = np.round(np.arange(0, 1.01, 0.1), 1)
G = np.arange(0.0, 0.0651, 0.005)
BINS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
n = 20
rows = []
for T in (10, 20, 30):
    for c, df in jst.items():
        port = np.log(np.outer(np.exp(df["eq"].values), E) + np.outer(np.exp(df["bond"].values), 1 - E))  # years x E
        yrs = df.index.values
        for i in range(n, len(yrs) - T + 1):
            past, fut = port[i - n: i], port[i: i + T].sum(0)
            mu, sd = past.mean(0), past.std(0, ddof=1)
            for g in G:
                z = (mu * T - g * T) / (sd * np.sqrt(T))
                k = int(np.argmax(z)); f = int(np.where(E == 0.6)[0][0])
                for tool, j in (("OPT", k), ("FIX", f)):
                    hit = fut[j] >= g * T
                    rows.append(dict(T=T, country=c, start=int(yrs[i]), g=g, tool=tool, e=E[j], hit=hit,
                                     p_plugin=norm.cdf(z[j]),
                                     p_pred=tdist.cdf(z[j] / np.sqrt(1 + T / n), n - 1)))
d = pd.DataFrame(rows)
d.to_csv("results/e4_plans.csv.gz", index=False)

out = []
for T in (10, 20, 30):
    for tool in ("OPT", "FIX"):
        for stmt in ("plugin", "pred"):
            x = d[(d["T"] == T) & (d.tool == tool)]
            p = x[f"p_{stmt}"].values
            for lo_b, hi_b in zip(BINS[:-1], BINS[1:]):
                m = (p >= lo_b) & (p < hi_b)
                if m.sum() < 30:
                    continue
                h = x.hit.values[m][:, None]
                lo, hi, _, _ = boot_ci(h, x.country.values[m], x.start.values[m], T, B=400)
                r = dict(T=T, tool=tool, stated_by=stmt, bin=f"[{lo_b:.2f},{min(hi_b,1):.2f})", N=int(m.sum()),
                         stated=p[m].mean(), realised=h.mean(), lo=lo[0], hi=hi[0],
                         mean_equity=x.e.values[m].mean())
                out.append(r)
                print(f"T={T} {tool} {stmt:6s} {r['bin']:13s} N={r['N']:5d} stated={r['stated']:.3f} "
                      f"realised={r['realised']:.3f} [{r['lo']:.2f},{r['hi']:.2f}] eq={r['mean_equity']:.2f}", flush=True)
pd.DataFrame(out).to_csv("results/e4_table.csv", index=False)

# headline: among plans stated >= 0.9 by plug-in
for T in (10, 20, 30):
    for tool in ("OPT", "FIX"):
        x = d[(d["T"] == T) & (d.tool == tool) & (d.p_plugin >= 0.9) & (d.p_plugin < 0.99)]
        print(f"T={T} {tool}: stated in [0.90,0.99) mean {x.p_plugin.mean():.3f} -> realised {x.hit.mean():.3f}  "
              f"(pred-stated mean {x.p_pred.mean():.3f}) N={len(x)}")

# robustness summary: stated-probability bins x subsamples
subs = {"all": d, "ex_Germany": d[d.country != "Germany"], "start>=1946": d[d.start >= 1946],
        "start>=1946_ex_war_losers": d[(d.start >= 1946) & ~d.country.isin(["Germany", "Japan", "Italy"])]}
summ = []
for sname, s in subs.items():
    for T in (10, 20, 30):
        for tool in ("OPT", "FIX"):
            for stmt in ("plugin", "pred"):
                for lo_b, hi_b in ((0.9, 0.99), (0.99, 1.0001)):
                    x = s[(s["T"] == T) & (s.tool == tool)]
                    p = x[f"p_{stmt}"].values
                    m = (p >= lo_b) & (p < hi_b)
                    if m.sum() < 30:
                        continue
                    h = x.hit.values[m][:, None]
                    lo, hi, _, _ = boot_ci(h, x.country.values[m], x.start.values[m], T, B=400)
                    summ.append(dict(sample=sname, T=T, tool=tool, stated_by=stmt, bin=f"{lo_b:.2f}+", N=int(m.sum()),
                                     stated=p[m].mean(), realised=h.mean(), lo=lo[0], hi=hi[0]))
S = pd.DataFrame(summ)
S.to_csv("results/e4_robust.csv", index=False)
print(S[(S.bin == "0.90+")].round(3).to_string(index=False))
