"""E2/E3: calibration of goal-success probabilities on 16 countries, 1871-2020 (JST Macrohistory, real equity).
Plans: lump sum and SIP (equal real contributions at the start of each year). Estimation window n in
{10, 20, 30, expanding (all history to date, >= 10y)}; horizon T in {10, 20, 30}.
Methods: plugin (normal with mu_hat, sigma_hat), pred (Jeffreys/right-Haar Bayes predictive), and recal
(pred, then historical conformal recalibration on plans already finished, pooled across countries)."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from cp.core import (load_jst, windows, pits, hits_from_pit, recalibrated_hits, tau2_realtime, boot_ci, cal_error, LEVELS)

jst = load_jst("data/raw/JSTdatasetR6.dta")
eq = {c: df["eq"] for c, df in jst.items()}
print({c: (int(s.index[0]), int(s.index[-1])) for c, s in eq.items()})

rows_pit, rows_tab = [], []
for kind in ("lump", "sip"):
    for n in (10, 20, 30, None):
        for T in (10, 20, 30):
            P = windows(eq, n, T)
            cs = np.array([p[0] for p in P]); st = np.array([p[1] for p in P])
            U = {m: pits(P, kind, m, M=4000, seed=7) for m in ("plugin", "pred")}
            tau2 = tau2_realtime(P, T)
            U["drift"] = pits(P, kind, "drift", M=4000, seed=7, tau2=np.nan_to_num(tau2))
            H = {m: hits_from_pit(U[m]) for m in U}
            H["recal"], avail = recalibrated_hits(U["pred"], st, T)
            assert (avail == ~np.isnan(tau2)).all()
            nlab = "exp" if n is None else n
            for m in U:
                rows_pit += [dict(kind=kind, n=nlab, T=T, method=m, country=c, start=s, u=u)
                             for c, s, u in zip(cs, st, U[m])]
            for m, h in H.items():
                for sample in ("full", "common"):
                    mask = avail if (sample == "common" or m == "recal") else np.ones(len(P), bool)
                    if m in ("recal", "drift") and sample == "full":
                        continue
                    if mask.sum() < 50:
                        continue
                    hh = h[mask]
                    lo, hi, _, _ = boot_ci(hh, cs[mask], st[mask], T, B=600)
                    r = dict(kind=kind, n=nlab, T=T, method=m, sample=sample, plans=int(mask.sum()),
                             first=int(st[mask].min()), last=int(st[mask].max()))
                    for i, p in enumerate(LEVELS):
                        r[f"hit{int(p*100)}"] = hh[:, i].mean()
                        r[f"lo{int(p*100)}"], r[f"hi{int(p*100)}"] = lo[i], hi[i]
                    if m != "recal":
                        r["cal_err"] = cal_error(U[m][mask])
                    if m == "drift":
                        r["tau_median"] = float(np.sqrt(np.median(tau2[mask])))
                    rows_tab.append(r)
                    print(f"{kind:4s} n={str(nlab):3s} T={T} {m:6s} {sample:6s} N={mask.sum():4d} "
                          f"hit50={r['hit50']:.2f} hit90={r['hit90']:.2f} [{r['lo90']:.2f},{r['hi90']:.2f}] "
                          f"hit95={r['hit95']:.2f} cal_err={r.get('cal_err', np.nan):.3f}", flush=True)

pd.DataFrame(rows_pit).to_csv("results/e2_pits.csv.gz", index=False)
pd.DataFrame(rows_tab).to_csv("results/e2_table.csv", index=False)
