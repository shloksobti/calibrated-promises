"""E3: calibration by asset class (lump-sum goals, n=20): equity, 60/40 (annually rebalanced), government bonds, bills.
Shows that overconfidence is worst for the portfolios that look safest."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from cp.core import load_jst, windows, pits, hits_from_pit, tau2_realtime, boot_ci, cal_error, LEVELS

jst = load_jst("data/raw/JSTdatasetR6.dta", require=("eq", "bond", "bill"))
assets = {
    "equity": {c: df["eq"] for c, df in jst.items()},
    "60/40": {c: np.log(0.6 * np.exp(df["eq"]) + 0.4 * np.exp(df["bond"])) for c, df in jst.items()},
    "bonds": {c: df["bond"] for c, df in jst.items()},
    "bills": {c: df["bill"] for c, df in jst.items()},
}
rows = []
n = 20
for subset in ("all", "ex_Germany"):
    for a, ser in assets.items():
        if subset == "ex_Germany":
            ser = {c: s for c, s in ser.items() if c != "Germany"}
        for T in (10, 20, 30):
            P = windows(ser, n, T)
            cs = np.array([p[0] for p in P]); st = np.array([p[1] for p in P])
            tau2 = tau2_realtime(P, T)
            U = {"plugin": pits(P, "lump", "plugin"), "pred": pits(P, "lump", "pred"),
                 "drift": pits(P, "lump", "drift", tau2=np.nan_to_num(tau2))}
            avail = ~np.isnan(tau2)
            for m, u in U.items():
                h = hits_from_pit(u)[avail]
                lo, hi, _, _ = boot_ci(h, cs[avail], st[avail], T, B=400)
                r = dict(subset=subset, asset=a, T=T, method=m, plans=int(avail.sum()),
                         hit50=h[:, 0].mean(), hit90=h[:, 4].mean(), lo90=lo[4], hi90=hi[4], hit95=h[:, 5].mean(),
                         cal_err=cal_error(u[avail]),
                         sd_med=float(np.median([p[2].std(ddof=1) for p in P])))
                rows.append(r)
                print(f"{subset:10s} {a:6s} T={T} {m:6s} N={r['plans']} hit50={r['hit50']:.2f} hit90={r['hit90']:.2f} "
                      f"[{r['lo90']:.2f},{r['hi90']:.2f}] hit95={r['hit95']:.2f} calerr={r['cal_err']:.3f} "
                      f"sd~{r['sd_med']:.3f}", flush=True)
pd.DataFrame(rows).to_csv("results/e3_assets.csv", index=False)
