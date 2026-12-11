"""Full-sample drift estimates tau (sd of the change in mean return between estimation window and horizon,
net of sampling noise), by asset and horizon, n=20. Used for the kappa decomposition table."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from cp.core import load_jst, windows

jst = load_jst("data/raw/JSTdatasetR6.dta", require=("eq", "bond", "bill"))
assets = {"equity": lambda df: df["eq"], "60/40": lambda df: np.log(0.6 * np.exp(df["eq"]) + 0.4 * np.exp(df["bond"])),
          "bonds": lambda df: df["bond"], "bills": lambda df: df["bill"]}
rows = []
n = 20
for a, f in assets.items():
    for excl in ((), ("Germany",)):
        ser = {c: f(df) for c, df in jst.items() if c not in excl}
        for T in (10, 20, 30):
            P = windows(ser, n, T)
            d2 = np.array([(fu.mean() - x.mean()) ** 2 - x.var(ddof=1) * (1 / T + 1 / n) for _, _, x, fu in P])
            sig = np.median([x.std(ddof=1) for _, _, x, _ in P])
            tau = np.sqrt(max(d2.mean(), 0))
            rows.append(dict(asset=a, sample="ex_Germany" if excl else "all", T=T, sigma_med=sig, tau=tau,
                             k_mu=T / n, k_drift=T * tau ** 2 / sig ** 2, kappa=1 + T / n + T * tau ** 2 / sig ** 2))
R = pd.DataFrame(rows)
R.to_csv("results/e3_tau.csv", index=False)
print(R.round(3).to_string(index=False))
