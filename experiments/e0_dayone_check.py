"""Day-one check: are plug-in goal-success probabilities overconfident by the predicted factor?

Theory (iid normal log returns, mean mu, sd sigma): a planner estimates mu from the
last n years and states P(success) = Phi(z) for a lump-sum goal at horizon T, i.e.
goal g = mu_hat*T - z*sigma*sqrt(T). Then the true success rate is
    Phi(z / sqrt(1 + T/n))
because the realised shortfall S_T - mu_hat*T has variance sigma^2*T*(1 + T/n).

Test: replay that planner on JST Macrohistory real equity returns (16 countries with
equity data), every start year, and compare realised hit rates with stated and
predicted probabilities.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm

rng = np.random.default_rng(0)
LEVELS = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
Z = norm.ppf(LEVELS)


def load(path):
    d = pd.read_stata(path)[["country", "year", "eq_tr", "cpi"]].sort_values(["country", "year"])
    d["infl"] = d.groupby("country").cpi.transform(lambda s: np.log(s).diff())
    d["r"] = np.log1p(d.eq_tr) - d.infl  # real log equity return
    out = {}
    for c, g in d.groupby("country"):
        g = g.set_index("year").r
        g = g.loc[g.first_valid_index():]
        # use longest run with no gaps
        ok = g.notna().astype(int).values
        best, start, cur = (0, 0), None, 0
        for i, v in enumerate(ok):
            if v:
                start = i if cur == 0 else start
                cur += 1
                if cur > best[0]:
                    best = (cur, start)
            else:
                cur = 0
        n, s = best
        if n >= 40:
            out[c] = g.iloc[s : s + n]
    return out


def plans(series, n, T, sigma_mode="hat"):
    """Every (start year) plan: stated z-levels -> hit indicators."""
    rows = []
    for c, r in series.items():
        x = r.values
        yrs = r.index.values
        for t in range(n, len(x) - T + 1):
            past, fut = x[t - n : t], x[t : t + T]
            mu, sd = past.mean(), past.std(ddof=1)
            S = fut.sum()
            hits = S >= mu * T - Z * sd * np.sqrt(T)
            rows.append((c, yrs[t], *hits))
    return pd.DataFrame(rows, columns=["country", "start", *LEVELS])


def cluster_ci(df, B=500):
    """Country-cluster bootstrap CI of hit rate per level."""
    cs = df.country.unique()
    g = {c: df[df.country == c][LEVELS].values for c in cs}
    stats = []
    for _ in range(B):
        pick = rng.choice(cs, len(cs))
        m = np.vstack([g[c] for c in pick]).mean(0)
        stats.append(m)
    return np.percentile(stats, [2.5, 97.5], axis=0)


def sim_check(n, T, reps=20000, mu=0.05, sigma=0.2):
    """Monte Carlo under iid normal, sigma estimated: confirms the formula."""
    past = rng.normal(mu, sigma, (reps, n))
    S = rng.normal(mu * T, sigma * np.sqrt(T), reps)
    mh, sh = past.mean(1), past.std(1, ddof=1)
    return (S[:, None] >= mh[:, None] * T - Z * sh[:, None] * np.sqrt(T)).mean(0)


def main(path):
    series = load(path)
    print("countries:", len(series), {c: (int(s.index[0]), int(s.index[-1])) for c, s in series.items()})
    out = []
    for n in (10, 20, 30):
        for T in (10, 20, 30):
            df = plans(series, n, T)
            emp = df[LEVELS].values.mean(0)
            lo, hi = cluster_ci(df)
            pred = norm.cdf(Z / np.sqrt(1 + T / n))
            sim = sim_check(n, T)
            for i, p in enumerate(LEVELS):
                out.append(dict(n=n, T=T, stated=p, predicted=pred[i], sim=sim[i],
                                realised=emp[i], lo=lo[i], hi=hi[i], plans=len(df)))
    res = pd.DataFrame(out)
    res.to_csv("results/check_calibration.csv", index=False)
    pd.set_option("display.width", 160)
    print(res.round(3).to_string(index=False))
    # probit-slope summary: fitted shrink factor k in realised = Phi(k * z)
    print("\nprobit shrink factor k (realised = Phi(k z)), z-weighted LS on levels>=0.6:")
    for (n, T), g in res.groupby(["n", "T"]):
        z = norm.ppf(g.stated.values)[1:]
        k_emp = np.sum(z * norm.ppf(np.clip(g.realised.values[1:], 1e-3, 1 - 1e-3))) / np.sum(z * z)
        print(f"n={n:2d} T={T:2d}  theory={1/np.sqrt(1+T/n):.3f}  empirical={k_emp:.3f}  "
              f"stated90->realised {g.realised.values[4]:.2f}  (theory {g.predicted.values[4]:.2f})")


if __name__ == "__main__":
    main(sys.argv[1])
