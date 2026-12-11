"""Calibrated Promises: core library.

Every goal plan is reduced to a probability integral transform (PIT): u = F(outcome), where F is
the planner's predictive CDF of the goal metric. A planner who states P(success) = p sets the goal at
F^{-1}(1-p), so the plan succeeds iff u > 1 - p. Calibration at every level <=> u ~ Uniform(0,1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

LEVELS = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
FINE_LEVELS = np.round(np.arange(0.05, 0.96, 0.05), 2)


# ----------------------------------------------------------------------------- data
def _longest_run(s: pd.Series) -> pd.Series:
    ok = s.notna().values
    best_len, best_start, cur, start = 0, 0, 0, 0
    for i, v in enumerate(ok):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best_len:
                best_len, best_start = cur, start
        else:
            cur = 0
    return s.iloc[best_start: best_start + best_len]


def load_jst(path: str, min_years: int = 40, require=("eq",)) -> dict[str, pd.DataFrame]:
    """Real annual log returns per country: eq (equity), bond, bill. Longest gap-free run of the `require` columns."""
    d = pd.read_stata(path).sort_values(["country", "year"])
    out = {}
    for c, g in d.groupby("country"):
        g = g.set_index("year")
        infl = np.log(g.cpi).diff()
        df = pd.DataFrame({
            "eq": np.log1p(g.eq_tr) - infl,
            "bond": np.log1p(g.bond_tr) - infl,
            "bill": np.log1p(g.bill_rate) - infl,
        })
        mask = df[list(require)].notna().all(axis=1)
        run = _longest_run(df["eq"].where(mask))
        if len(run) >= min_years:
            out[c] = df.loc[run.index]
    return out


def load_india(fred_dir: str, div_yield: float = 0.015) -> pd.DataFrame:
    """India annual (Dec-Dec) returns from OECD share-price index (FRED SPASTT01INM661N) plus an assumed
    dividend yield, and CPI (INDCPIALLMINMEI). Returns columns: nominal, real (log), from year-end prices."""
    px = pd.read_csv(f"{fred_dir}/SPASTT01INM661N.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    cpi = pd.read_csv(f"{fred_dir}/INDCPIALLMINMEI.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    px_dec = px[px.index.month == 12]
    cpi_dec = cpi[cpi.index.month == 12]
    px_dec.index = px_dec.index.year
    cpi_dec.index = cpi_dec.index.year
    nom = np.log(px_dec).diff() + np.log1p(div_yield)
    infl = np.log(cpi_dec).diff()
    df = pd.DataFrame({"nominal": nom, "infl": infl}).dropna()
    df["real"] = df.nominal - df.infl
    return df


# ----------------------------------------------------------------------------- theory
def plugin_hit_lump(p, T, n, sigma_known=False):
    """Exact success rate of a plug-in lump-sum plan stated at p (iid normal log returns).
    sigma known: Phi(z/sqrt(1+T/n)); sigma estimated (n-1 df): F_t(z/sqrt(1+T/n))."""
    z = norm.ppf(p) / np.sqrt(1 + T / n)
    return norm.cdf(z) if sigma_known else tdist.cdf(z, n - 1)


def exposure(contrib: np.ndarray, mu: float = 0.0) -> tuple[float, float]:
    """Exposure weights a_u (share of terminal wealth exposed to year-u return), with deterministic growth mu.
    contrib[t] is paid at the start of year t, t=0..T-1. Returns (D, V) = (sum a, sum a^2)."""
    T = len(contrib)
    grow = np.exp(mu * (T - np.arange(T)))  # value at T of 1 paid at start of t
    W = np.sum(contrib * grow)
    a = np.array([np.sum(contrib[: u + 1] * grow[: u + 1]) for u in range(T)]) / W
    return a.sum(), (a ** 2).sum()


def kappa(contrib, n, mu=0.0):
    """Variance inflation factor 1 + D^2/(n V); lump sum gives 1 + T/n (the maximum)."""
    D, V = exposure(np.asarray(contrib, float), mu)
    return 1 + D * D / (n * V)


def selection_hit(p, T, n, K, reps=400_000, rng=None):
    """Exact success rate (iid normal, sigma estimated) when the tool states the plug-in probability of the
    best of K equal-mean, independent candidates ranked by mu_hat:
    E[Phi(z * S - sqrt(T/n) * M_K)], M_K = max of K std normals, S = sigma_hat/sigma ~ sqrt(chi2_{n-1}/(n-1)).
    K = 1 recovers F_t(z / sqrt(1 + T/n))."""
    rng = rng or np.random.default_rng(0)
    M = rng.standard_normal((reps, K)).max(1)
    S = np.sqrt(rng.chisquare(n - 1, reps) / (n - 1))
    return norm.cdf(norm.ppf(p) * S - np.sqrt(T / n) * M).mean()


def honest_goal_ratio(p, T, n, sigma):
    """Ratio of the honest (predictive-t) lump-sum goal to the plug-in goal at stated p."""
    gap = sigma * np.sqrt(T) * (tdist.ppf(p, n - 1) * np.sqrt(1 + T / n) - norm.ppf(p))
    return np.exp(-gap)


# ----------------------------------------------------------------------------- plans
def windows(series: dict[str, pd.Series], n: int | None, T: int, min_n: int = 10):
    """All plans (country, start year, past window, future window). n=None -> expanding window."""
    rows = []
    for c, s in series.items():
        x, yrs = s.values.astype(float), s.index.values
        lo = n if n is not None else min_n
        for i in range(lo, len(x) - T + 1):
            past = x[i - n: i] if n is not None else x[:i]
            rows.append((c, int(yrs[i]), past, x[i: i + T]))
    return rows


def sip_logwealth(r: np.ndarray) -> np.ndarray:
    """log terminal wealth from 1 unit at the start of each year; r[..., T]."""
    rc = np.cumsum(r[..., ::-1], axis=-1)  # rc[..., j] = sum of last j+1 returns
    return np.log(np.exp(rc).sum(-1))


def pits(plans, kind: str, method: str, M: int = 4000, seed: int = 0, tau2=None) -> np.ndarray:
    """PIT of each plan's realised outcome under the planner's predictive distribution.
    kind: 'lump' (closed form) or 'sip' (Monte Carlo, common random numbers).
    method: 'plugin' (normal, mu_hat, sigma_hat), 'pred' (Jeffreys-prior Bayes predictive), or
    'drift' (pred plus a drift in the mean between estimation window and horizon, variance tau2[j] per plan)."""
    out = np.empty(len(plans))
    if kind == "lump":
        for j, (_, _, past, fut) in enumerate(plans):
            n, T = len(past), len(fut)
            mu, sd = past.mean(), past.std(ddof=1)
            e = (fut.sum() - mu * T) / (sd * np.sqrt(T))
            if method == "plugin":
                out[j] = norm.cdf(e)
            elif method == "pred":
                out[j] = tdist.cdf(e / np.sqrt(1 + T / n), n - 1)
            else:
                out[j] = tdist.cdf(e / np.sqrt(1 + T / n + T * tau2[j] / sd ** 2), n - 1)
        return out
    rng = np.random.default_rng(seed)
    T = len(plans[0][3])
    eps = rng.standard_normal((M, T))
    zmu = rng.standard_normal(M)
    for j, (_, _, past, fut) in enumerate(plans):
        n = len(past)
        mu, sd = past.mean(), past.std(ddof=1)
        if method == "plugin":
            sim = mu + sd * eps
        else:
            g = np.random.default_rng(seed + 7 + n)  # common across plans with the same n
            s2 = (n - 1) * sd ** 2 / g.chisquare(n - 1, M)
            extra = 0.0 if method == "pred" else tau2[j]
            m = mu + np.sqrt(s2 / n + extra) * zmu
            sim = m[:, None] + np.sqrt(s2)[:, None] * eps
        out[j] = (sip_logwealth(sim) < sip_logwealth(fut)).mean()
    return out


def tau2_realtime(plans, T: int, min_cal: int = 100):
    """Real-time pooled estimate of drift variance tau^2 for each plan, from plans (all countries) that had
    finished before it starts: tau^2 = mean[(m_f - m_p)^2 - s_p^2 (1/T + 1/n)], floored at 0, where m_f, m_p are
    the future and past mean returns and s_p the past sd. NaN where fewer than min_cal finished plans exist."""
    st = np.array([p[1] for p in plans])
    d2 = np.array([(f.mean() - x.mean()) ** 2 - x.var(ddof=1) * (1 / T + 1 / len(x)) for _, _, x, f in plans])
    out = np.full(len(plans), np.nan)
    for j in range(len(plans)):
        m = st <= st[j] - T
        if m.sum() >= min_cal:
            out[j] = max(0.0, d2[m].mean())
    return out


def hits_from_pit(u: np.ndarray, levels=LEVELS) -> np.ndarray:
    """(plans x levels) success indicators: success iff u > 1 - p."""
    return u[:, None] > (1 - levels)[None, :]


def recalibrated_hits(u, starts, T, levels=LEVELS, min_cal=100):
    """Historical conformal recalibration. For a plan starting in year s, calibrate on PITs of plans
    (all countries) that had finished by s-1, i.e. started <= s - T. Threshold is the conformal
    order statistic k = floor((1-p)(m+1)); success iff u > u_(k). Returns hits and an availability mask."""
    u, starts = np.asarray(u), np.asarray(starts)
    order = np.argsort(starts)
    hits = np.zeros((len(u), len(levels)), bool)
    avail = np.zeros(len(u), bool)
    for j in range(len(u)):
        cal = np.sort(u[starts <= starts[j] - T])
        m = len(cal)
        if m < min_cal:
            continue
        avail[j] = True
        k = np.floor((1 - levels) * (m + 1)).astype(int)
        thr = np.where(k >= 1, cal[np.clip(k - 1, 0, m - 1)], -np.inf)
        hits[j] = u[j] > thr
    return hits, avail


# ----------------------------------------------------------------------------- inference
def boot_ci(hits: np.ndarray, countries, starts, T: int, B: int = 1000, seed: int = 0):
    """95% CIs for mean hit rates under two dependence structures; returns the wider of
    (a) country-cluster bootstrap, (b) moving-block bootstrap over calendar start years (block = T),
    resampling all countries' plans in a start year jointly (keeps cross-country correlation)."""
    rng = np.random.default_rng(seed)
    hits = np.asarray(hits, float)
    countries, starts = np.asarray(countries), np.asarray(starts)
    cs = np.unique(countries)
    by_c = [hits[countries == c] for c in cs]
    ys = np.unique(starts)
    by_y = {y: hits[starts == y] for y in ys}
    L = max(1, min(T, len(ys) // 2))
    nblocks = int(np.ceil(len(ys) / L))
    A, Bb = [], []
    for _ in range(B):
        pick = rng.integers(0, len(cs), len(cs))
        A.append(np.vstack([by_c[i] for i in pick]).mean(0))
        st = rng.integers(0, len(ys) - L + 1, nblocks)
        sel = np.concatenate([ys[s: s + L] for s in st])[: len(ys)]
        Bb.append(np.vstack([by_y[y] for y in sel]).mean(0))
    a = np.percentile(A, [2.5, 97.5], axis=0)
    b = np.percentile(Bb, [2.5, 97.5], axis=0)
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1]), a, b


def cal_error(u: np.ndarray) -> float:
    """Mean absolute calibration error over stated levels 0.05..0.95."""
    return float(np.abs(hits_from_pit(u, FINE_LEVELS).mean(0) - FINE_LEVELS).mean())
