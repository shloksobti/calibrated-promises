"""E5: the behaviour gap. Goal probabilities assume every SIP instalment is paid. If investors stop after crashes,
realised success falls below even an honest (predictive) statement. Equity SIP, n=20, T in {10, 20}.
Behaviour: after a year with real equity return below -15%, each remaining instalment stream stops with
probability h (permanently: 'stop'), or skips the next 2 instalments ('pause'). Compared with 'random' stopping at
the same unconditional rate, to isolate the cost of stopping at the bottom."""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from cp.core import load_jst, windows, LEVELS

rng = np.random.default_rng(3)
jst = load_jst("data/raw/JSTdatasetR6.dta")
eq = {c: df["eq"] for c, df in jst.items()}
M, R, TRIG = 4000, 200, -0.15


def logw(r, c):
    """log terminal wealth; r[..., T] returns, c[..., T] contributions at the start of each year."""
    rc = np.cumsum(r[..., ::-1], axis=-1)[..., ::-1]  # rc[t] = sum_{u>=t} r_u
    return np.log((c * np.exp(rc)).sum(-1))


rows = []
for h, T in [(h, T) for h in (0.1, 0.25, 0.5) for T in (10, 20)]:
    n = 20
    P = windows(eq, n, T)
    eps = rng.standard_normal((M, T)); zmu = rng.standard_normal(M)
    g = np.random.default_rng(11).chisquare(n - 1, M)
    trig_rate = []
    res = {k: [] for k in ("full", "stop", "pause", "random")}
    for c, s, past, fut in P:
        mu, sd = past.mean(), past.std(ddof=1)
        s2 = (n - 1) * sd ** 2 / g
        sim = (mu + np.sqrt(s2 / n) * zmu)[:, None] + np.sqrt(s2)[:, None] * eps
        pred = np.sort(logw(sim, np.ones(T)))  # predictive distribution of log W assuming full contributions
        crash = fut < TRIG
        trig_rate.append(crash[:-1].mean())
        # behaviour draws
        U = rng.random((R, T))
        stop = np.ones((R, T)); pause = np.ones((R, T)); rand = np.ones((R, T))
        for t in range(1, T):
            if crash[t - 1]:
                quit_ = U[:, t] < h
                stop[quit_, t:] = 0
                pause[quit_, t: t + 2] = 0
        # random stopping with the same expected number of stop events per plan, at random years
        p_rand = h * crash[:-1].mean()
        for t in range(1, T):
            q = rng.random(R) < p_rand
            rand[q, t:] = 0
        for k, cc in (("full", np.ones((1, T))), ("stop", stop), ("pause", pause), ("random", rand)):
            lw = logw(np.broadcast_to(fut, cc.shape), cc)
            u = np.searchsorted(pred, lw) / M  # PIT under the full-contribution predictive
            res[k].append((u[:, None] > (1 - LEVELS)[None, :]).mean(0))
    for k, v in res.items():
        v = np.array(v).mean(0)
        rows.append(dict(T=T, h=h, behaviour=k, **{f"hit{int(p*100)}": x for p, x in zip(LEVELS, v)}))
        print(f"T={T} h={h:.2f} {k:6s} " + " ".join(f"{int(p*100)}:{x:.3f}" for p, x in zip(LEVELS, v)), flush=True)
    print(f"  crash-year frequency {np.mean(trig_rate):.3f}")
pd.DataFrame(rows).to_csv("results/e5_behaviour.csv", index=False)
