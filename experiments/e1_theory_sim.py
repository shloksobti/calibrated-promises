"""E1: theory vs simulation under iid normal real log returns (mu=0.05, sigma=0.18).
(a) lump sum plug-in: exact law F_t(z/sqrt(1+T/n));
(b) SIP plug-in: duration law F_t(z/sqrt(kappa)), kappa = 1 + D^2/(nV); Bayes predictive calibration;
(c) optimizer's curse: best of K equal-mean candidates."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
from scipy.stats import norm, t as tdist
from cp.core import LEVELS, plugin_hit_lump, kappa, pits, hits_from_pit, selection_hit

MU, SIG = 0.05, 0.18
rng = np.random.default_rng(1)
out = {"lump": [], "sip": [], "select": []}


def synth_plans(n, T, reps):
    x = rng.normal(MU, SIG, (reps, n + T))
    return [("sim", 0, row[:n], row[n:]) for row in x]


# (a) lump sum
for n in (10, 20, 30, 50):
    for T in (10, 20, 30):
        P = synth_plans(n, T, 100_000)
        u = pits(P, "lump", "plugin")
        up = pits(P, "lump", "pred")
        mc, mcp = hits_from_pit(u).mean(0), hits_from_pit(up).mean(0)
        th = plugin_hit_lump(LEVELS, T, n)
        out["lump"].append(dict(n=n, T=T, theory=th.tolist(), mc=mc.tolist(), pred_mc=mcp.tolist()))
        print(f"lump n={n:2d} T={T:2d} theory@90={th[4]:.3f} mc={mc[4]:.3f} | pred mc@90={mcp[4]:.3f}")

# (b) SIP
for n in (10, 20, 30):
    for T in (10, 20, 30):
        P = synth_plans(n, T, 6000)
        u = pits(P, "sip", "plugin", M=3000, seed=n * 100 + T)
        up = pits(P, "sip", "pred", M=3000, seed=n * 100 + T)
        k = kappa(np.ones(T), n, MU)
        th = tdist.cdf(norm.ppf(LEVELS) / np.sqrt(k), n - 1)
        mc, mcp = hits_from_pit(u).mean(0), hits_from_pit(up).mean(0)
        out["sip"].append(dict(n=n, T=T, kappa=k, kappa_lump=1 + T / n, theory=th.tolist(),
                               mc=mc.tolist(), pred_mc=mcp.tolist()))
        print(f"sip  n={n:2d} T={T:2d} kappa={k:.2f} (lump {1+T/n:.2f}) theory@90={th[4]:.3f} "
              f"mc={mc[4]:.3f} | pred mc@90={mcp[4]:.3f}")

# (c) optimizer's curse: K independent candidates, equal mu, sigma; tool states plug-in prob of the best mu_hat
for n, T in ((20, 20), (30, 30), (20, 10)):
    for K in (1, 2, 5, 10, 50):
        reps = 40_000
        past = rng.normal(MU, SIG, (reps, K, n))
        fut = rng.normal(MU, SIG, (reps, K, T)).sum(-1)
        mh, sh = past.mean(-1), past.std(-1, ddof=1)
        # pick the candidate with the highest stated probability at each level = highest (mu_hat T - g)/(s sqrt T);
        # at a common goal the ranking depends on g; we use the mu_hat ranking (exact when sigma is known)
        k = mh.argmax(1)
        idx = np.arange(reps)
        e = (fut[idx, k] - mh[idx, k] * T) / (sh[idx, k] * np.sqrt(T))
        mc = hits_from_pit(norm.cdf(e)).mean(0)
        th = np.array([selection_hit(p, T, n, K) for p in LEVELS])
        out["select"].append(dict(n=n, T=T, K=K, theory=th.tolist(), mc=mc.tolist()))
        print(f"sel  n={n} T={T} K={K:2d} theory@90={th[4]:.3f} mc={mc[4]:.3f}")

json.dump(out, open("results/e1_theory_sim.json", "w"), indent=1)
