"""Paper figures (PDF) from results/ and the core library."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, t as tdist
from cp.core import (load_jst, windows, pits, hits_from_pit, tau2_realtime, plugin_hit_lump, selection_hit,
                     kappa, FINE_LEVELS)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
STY = {"plugin": dict(color=ORANGE, marker="o", ls="-", label="plug-in"),
       "pred": dict(color=BLUE, marker="s", ls="--", label="predictive"),
       "drift": dict(color=AQUA, marker="D", ls=":", label="drift-aware")}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                     "lines.markersize": 4.5, "legend.frameon": False, "pdf.fonttype": 42})


def fig1():
    e1 = json.load(open("results/e1_theory_sim.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.linspace(0, 3.2, 200)
    for p, ls in ((0.9, "-"), (0.95, "--")):
        ax[0].plot(x, norm.cdf(norm.ppf(p) / np.sqrt(1 + x)), color=BLUE, ls=ls, lw=1.6, label=f"lump sum, stated {int(p*100)}%")
    L = pd.DataFrame(e1["lump"]); S = pd.DataFrame(e1["sip"])
    ax[0].scatter(L["T"] / L.n, [m[4] for m in L.mc], s=16, color=BLUE, zorder=3, edgecolor="white", lw=0.6,
                  label="simulation, lump sum")
    ax[0].scatter(S.kappa - 1, [m[4] for m in S.mc], s=16, color=ORANGE, marker="^", zorder=3, edgecolor="white",
                  lw=0.6, label="simulation, SIP (at $\\kappa-1$)")
    ax[0].set_xlabel("$T/n$  (lump sum)   or   $\\kappa-1$  (SIP)")
    ax[0].set_ylabel("realised success rate")
    ax[0].set_title("(a) plug-in promises, iid normal returns", fontsize=9, loc="left", color=INK)
    ax[0].set_ylim(0.6, 1.0); ax[0].legend(fontsize=7, loc="lower left")
    Ks = np.array([1, 2, 3, 5, 10, 20, 50])
    for (n, T), col, mk in (((20, 20), BLUE, "o"), ((20, 10), AQUA, "s")):
        th = [selection_hit(0.9, T, n, k) for k in Ks]
        ax[1].plot(Ks, th, color=col, marker=mk, label=f"$T/n$ = {T/n:g}")
        Sel = pd.DataFrame(e1["select"]); Sel = Sel[(Sel.n == n) & (Sel["T"] == T)]
        ax[1].scatter(Sel.K, [m[4] for m in Sel.mc], s=40, facecolor="none", edgecolor=INK, lw=0.8, zorder=4)
    ax[1].scatter([], [], s=40, facecolor="none", edgecolor=INK, lw=0.8, label="simulation")
    ax[1].set_xscale("log"); ax[1].set_xticks(Ks); ax[1].set_xticklabels(Ks)
    ax[1].set_xlabel("candidates compared   $K$"); ax[1].set_ylabel("realised success rate")
    ax[1].set_title("(b) stated 90%, best of $K$ candidates", fontsize=9, loc="left", color=INK)
    ax[1].axhline(0.9, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/fig1_theory.pdf"); plt.close(fig)


def fig2():
    jst = load_jst("data/raw/JSTdatasetR6.dta")
    eq = {c: df["eq"] for c, df in jst.items()}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for a, T in zip(ax, (10, 20, 30)):
        P = windows(eq, 20, T)
        tau2 = tau2_realtime(P, T); m = ~np.isnan(tau2)
        U = {"plugin": pits(P, "lump", "plugin"), "pred": pits(P, "lump", "pred"),
             "drift": pits(P, "lump", "drift", tau2=np.nan_to_num(tau2))}
        a.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (2, 2)))
        for k, u in U.items():
            h = hits_from_pit(u[m], FINE_LEVELS).mean(0)
            a.plot(FINE_LEVELS, h, **STY[k], markevery=2)
        a.set_title(f"$T$ = {T} years  ({m.sum()} plans)", fontsize=8, loc="left", color=INK)
        a.set_xlabel("stated probability"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    ax[0].set_ylabel("realised success rate"); ax[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Equity, lump-sum goals, $n$ = 20, 16 countries", fontsize=8, x=0.01, ha="left", color=INK2)
    fig.tight_layout(); fig.savefig("figures/fig2_reliability.pdf"); plt.close(fig)


def fig3():
    A = pd.read_csv("results/e3_assets.csv"); A = A[(A.subset == "all") & (A["T"] == 20)]
    tau = pd.read_csv("results/e3_tau.csv"); tau = tau[(tau["sample"] == "all") & (tau["T"] == 20)]
    assets = ["equity", "60/40", "bonds", "bills"]
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    off = {"plugin": -0.2, "pred": 0.0, "drift": 0.2}
    for k in ("plugin", "pred", "drift"):
        s = A[A.method == k].set_index("asset").loc[assets]
        y = np.arange(4) + off[k]
        ax.errorbar(s.hit90, y, xerr=[s.hit90 - s.lo90, s.hi90 - s.hit90], fmt=STY[k]["marker"], color=STY[k]["color"],
                    ms=5, elinewidth=1.0, capsize=0, label=STY[k]["label"])
    kap = tau.set_index("asset").loc[assets].kappa.values
    ax.scatter(tdist.cdf(norm.ppf(0.9) / np.sqrt(kap), 19), np.arange(4) - 0.2, marker="|", s=120, color=INK, lw=1.4,
               label="plug-in, theory with drift", zorder=5)
    ax.axvline(0.9, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{a}\n$\\kappa$={k:.1f}" for a, k in zip(assets, kap)])
    ax.invert_yaxis(); ax.set_xlabel("realised success rate of plans stated at 90%  ($n$=20, $T$=20)")
    ax.set_xlim(0.5, 1.0); ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig("figures/fig3_assets.pdf"); plt.close(fig)


def fig4():
    D = pd.read_csv("results/e4_table.csv"); D = D[(D["T"] == 20) & (D.stated_by == "plugin")]
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.8, ls=(0, (2, 2)))
    for tool, col, mk, lab, dx in (("OPT", ORANGE, "o", "optimised allocation", 0.004), ("FIX", BLUE, "s", "fixed 60/40", -0.004)):
        s = D[D.tool == tool]
        ax.errorbar(s.stated + dx, s.realised, yerr=[s.realised - s.lo, s.hi - s.realised], fmt=mk + "-", color=col,
                    ms=4.5, elinewidth=0.9, lw=1.4, label=lab)
    ax.set_xlabel("stated probability (bin mean)"); ax.set_ylabel("realised success rate")
    ax.set_xlim(0.5, 1.01); ax.set_ylim(0.2, 1.0); ax.legend(fontsize=7, loc="lower left")
    ax.set_title("stock/bond goals, $n$=20, $T$=20", fontsize=8, loc="left", color=INK)
    fig.tight_layout(); fig.savefig("figures/fig4_optimizer.pdf"); plt.close(fig)


def fig5():
    B = pd.read_csv("results/e5_behaviour.csv"); B = B[B["T"] == 20]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    full = B[B.behaviour == "full"].hit90.mean()
    hs = np.array([0, 0.1, 0.25, 0.5])
    for k, col, mk, lab in (("stop", ORANGE, "o", "stop after a crash"), ("random", YELLOW, "^", "stop at random"),
                            ("pause", BLUE, "s", "pause 2 years after a crash")):
        s = B[B.behaviour == k].sort_values("h")
        ax.plot(hs, np.r_[full, s.hit90.values], marker=mk, color=col, label=lab)
    ax.axhline(0.9, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("probability of quitting after a crash year, $h$"); ax.set_ylabel("realised success rate")
    ax.set_title("equity SIP stated 90% (predictive), $T$=20", fontsize=8, loc="left", color=INK)
    ax.set_ylim(0.45, 0.95); ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig("figures/fig5_behaviour.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(); print("done", f.__name__)
