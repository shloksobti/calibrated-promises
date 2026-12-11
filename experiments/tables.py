"""LaTeX tables for the paper, from results/."""
import json
import numpy as np, pandas as pd

OUT = "paper/tables"


def ci(r, k="90"):
    return f"{r['hit'+k]:.2f} \\tiny[{r['lo'+k]:.2f}, {r['hi'+k]:.2f}]"


def t_sim():
    e1 = json.load(open("results/e1_theory_sim.json"))
    lines = [r"\begin{tabular}{rrcccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{lump sum} & \multicolumn{3}{c}{SIP} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"$n$ & $T$ & theory & simulation & predictive & theory ($\kappa$) & simulation & predictive \\", r"\midrule"]
    L = {(d["n"], d["T"]): d for d in e1["lump"]}
    S = {(d["n"], d["T"]): d for d in e1["sip"]}
    for n in (10, 20, 30):
        for T in (10, 20, 30):
            l, s = L[(n, T)], S[(n, T)]
            lines.append(f"{n} & {T} & {l['theory'][4]:.3f} & {l['mc'][4]:.3f} & {l['pred_mc'][4]:.3f} & "
                         f"{s['theory'][4]:.3f} ({s['kappa']:.2f}) & {s['mc'][4]:.3f} & {s['pred_mc'][4]:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/sim.tex", "w").write("\n".join(lines))


def t_hist(kind):
    D = pd.read_csv("results/e2_table.csv"); D = D[D.kind == kind]
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{full sample} & \multicolumn{4}{c}{real-time sample (plans with $\geq 100$ finished predecessors)} \\"
             r" \cmidrule(lr){3-4}\cmidrule(lr){5-8}",
             r"$n$ & $T$ & plug-in & predictive & plug-in & predictive & drift-aware & recalibrated \\", r"\midrule"]
    for n in ("10", "20", "30", "exp"):
        for T in (10, 20, 30):
            x = D[(D.n.astype(str) == n) & (D["T"] == T)]
            g = lambda m, s: x[(x.method == m) & (x["sample"] == s)].iloc[0]
            row = [("all" if n == "exp" else n), str(T), ci(g("plugin", "full")), ci(g("pred", "full")),
                   ci(g("plugin", "common")), ci(g("pred", "common")), ci(g("drift", "common")), ci(g("recal", "common"))]
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(f"{OUT}/hist_{kind}.tex", "w").write("\n".join(lines))


def t_calerr():
    D = pd.read_csv("results/e2_table.csv"); D = D[(D["sample"] == "common") & (D.method != "recal")]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{lump sum} & \multicolumn{3}{c}{SIP} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"$n$ & plug-in & predictive & drift-aware & plug-in & predictive & drift-aware \\", r"\midrule"]
    for n in ("10", "20", "30", "exp"):
        row = ["all" if n == "exp" else n]
        for kind in ("lump", "sip"):
            for m in ("plugin", "pred", "drift"):
                x = D[(D.kind == kind) & (D.n.astype(str) == n) & (D.method == m)]
                row.append(f"{x.cal_err.mean():.3f}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/calerr.tex", "w").write("\n".join(lines))


def t_assets():
    A = pd.read_csv("results/e3_assets.csv"); A = A[A.subset == "all"]
    tau = pd.read_csv("results/e3_tau.csv"); tau = tau[tau["sample"] == "all"]
    lines = [r"\begin{tabular}{lrcccccc}", r"\toprule",
             r"asset & $T$ & $\hat\sigma$ & $\hat\tau$ & $\kappa$ & plug-in & predictive & drift-aware \\", r"\midrule"]
    for a in ("equity", "60/40", "bonds", "bills"):
        for T in (10, 20, 30):
            t = tau[(tau.asset == a) & (tau["T"] == T)].iloc[0]
            g = lambda m: A[(A.asset == a) & (A["T"] == T) & (A.method == m)].iloc[0]
            lines.append(f"{a if T == 10 else ''} & {T} & {t.sigma_med:.3f} & {t.tau:.3f} & {t.kappa:.1f} & "
                         f"{ci(g('plugin'))} & {ci(g('pred'))} & {ci(g('drift'))} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(f"{OUT}/assets.tex", "w").write("\n".join(lines))


def t_opt():
    S = pd.read_csv("results/e4_robust.csv"); S = S[S.stated_by == "plugin"]
    names = {"all": "all", "ex_Germany": "excluding Germany", "start>=1946": "starts 1946+",
             "start>=1946_ex_war_losers": "1946+, ex.\\ DE/JP/IT"}
    lines = [r"\begin{tabular}{lrcccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{stated 0.90--0.99} & \multicolumn{2}{c}{stated $\geq 0.99$} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"sample & $T$ & optimised & fixed 60/40 & optimised & fixed 60/40 \\", r"\midrule"]
    for s, lab in names.items():
        for T in (10, 20, 30):
            row = [lab if T == 10 else "", str(T)]
            for b in ("0.90+", "0.99+"):
                for tool in ("OPT", "FIX"):
                    x = S[(S["sample"] == s) & (S["T"] == T) & (S.tool == tool) & (S.bin == b)]
                    row.append("--" if x.empty else f"{x.realised.iloc[0]:.2f} \\tiny[{x.lo.iloc[0]:.2f}, {x.hi.iloc[0]:.2f}]")
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(f"{OUT}/optimizer.tex", "w").write("\n".join(lines))


def t_india():
    A = pd.read_csv("results/e6_arith.csv")
    C = pd.read_csv("results/e6_calculator.csv")
    lines = [r"\begin{tabular}{rrccc}", r"\toprule",
             r"$n$ & $T$ & plug-in ``90\%'' really & honest goal / plug-in goal & extra saving for an honest 90\% \\", r"\midrule"]
    for _, r in A.iterrows():
        lines.append(f"{int(r.n)} & {int(r['T'])} & {r.plugin_true_hit:.2f} & {r.honest_goal_ratio_drift:.2f} & "
                     f"{r.extra_savings_drift_pct:.0f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/india_arith.tex", "w").write("\n".join(lines))
    lines = [r"\begin{tabular}{rcccc}", r"\toprule",
             r"$T$ & windows & share reaching 12\% & median IRR & 10th percentile IRR \\", r"\midrule"]
    for _, r in C[C.div_yield == 0.015].iterrows():
        lo = C[(C["T"] == r["T"])].share_irr_ge_12.min(); hi = C[(C["T"] == r["T"])].share_irr_ge_12.max()
        lines.append(f"{int(r['T'])} & {int(r.windows)} & {r.share_irr_ge_12:.2f} ({lo:.2f}--{hi:.2f}) & "
                     f"{100*r.median_irr:.1f}\\% & {100*r.p10_irr:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/india_calc.tex", "w").write("\n".join(lines))


def t_behav():
    B = pd.read_csv("results/e5_behaviour.csv")
    lines = [r"\begin{tabular}{rrcccc}", r"\toprule",
             r"$T$ & $h$ & full contributions & stop after crash & stop at random & pause after crash \\", r"\midrule"]
    for T in (10, 20):
        for h in (0.1, 0.25, 0.5):
            g = lambda k: B[(B["T"] == T) & (B.h == h) & (B.behaviour == k)].hit90.iloc[0]
            lines.append(f"{T} & {h:.2f} & {g('full'):.2f} & {g('stop'):.2f} & {g('random'):.2f} & {g('pause'):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/behaviour.tex", "w").write("\n".join(lines))


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    for f in (t_sim, lambda: t_hist("lump"), lambda: t_hist("sip"), t_calerr, t_assets, t_opt, t_india, t_behav):
        f()
    print(open(f"{OUT}/calerr.tex").read())
    print(open(f"{OUT}/hist_lump.tex").read()[:1500])
