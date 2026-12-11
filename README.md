# Calibrated Promises

Code, results and paper for *"Calibrated Promises: Goal-Success Probabilities Are Overconfident, by How Much, and How to Fix Them"* (Shlok Sobti, 2026). **Paper:** `paper/main.pdf`.

**Claim.** A planning tool that states "90% chance of reaching your goal" from an estimated mean return is overconfident by an exact amount: under iid normal returns a plug-in promise of p succeeds with probability F_t(Φ⁻¹(p)/√(1+T/n)) (T = horizon, n = years of data). For any contribution schedule the factor is κ = 1 + D²/(nV) (lump sum is the worst case); choosing the best of K candidates gives E Φ(z S − √(T/n) M_K); a drifting mean adds Tτ²/σ², so the safest-looking assets carry the most overconfident promises. On 16 countries, 1871–2020, plug-in "90%" equity promises succeed on 65–83% of plans; a predictive / drift-aware correction restores most of the gap; optimised stock–bond goal plans make stated probabilities nearly uninformative (56–66% at stated 90–99%); history-based conformal recalibration over-corrects.

## Layout
| path | what |
|---|---|
| `cp/core.py` | data loaders (JST, India/FRED), closed-form laws, plan windows, PIT engine (plug-in / predictive / drift-aware), real-time drift and conformal recalibration, dependence-robust bootstrap |
| `experiments/e1_theory_sim.py` | E1: laws vs simulation (lump sum, SIP duration law, optimiser's curse) |
| `experiments/e2_history.py` | E2: equity calibration on 16 countries, lump sum and SIP, all planners |
| `experiments/e3_assets.py`, `e3b_tau.py` | E3: calibration by asset class; drift estimates and κ decomposition |
| `experiments/e4_optimizer.py` | E4: goal-based stock/bond optimisation vs fixed 60/40, robustness subsamples |
| `experiments/e5_behaviour.py` | E5: SIP stopping after crashes (sensitivity) |
| `experiments/e6_india.py` | E6: India replay, honest-goal arithmetic, "12% calculator" |
| `experiments/figures.py`, `tables.py` | figures (PDF) and LaTeX tables |
| `experiments/e0_dayone_*.py` | the original one-day feasibility check |
| `results/` | all outputs (CSV/JSON/logs) |
| `paper/` | LaTeX source, tables, PDF |

## Reproduce
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python ./run_all.sh
```
Data are not redistributed (JST Macrohistory is CC BY-NC-SA); see `run_all.sh` for download locations.

## License
Code: MIT.
