# Calibrated Promises: day-one check (2026-12-11)

Data: JST Macrohistory R6 (download to data/raw/JSTdatasetR6.dta from macrohistory.net; it is a Stata file).
Real log equity returns, 16 countries, 1871-2020. Every start year is a plan: estimate mu, sigma from the past n years,
state P(success) for a lump-sum goal at horizon T. `src/check.py` (plug-in vs theory vs simulation),
`src/check_fix.py` (predictive corrections, ex-war-loser robustness). Outputs in results/.

Findings
1. Theory Phi(z/sqrt(1+T/n)) matches iid simulation to within ~0.01.
2. Real data is MORE overconfident than theory. Stated 90% -> realised 0.65-0.83 (theory 0.74-0.87).
3. Predictive correction (sqrt(1+T/n) widening, Student-t) recovers most but not all: stated 90 -> 0.79-0.88.
   Residual tail gap (disasters / regime shifts / fat tails) is the open problem for the paper.
4. Level shift: with n=10 even the stated-50% plans hit only 44-46% (short windows chase recent returns);
   with n=30 they hit 53-63%. Estimation-window choice biases the centre, not only the spread.
5. Results hold excluding Germany, Japan, Italy, Spain, Portugal.
Caveat: start years overlap; CIs are country-cluster bootstrap only.
