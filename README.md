# Experiment Lab — Experiment and Hypothesis-Testing Analyzer

A Streamlit application for exploratory data analysis, statistical inference, experiment planning and Monte Carlo validation. Built with Python, pandas, SciPy, statsmodels and Matplotlib.

## Quick start (Windows / PyCharm)
1. Extract the ZIP. Open the `experiment-analyzer` folder in PyCharm.
2. Create a Python 3.11 or 3.12 virtual environment using PyCharm's interpreter settings, or use the terminal:
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m pytest -q
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
   If you use PyCharm's existing virtual environment, run `python -m pip install -r requirements.txt` then `python -m streamlit run app.py` instead.
3. Open http://localhost:8501 (or the local URL printed in the terminal). Keep the terminal running. Ctrl+C stops the server.

## Public deployment (free Streamlit Community Cloud)
1. Sign in to https://github.com and create a public repository named `experiment-analyzer`.
2. Upload the **contents** of this folder, not the ZIP. `app.py`, `requirements.txt`, `engine.py`, `datasets.py`, `MANUAL.md` must be at the repository root. Include `data`, `tests`, and `.streamlit` if possible. Do not upload `.venv` or confidential data.
3. Commit to `main`. Go to https://share.streamlit.io/ and connect GitHub.
4. Click Create app / Deploy an app, choose your repository, branch `main`, main file `app.py`. In advanced settings select Python 3.12 if available.
5. Choose an available app subdomain, or accept the generated one. Deploy. Open the actual URL provided by Streamlit, then test it in an incognito window. This is the link to put on your CV, LinkedIn, and README. No purchased custom domain is required. Free apps may sleep when inactive.
6. If deployment fails, open logs and check dependency installation, repository paths, and Python version. Redeploy after committing fixes.

Official instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Data
- Synthetic experiment: 800 observations, equal group allocation, reproducible seed 42; true conditional revenue effect +5, conversion +8 percentage points, treatment effect on before/after change +3. Channel effect on revenue +2. Sample estimates vary. `data/synthetic.csv` included. The fixed assignment is independent of the generated outcomes under the data-generating mechanism.
- UCI Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing (Moro et al.; cite the original dataset). Use the built-in downloader or download https://archive.ics.uci.edu/static/public/222/bank+marketing.zip, extract nested `bank.zip` and locate `bank-full.csv`. Place it in `data/` locally or upload through the app; semicolon delimiter is detected. Real records are observational, not randomized; avoid causal interpretations. The original real dataset is not bundled because network access was unavailable during build.
- Upload your own CSV: max 20 MB; do not upload sensitive personal data to a public deployment.

## Demo walkthrough
1. Overview & EDA: use `revenue`, inspect histogram, boxplot, IQR flags, missingness and correlations.
2. Hypothesis tests: choose Two independent groups, metric `revenue`, group `group`, Control then Treatment, Welch t. Negative signed difference means Control is lower. Compare pooled t and Mann–Whitney only when appropriate.
3. Binary outcome: `converted`, grouping `group`, success 1. Estimate risk difference and CI.
4. Paired: `after` versus `before`; to isolate treatment change, upload a treatment-only subset or construct a change score and compare arms. The full-sample paired result is not a treatment effect.
5. One sample: `revenue` vs 50. Three groups: `revenue` by `segment` (Tukey comparisons). Goodness of fit: `segment` vs equal counts. Independence: `converted` vs `group`. Two-way ANOVA: `revenue` by `group` and `channel`.
6. Power & MDE: baseline .20 vs .28, target power .80. Compare available vs required sample size. Continuous version assumes known planning SD.
7. Simulation lab: run 10,000 A/A and A/B trials; compare empirical false-positive rate against alpha and review Type II error, CLT and LLN plots.
8. Multiple testing: compare Holm, Bonferroni and Benjamini–Hochberg. Manual calculations: independently work through examples before running software.
9. Real dataset: compare `y` by `housing` as binary rates; compare `balance` by `loan` using Welch or a rank-based test if appropriate; test `education` versus `y` for association. Inspect skewness, outliers and confounding.

## Project structure
```
app.py              Streamlit interface
engine.py           statistical engine and simulation
 datasets.py        synthetic generator and UCI downloader
MANUAL.md           hand-worked examples
requirements.txt    runtime dependencies
 data/synthetic.csv reproducible demo data
 tests/test_engine.py numerical regression tests
.streamlit/         app configuration
```

## Statistical limitations
Test routing is design-driven; users must specify pairing, independence and research question. Normality and Levene diagnostics are warnings, not mechanical test selectors. Mann–Whitney tests distributions, not necessarily means or medians; it is a user-selected alternative. Confidence intervals are implemented for t-test differences and two-proportion risk differences, plus Tukey comparisons, not all omnibus or rank effects. Two-way ANOVA uses Type III sums of squares and sum contrasts; interpret interactions first. Chi-square small-count results are flagged, not automatically replaced. No sequential-testing, clustering, covariate adjustment, or missing-data imputation. No causal claims from observational data.

## Validation
Run `python -m pytest -q`. Tests cover all main test statistics against manual fixtures, factorial ANOVA, simulation calibration, data generation, invalid inputs and missing pairs. Streamlit itself was unavailable in the build environment; the UI and public deployment need a local/cloud smoke test.
