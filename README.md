# Portfolio optimization with Modern Portfolio Theory

Does a portfolio on the estimated efficient frontier still look efficient ten years later? I compared two Markowitz portfolios with equal weighting across ten U.S. industries. Every three months, each optimizer sees the preceding ten years of returns.

![First estimation window and the subsequent 26 years of quarterly allocations](results/frontier.png)

## Results after trading costs

| Portfolio | Compound annual return | Annual volatility | Maximum drawdown | Annual turnover |
| --- | ---: | ---: | ---: | ---: |
| Equal weight | 9.24% | 14.97% | −47.79% | 9.37% |
| Minimum variance | 8.68% | 12.03% | −34.24% | 13.70% |
| Mean-variance | 7.46% | 14.64% | −46.63% | 39.25% |

The minimum-variance portfolio reduced annualized volatility by 2.94 percentage points relative to equal weights. Its worst month-end drawdown was about 13.6 points shallower. Equal weighting still finished ahead on compound return.

The mean-variance portfolio traded more than four times as much as equal weighting. At the assumed cost, that turnover gap amounts to roughly 3 basis points a year, far smaller than the return gap. The first window illustrates a weakness of using trailing means. The optimizer selected a point near the high-return end of the frontier, and that estimated return failed to persist.

[Performance](results/summary.csv) · [Monthly returns](results/monthly.csv) · [104 quarterly allocations per strategy](results/weights.csv) · [First frontier](results/frontier.csv)

## Experiment

1. **Estimation.** Use monthly value-weighted industry returns from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Multiply arithmetic means and Ledoit–Wolf shrinkage covariance by 12. The initial estimation window runs from January 1990 to December 1999.
2. **Optimization.** Fully invest, prohibit short sales and cap each industry at 30% when rebalancing. Minimize variance for each of 31 return floors with SciPy's SLSQP solver. The minimum-variance strategy ignores mean returns. The mean-variance strategy maximizes expected return minus 5 times half the variance. The coefficient of 5 is a fixed modeling choice.
3. **Monte Carlo comparison.** Draw 50,000 feasible allocations using uniform Dirichlet samples and reject weights above the cap. The scatter shows the first window. The continuous optimizer finds the boundary independently of the random sample.
4. **Evaluation.** Re-estimate from the most recent 120 months before every quarter from January 2000 through December 2025. Let weights drift between rebalances. Deduct 10 basis points times half the sum of absolute weight changes at each rebalance. Exclude initial funding costs for all three portfolios. The chart uses a logarithmic wealth axis.

These are retrospective results for research portfolios. The data library can revise earlier returns. Using a single historical vintage, fixed transaction costs and month-end drawdowns limits how closely this represents actual trading. The experiment omits taxes, market impact and management fees.

## Reproduce

Use Python 3.12. The first run downloads the [industry archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_CSV.zip) and caches it in `.cache/industry.zip`. Subsequent runs use the cached file. Tests use synthetic data and run offline.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py
```

[industries.py](industries.py) checks the dates, columns and missing-value codes. [markowitz.py](markowitz.py) contains the optimization and sampling routines. [evaluate.py](evaluate.py) writes the chart and tables. CSV returns, weights, turnover and volatility are fractions.

Archive SHA-256 for the published results is `33f09b685ca024356d8240c4e9c7be3d4c445687a275714b9b94d64aefbb1ad1`. A different archive version can change the last digits or revise earlier months.
