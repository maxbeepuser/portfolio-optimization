"""Quarterly rebalance with drifting weights and a one-way turnover charge."""

import numpy as np
import pandas as pd

from industries import ROOT, load
from markowitz import RISK_AVERSION, coordinates, estimates, frontier, random_weights, solve

WINDOW = 120
COST = .001
OUT = ROOT / "results"


def backtest(data, cost=COST, window=WINDOW):
    returns = data.to_numpy()
    equal = np.full(returns.shape[1], 1 / returns.shape[1])
    current = {}
    history, allocations = [], []
    for t in range(window, len(data)):
        month = str(data.index[t])
        rebalance = (t - window) % 3 == 0
        if rebalance:
            mu, cov = estimates(returns[t-window:t])
            targets = {"Equal weight": equal, "Minimum variance": solve(mu, cov),
                       "Mean-variance": solve(mu, cov, reward=1 / RISK_AVERSION)}
        for label, target in targets.items():
            before = current.get(label, target)
            invested = target if rebalance else before
            if rebalance:
                allocations.append([month, label, *invested])
            turnover = .5 * np.abs(invested - before).sum()
            gross = invested @ returns[t]
            net = (1 - turnover * cost) * (1 + gross) - 1
            history.append([month, label, gross, turnover, net])
            current[label] = invested * (1 + returns[t]) / (1 + gross)
    return (pd.DataFrame(history, columns=["month", "strategy", "gross", "turnover", "net"]),
            pd.DataFrame(allocations, columns=["month", "strategy", *data.columns]))


def summary(history):
    rows = []
    for label, group in history.groupby("strategy", sort=False):
        net = group.net.to_numpy()
        wealth = np.r_[1., (1 + net).cumprod()]
        rows.append([label, wealth[-1] ** (12 / len(net)) - 1, net.std(ddof=1) * np.sqrt(12),
                     (wealth / np.maximum.accumulate(wealth) - 1).min(),
                     group.turnover.mean() * 12, wealth[-1]])
    return pd.DataFrame(rows, columns=["strategy", "cagr", "volatility", "max_drawdown",
                                       "annual_turnover", "ending_wealth"])


def plot(history, cloud, curve, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    navy, teal, rust = "#18354c", "#008477", "#b34826"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=.08, right=.97, bottom=.23, top=.73, wspace=.25)
    fig.text(.055, .89, "Industry portfolios under a 30% cap", fontsize=20, color=navy, weight="bold")
    fig.text(.055, .81, "1990–1999 estimation window    /    Quarterly rebalancing from 2000    /    10 bp per unit of one-way turnover", color=navy)
    a.scatter(*cloud, s=2, alpha=.09, color="#498ba4", rasterized=True)
    a.plot(*curve, color=navy, lw=2, label="Efficient frontier")
    for label, color in zip(points, ["#6c699b", teal, rust]):
        a.scatter(*points[label], color=color, edgecolor="white", s=70, zorder=3)
        rows = history[history.strategy == label]
        b.plot(pd.to_datetime(rows.month, format="%Y-%m"), (1 + rows.net).cumprod(),
               color=color, lw=1.6, label=label)
    a.set_title("50,000 feasible portfolios", loc="left", weight="bold")
    a.set(xlabel="Annualized volatility", ylabel="Annualized mean return")
    a.xaxis.set_major_formatter(PercentFormatter(1, 0))
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.set_title("Growth of $1 after costs · 2000–2025", loc="left", weight="bold")
    b.set_yscale("log")
    b.set_yticks([.5, 1, 2, 4, 8, 16], ["$0.50", "$1", "$2", "$4", "$8", "$16"])
    b.minorticks_off()
    for ax in (a, b):
        ax.tick_params(length=0, colors=navy)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce6e8")
        ax.set_axisbelow(True)
    a.legend(loc="lower right", frameon=False)
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(OUT / "frontier.png", dpi=160)
    plt.close(fig)


def main():
    data = load()
    history, weights = backtest(data)
    mu, cov = estimates(data.iloc[:WINDOW].to_numpy())
    efficient = frontier(mu, cov)
    curve = coordinates(efficient, mu, cov)
    cloud = coordinates(random_weights(len(mu)), mu, cov)
    points = {r.strategy: coordinates(r[data.columns].to_numpy(float), mu, cov)
              for _, r in weights.head(3).iterrows()}
    table = pd.DataFrame(efficient, columns=data.columns)
    table["volatility"], table["mean_return"] = curve
    metrics = summary(history)
    OUT.mkdir(exist_ok=True)
    for name, frame in [("frontier", table), ("monthly", history), ("weights", weights),
                        ("summary", metrics)]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.9f")
    print(metrics.to_string(index=False))
    plot(history, cloud, curve, points)


if __name__ == "__main__":
    main()
