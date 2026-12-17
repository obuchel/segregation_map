"""
Compares IN- vs OUT-relationship matrices (mean weighted connections by
income quintile pair) for mobility and mentions, across all five cities.

For each network type, produces:
  - A scatter plot: one point per (city, own_q, partner_q) off-diagonal cell,
    x = OUT value, y = IN value, colored by city, with a y=x reference line.
    Points on the line mean that cell is symmetric (in ~ out); points far
    from it show where a quintile pair sends and receives very differently.
  - A bar chart summarizing, per city: mean absolute difference and the
    Pearson correlation between the flattened OUT and IN matrices.

Uses the exact same load_quantiles/load_edges/build_profile logic as
make_relationship_profiles.py (imported directly), so these comparisons are
computed from the identical data and binning - no separate implementation
to drift out of sync with.
"""

import numpy as np
import matplotlib.pyplot as plt
from make_relationship_profiles import load_quantiles, load_edges, build_profile, OUT_DIR

CITIES = ["Philadelphia", "NewYork", "Detroit", "Dallas", "Chicago"]
CITY_DISPLAY = {"NewYork": "New York"}
CITY_COLORS = {
    "Philadelphia": "#e41a1c", "NewYork": "#377eb8", "Detroit": "#4daf4a",
    "Dallas": "#ff7f00", "Chicago": "#984ea3",
}


def gather(net):
    """Returns per-city OUT/IN matrices plus flattened off-diagonal (x, y, city) points."""
    mats = {}
    points = []  # (city, out_val, in_val)
    for city in CITIES:
        q_of = load_quantiles(city)
        edges = load_edges(city, net)
        out_mat = build_profile(q_of, edges, "out")
        in_mat = build_profile(q_of, edges, "in")
        mats[city] = (out_mat, in_mat)
        for i in range(5):
            for j in range(5):
                if i == j:
                    continue  # diagonal (own-group self-reference) is identical by construction
                points.append((city, out_mat[i, j], in_mat[i, j]))
    return mats, points


def plot_scatter(ax, points, title):
    vals = [p[1] for p in points] + [p[2] for p in points]
    lim = max(vals) * 1.08
    ax.plot([0, lim], [0, lim], color="#999", linestyle="--", linewidth=1, zorder=1)
    for city in CITIES:
        xs = [p[1] for p in points if p[0] == city]
        ys = [p[2] for p in points if p[0] == city]
        ax.scatter(xs, ys, s=22, alpha=0.75, color=CITY_COLORS[city],
                   label=CITY_DISPLAY.get(city, city), zorder=2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("OUT-relationship mean")
    ax.set_ylabel("IN-relationship mean")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")


def plot_summary_bars(ax, mats, title):
    cities_disp = [CITY_DISPLAY.get(c, c) for c in CITIES]
    mean_abs_diff = []
    corr = []
    for city in CITIES:
        out_mat, in_mat = mats[city]
        diff = in_mat - out_mat
        mean_abs_diff.append(np.abs(diff).mean())
        corr.append(np.corrcoef(out_mat.flatten(), in_mat.flatten())[0, 1])

    x = np.arange(len(CITIES))
    ax2 = ax.twinx()
    bars = ax.bar(x - 0.18, mean_abs_diff, width=0.36, color="#555", label="Mean |IN \u2212 OUT|")
    line = ax2.bar(x + 0.18, corr, width=0.36, color="#4ECDC4", label="Corr(OUT, IN)")
    ax.set_xticks(x)
    ax.set_xticklabels(cities_disp, rotation=15)
    ax.set_ylabel("Mean |IN \u2212 OUT|  (mean weighted connections)")
    ax2.set_ylabel("Correlation (OUT vs IN, all cells)")
    ax2.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, fontweight="bold")

    for xi, v in zip(x - 0.18, mean_abs_diff):
        ax.text(xi, v + max(mean_abs_diff) * 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + 0.18, corr):
        ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color="#1f7a73")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)


def make_comparison_figure(net, label):
    mats, points = gather(net)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    plot_scatter(axes[0], points, f"{label} \u2014 OUT vs IN (off-diagonal cells)")
    axes[0].legend(fontsize=8, loc="upper left")
    plot_summary_bars(axes[1], mats, f"{label} \u2014 asymmetry by city")

    fig.suptitle(f"{label}: comparing IN- and OUT-relationships", fontsize=15, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = f"{OUT_DIR}/compare_in_out_{net}.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print("Saved:", out)


def main():
    make_comparison_figure("mobility", "Mobility")
    make_comparison_figure("mentions", "Mentions")


if __name__ == "__main__":
    main()
