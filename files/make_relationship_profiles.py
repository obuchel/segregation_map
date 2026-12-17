"""
Builds "Income Relationship Profiles" charts (mean weighted connections,
grouped by own-tract income quintile, colored by partner-tract quintile)
for mobility and mentions networks, separately for IN- and OUT-relationships,
across all five metro areas.

This replaces whatever earlier script produced the 6-group "sextile" version
and the broken 0-1 scale "5q" version. Quintile assignment and edge-direction
semantics are taken directly from PublicationMapPage2.jsx (computeIncomeQuintiles
and the in/out edge-traversal logic in the click handler), so this should be
consistent with what the map app itself shows when you click a tract.

Inputs expected in DATA_DIR:
  features_<City>_diversity.json        - tract geometries + Income + Population
  district_district_mobility_<City>_csv.json  - {"<source_GEOID>": [{"ID": "<target_GEOID>", "Weight": "<w>"}, ...], ...}
  district_district_mentions_<City>_csv.json  - same shape, mentions network
"""

import json
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

DATA_DIR = "/mnt/user-data/uploads"
OUT_DIR = "/mnt/user-data/outputs"

# Same exclude list used in PublicationMapPage2.jsx (bad/water tracts)
EXCLUDE = {
    "17031990000", "18089990000", "18091990000", "17097990000", "55059990000",
    "26163990100", "26099990100", "26147990000", "36005050400", "24029990000",
}

Q_COLORS = ["#ca0020", "#f4a582", "#f7f7f7", "#92c5de", "#0571b0"]  # RdBu, 5-class
Q_LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]

CITIES = ["Philadelphia", "NewYork", "Detroit", "Dallas", "Chicago"]
CITY_DISPLAY = {"NewYork": "New York"}


def load_quantiles(city):
    """Returns {GEOID (str): quantile (0-4)} for valid-income, non-excluded tracts."""
    with open(f"{DATA_DIR}/features_{city}_diversity.json") as f:
        d = json.load(f)
    feats = [f for f in d["features"] if str(f["properties"].get("GEOID")) not in EXCLUDE]
    valid = [
        f for f in feats
        if f["properties"].get("Income") is not None
        and not (isinstance(f["properties"]["Income"], float) and math.isnan(f["properties"]["Income"]))
    ]
    valid.sort(key=lambda f: f["properties"]["Income"])
    n = len(valid)
    q_of = {}
    for i, f in enumerate(valid):
        gid = str(f["properties"]["GEOID"])
        q_of[gid] = min(4, int((i / n) * 5))
    return q_of


def load_edges(city, net_type):
    """Returns {source_GEOID: [(target_GEOID, weight), ...]}, header row dropped."""
    with open(f"{DATA_DIR}/district_district_{net_type}_{city}_csv.json") as f:
        d = json.load(f)
    edges = {}
    for k, rows in d.items():
        if k == "district_source":
            continue
        edges[str(k)] = [(str(r["ID"]), float(r["Weight"])) for r in rows]
    return edges


def build_profile(q_of, edges, direction):
    """
    Returns a 5x5 matrix `mean_mat[own_q][partner_q]` = mean weighted
    connections per tract in own_q, to tracts in partner_q, for the given
    direction ("out": own tract is the source; "in": own tract is the target).
    Denominator for the mean is ALL tracts with a valid quantile in own_q
    (not just the ones that happen to have edges), so a tract with zero
    connections correctly pulls its group's mean down rather than being
    excluded from it.
    """
    sum_mat = np.zeros((5, 5))
    group_counts = np.zeros(5, dtype=int)
    for gid, q in q_of.items():
        group_counts[q] += 1

    if direction == "out":
        for src, lst in edges.items():
            q_src = q_of.get(src)
            if q_src is None:
                continue
            for tgt, w in lst:
                q_tgt = q_of.get(tgt)
                if q_tgt is None:
                    continue
                sum_mat[q_src][q_tgt] += w
    else:  # "in": invert the edge list - own tract is the target
        for src, lst in edges.items():
            q_src = q_of.get(src)
            if q_src is None:
                continue
            for tgt, w in lst:
                q_tgt = q_of.get(tgt)
                if q_tgt is None:
                    continue
                # relationship is symmetric in storage direction here: for
                # IN-relationships of the target tract, the partner quintile
                # is the SOURCE's quintile
                sum_mat[q_tgt][q_src] += w

    mean_mat = np.zeros((5, 5))
    for q in range(5):
        if group_counts[q] > 0:
            mean_mat[q] = sum_mat[q] / group_counts[q]
    return mean_mat


def draw_panel(ax, mean_mat, city_label, col_title=None):
    n_groups = 5
    bar_w = 0.14
    x = np.arange(n_groups)
    for partner_q in range(5):
        offsets = (partner_q - 2) * bar_w
        ax.bar(x + offsets, mean_mat[:, partner_q], width=bar_w,
               color=Q_COLORS[partner_q], edgecolor="#555", linewidth=0.3,
               label=f"Q{partner_q + 1}")
    ax.set_xticks(x)
    ax.set_xticklabels(Q_LABELS)
    ax.margins(x=0.02)
    # Column header (only passed in for the top row) - shared across the
    # whole column, not repeated per city, matching the reference figure.
    if col_title:
        ax.set_title(col_title, fontsize=15)
    # City name as an in-panel text label (not a subplot title), positioned
    # near the top of the axes - matches the reference's placement exactly.
    ax.text(0.5, 0.88, city_label, transform=ax.transAxes,
            ha="center", va="top", fontsize=13)


def make_figure(direction, label):
    fig, axes = plt.subplots(len(CITIES), 2, figsize=(14, 3.0 * len(CITIES)))

    legend_handles = [mpatches.Patch(facecolor=Q_COLORS[i], edgecolor="#555", label=f"Q{i + 1}") for i in range(5)]

    for row, city in enumerate(CITIES):
        q_of = load_quantiles(city)
        mob_edges = load_edges(city, "mobility")
        men_edges = load_edges(city, "mentions")
        mob_mat = build_profile(q_of, mob_edges, direction)
        men_mat = build_profile(q_of, men_edges, direction)

        ax_mob = axes[row][0]
        ax_men = axes[row][1]
        city_label = CITY_DISPLAY.get(city, city)
        draw_panel(ax_mob, mob_mat, city_label,
                   col_title=f"Mobility {label}-relationships" if row == 0 else None)
        draw_panel(ax_men, men_mat, city_label,
                   col_title=f"Mentions {label}-relationships" if row == 0 else None)
        if row == 0:
            ax_mob.legend(handles=legend_handles, title="INCOME QUANTILES\n(partner block)",
                          fontsize=8, title_fontsize=8, loc="upper right", ncol=1)

    # Shared axis labels for the whole figure, not per-subplot
    fig.text(0.015, 0.5, "Mean of Relations", va="center", rotation="vertical", fontsize=13)
    fig.text(0.5, 0.01, "Quantiles of Income", ha="center", fontsize=13)

    plt.tight_layout(rect=[0.03, 0.02, 1, 1])
    out = f"{OUT_DIR}/relationship_profiles_{direction}.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print("Saved:", out)


def main():
    make_figure("out", "Out")
    make_figure("in", "In")


if __name__ == "__main__":
    main()
