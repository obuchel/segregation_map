"""
In/Out-Relation chart (5 income quantiles), matching the original 6-quantile figure style.

Usage:
    python in_relation_chart.py mobility in
    python in_relation_chart.py mobility out
    python in_relation_chart.py mentions in
    python in_relation_chart.py mentions out

"in"  = for each tract, share of its OUTGOING weight going to each target quantile
        (grouped by the tract's own/source quantile).
"out" = for each tract, share of its INCOMING weight coming from each source quantile
        (grouped by the tract's own/target quantile).

Expects these files in the working directory (per city):
    features_<City>.json
    district_district_mobility_<City>_csv.json
    district_district_mentions_<City>_csv.json
"""

import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CITIES = ['Chicago', 'Dallas', 'Detroit', 'NewYork', 'Philadelphia']
N_QUANTILES = 5


def compute_relation_shares(edge_file_prefix, direction='in', by_city=False):
    """
    edge_file_prefix: 'mobility' or 'mentions'
    direction: 'in' (outgoing-weight shares, grouped by source tract's quantile)
               or 'out' (incoming-weight shares, grouped by target tract's quantile)
    by_city: if True, returns {city: 5x5 DataFrame} instead of one pooled DataFrame.

    Each 5x5 DataFrame: rows = the tract's own quantile, cols = the
    other side's quantile, values = mean share, averaged across tracts.
    """
    assert direction in ('in', 'out')
    all_shares = []

    for city in CITIES:
        feat = json.load(open(f'features_{city}.json'))
        edges = json.load(open(f'district_district_{edge_file_prefix}_{city}.csv.json'))

        df = pd.DataFrame([f['properties'] for f in feat['features']])
        df['Income_Quantile_5'] = pd.qcut(df['Income'], N_QUANTILES,
                                           labels=list(range(N_QUANTILES)))
        geoid_to_q = dict(zip(df['GEOID'], df['Income_Quantile_5']))

        if direction == 'in':
            # Outgoing weight per source tract, grouped by target quantile.
            for src, targets in edges.items():
                if src == 'district_source' or src not in geoid_to_q:
                    continue
                own_q = int(geoid_to_q[src])

                totals = {q: 0 for q in range(N_QUANTILES)}
                grand_total = 0
                for e in targets:
                    tgt = e['ID']
                    if tgt not in geoid_to_q:
                        continue
                    w = int(e['Weight'])
                    other_q = int(geoid_to_q[tgt])
                    totals[other_q] += w
                    grand_total += w

                if grand_total == 0:
                    continue
                for other_q, w in totals.items():
                    all_shares.append({'city': city, 'own_q': own_q,
                                        'other_q': other_q, 'share': w / grand_total})

        else:
            # Invert the edge list: incoming weight per target tract,
            # grouped by source quantile.
            incoming = {}  # target -> {source_q: weight}
            for src, targets in edges.items():
                if src == 'district_source' or src not in geoid_to_q:
                    continue
                src_q = int(geoid_to_q[src])
                for e in targets:
                    tgt = e['ID']
                    if tgt not in geoid_to_q:
                        continue
                    w = int(e['Weight'])
                    incoming.setdefault(tgt, {q: 0 for q in range(N_QUANTILES)})
                    incoming[tgt][src_q] += w

            for tgt, totals in incoming.items():
                own_q = int(geoid_to_q[tgt])
                grand_total = sum(totals.values())
                if grand_total == 0:
                    continue
                for other_q, w in totals.items():
                    all_shares.append({'city': city, 'own_q': own_q,
                                        'other_q': other_q, 'share': w / grand_total})

    shares_df = pd.DataFrame(all_shares)

    if by_city:
        out = {}
        for city in CITIES:
            city_df = shares_df[shares_df['city'] == city]
            result = city_df.groupby(['own_q', 'other_q'])['share'].mean().unstack()
            out[city] = result.reindex(index=range(N_QUANTILES), columns=range(N_QUANTILES))
        return out

    result = shares_df.groupby(['own_q', 'other_q'])['share'].mean().unstack()
    return result.reindex(index=range(N_QUANTILES), columns=range(N_QUANTILES))


def plot_in_relation(result, title, out_path):
    data = {src_q: result.loc[src_q].tolist() for src_q in result.index}

    n_groups = N_QUANTILES   # source quantile clusters
    n_bars = N_QUANTILES     # target quantile bars per cluster

    colors = ['#ca0020', '#f4a582', '#f7f7f7', '#92c5de', '#0571b0']  # RdBu-5

    fig, ax = plt.subplots(figsize=(13, 5.5))

    bar_width = 0.14
    group_gap = 0.9
    x_base = np.arange(n_groups) * (n_bars * bar_width + group_gap)

    for target_q in range(n_bars):
        heights = [data[src_q][target_q] for src_q in range(n_groups)]
        xpos = x_base + target_q * bar_width
        ax.bar(xpos, heights, width=bar_width, color=colors[target_q],
               edgecolor='#333333', linewidth=0.4)

    cluster_centers = x_base + (n_bars * bar_width) / 2 - bar_width / 2
    ax.set_xticks(cluster_centers)
    ax.set_xticklabels([f"Q{i}" for i in range(n_groups)], fontsize=15)

    ax.set_ylabel("Mean of Relations", fontsize=14)
    ax.set_title(title, fontsize=18, pad=15)

    ax.set_ylim(0, max(max(v) for v in data.values()) * 1.15)
    for spine in ax.spines.values():
        spine.set_color('black')
        spine.set_linewidth(1.2)

    ax.tick_params(axis='y', labelsize=11)
    ax.tick_params(axis='x', length=0)

    legend_handles = [mpatches.Circle((0, 0), radius=1, color=colors[i]) for i in range(n_bars)]
    legend = ax.legend(
        legend_handles, [f"Q{i}" for i in range(n_bars)],
        title="INCOME QUANTILES",
        loc='upper right',
        ncol=n_bars,
        frameon=True,
        facecolor='#1a1a1a',
        edgecolor='none',
        labelcolor='white',
        fontsize=11,
        title_fontsize=13,
        handletextpad=0.4,
        columnspacing=1.0,
        bbox_to_anchor=(0.98, 0.98),
        borderpad=0.8,
    )
    legend.get_title().set_color('white')
    legend.get_title().set_fontweight('bold')
    for text in legend.get_texts():
        text.set_fontweight('bold')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    kind = sys.argv[1] if len(sys.argv) > 1 else 'mobility'
    direction = sys.argv[2] if len(sys.argv) > 2 else 'in'
    per_city = (sys.argv[3] if len(sys.argv) > 3 else '') == 'percity'
    assert kind in ('mobility', 'mentions')
    assert direction in ('in', 'out')

    label = "In-Relation" if direction == 'in' else "Out-Relation"
    kind_label = "Mobility" if kind == 'mobility' else "Mentions"

    if per_city:
        results = compute_relation_shares(kind, direction, by_city=True)
        for city, result in results.items():
            print(f"--- {city} ---")
            print(result.round(4))
            title = f"{label} {kind_label} \u2014 {city}"
            out_path = f'{direction}_relation_{kind}_5q_{city}.png'
            plot_in_relation(result, title, out_path)
            print(f"Saved {out_path}")
    else:
        result = compute_relation_shares(kind, direction)
        print(result.round(4))
        title = f"{label} {kind_label}"
        out_path = f'{direction}_relation_{kind}_5q.png'
        plot_in_relation(result, title, out_path)
        print(f"Saved {out_path}")
