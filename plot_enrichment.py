#!/usr/bin/env python3
"""
Diverging dot plot of enriched functional categories for a two-direction
comparison (the two TSVs enrichment.py writes for one comparison).

Each category passing the display filter is one dot: x = log2 odds ratio,
mirrored to the left for the first table (e.g. "down" or "more vulnerable in
A") and to the right for the second; dot size = number of hit genes in the
category; color = direction. Infinite odds ratios (every background gene of
the category is a hit) are drawn just past the largest finite value and
marked with a triangle.

Suggested display filters:
  RNA-seq       --p_column pval --max_p 0.05 --min_abs_log2_or 2
  vulnerability --p_column padj --max_p 0.05 --min_abs_log2_or 2

Usage:
    python plot_enrichment.py --left <tsv> --right <tsv> --output <file> [OPTIONS]

Example:
    python plot_enrichment.py \\
        --left  example_out/enrichment/rnaseq_SCFM2_vs_7H9_down.tsv \\
        --right example_out/enrichment/rnaseq_SCFM2_vs_7H9_up.tsv \\
        --left_label "down in SCFM2" --right_label "up in SCFM2" \\
        --left_color '#262626' --right_color '#D55E00' \\
        --p_column pval --output example_out/plots/enrichment_rnaseq_SCFM2_vs_7H9.pdf
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path, p_column, max_p, min_abs_log2_or):
    df = pd.read_csv(path, sep="\t")
    keep = (df[p_column] < max_p) & (df["log2_oddsratio"].abs() > min_abs_log2_or) & (df["n_cat_query"] > 0)
    return df[keep].copy()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", required=True, help="Enrichment TSV drawn on the left (negative x).")
    ap.add_argument("--right", required=True, help="Enrichment TSV drawn on the right (positive x).")
    ap.add_argument("--left_label", default="left")
    ap.add_argument("--right_label", default="right")
    ap.add_argument("--left_color", default="#262626")
    ap.add_argument("--right_color", default="#D55E00")
    ap.add_argument("--p_column", choices=["pval", "padj"], default="padj")
    ap.add_argument("--max_p", type=float, default=0.05)
    ap.add_argument("--min_abs_log2_or", type=float, default=2.0)
    ap.add_argument("--title", default="")
    ap.add_argument("--panel_width", type=float, default=2.0,
                    help="Width of the data panel in inches (the label column is sized to fit).")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})

    L = load(args.left, args.p_column, args.max_p, args.min_abs_log2_or).assign(side=-1)
    R = load(args.right, args.p_column, args.max_p, args.min_abs_log2_or).assign(side=1)
    df = pd.concat([L, R], ignore_index=True)
    if df.empty:
        print(f"No categories pass {args.p_column} < {args.max_p} and "
              f"|log2 OR| > {args.min_abs_log2_or}; nothing to plot.")
        return

    finite = df["log2_oddsratio"].replace([np.inf, -np.inf], np.nan)
    cap = (np.nanmax(finite.abs()) if finite.notna().any() else args.min_abs_log2_or) + 1.0
    df["is_inf"] = ~np.isfinite(df["log2_oddsratio"])
    df["x"] = df["side"] * np.where(df["is_inf"], cap, df["log2_oddsratio"].abs())
    df = df.sort_values(["side", "x"], ascending=[True, True]).reset_index(drop=True)
    df["y"] = np.arange(len(df))[::-1]

    labels = [f"{c} ({n})" for c, n in zip(df["category"], df["n_cat_query"])]
    # Fixed-size data panel; the label column grows with the longest label
    # (~0.055 in per character at 7 pt), so long names never squeeze the panel.
    label_w = 0.15 + 0.055 * max(len(t) for t in labels)
    margin_b, margin_t, row_h = 0.55, 0.3, 0.16
    height = margin_b + margin_t + row_h * max(len(df), 3)
    width = label_w + args.panel_width + 0.15
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([label_w / width, margin_b / height,
                       args.panel_width / width, 1 - (margin_b + margin_t) / height])
    for side, color in ((-1, args.left_color), (1, args.right_color)):
        sub = df[df["side"] == side]
        for inf, marker in ((False, "o"), (True, ">" if side > 0 else "<")):
            s = sub[sub["is_inf"] == inf]
            ax.scatter(s["x"], s["y"], s=8 + 6 * s["n_cat_query"], color=color,
                       marker=marker, edgecolor="none", alpha=0.85)
    ax.set_yticks(df["y"])
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.axvline(0, color="0.6", lw=0.5)
    lim = cap + 0.5
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"log2 odds ratio\n\u2190 {args.left_label}  |  {args.right_label} \u2192")
    ax.set_title(args.title or f"{args.p_column} < {args.max_p:g}, |log2 OR| > {args.min_abs_log2_or:g}",
                 fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"wrote {args.output} ({len(df)} categories)")


if __name__ == "__main__":
    main()
