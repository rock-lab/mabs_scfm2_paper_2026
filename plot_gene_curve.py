#!/usr/bin/env python3
"""
Dose-response plot for one gene: guide depletion vs predicted strength, with
the fitted genome-wide-model curve, for one or more conditions.

Each condition contributes
  - its sgRNAs as points: Stage-1 posterior mean beta_e (+/- 1 SD) vs strength,
  - the class-weighted mean curve E[beta_e | s] of the Stage-2 posterior
    (P_flat*c + P_essential*f_dep(s) + P_growthadv*f_adv(s), averaged over
    draws) and its 95% band.
With --units log2fc the y axis is predicted log2FC at --generations instead
of beta_e (the same rescale that defines vulnerability):
    log2FC = alpha_l + beta_l*gamma + (generations - gamma) * beta_e.

Usage:
    python plot_gene_curve.py --gene <ORF> --condition LABEL SCREEN_DIR [COLOR] ... --output <file>

Example:
    python plot_gene_curve.py --gene MAB3648 \\
        --condition 7H9   example_out/7H9   '#262626' \\
        --condition SCFM2 example_out/SCFM2 '#D55E00' \\
        --units log2fc --output example_out/plots/MAB3648.pdf

SCREEN_DIR is a per-condition output directory as laid out by run_example.sh:
SCREEN_DIR/passaging/stage1_guides.tsv and
SCREEN_DIR/vulnerability/{posterior,gene_meta,vulnerability}_<LABEL>.*
"""

import os
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vulnerability_tools import (  # noqa: E402
    DEFAULT_GENERATIONS, mixture_curves, vulnerability_draws, load_posterior,
    gene_lookup, read_tsv,
)


DEFAULT_COLORS = ["#262626", "#D55E00", "#58508D", "#009988", "#0072B2"]


def load_condition(label, screen_dir, gene, generations, s_grid):
    vdir = os.path.join(screen_dir, "vulnerability")
    post, genes = load_posterior(os.path.join(vdir, f"posterior_{label}.npz"))
    gi = gene_lookup(genes, gene)
    full = genes[gi]
    meta = read_tsv(os.path.join(vdir, f"gene_meta_{label}.tsv")).set_index("gene").loc[full]
    table = read_tsv(os.path.join(vdir, f"vulnerability_{label}.tsv")).set_index("gene").loc[full]
    guides = read_tsv(os.path.join(screen_dir, "passaging", "stage1_guides.tsv"))
    guides = guides[guides["gene"] == full]

    curves = mixture_curves(post, gi, s_grid)
    x, y, yerr = guides["strength"].to_numpy(), guides["beta_e_mean"].to_numpy(), guides["beta_e_sd"].to_numpy()
    return {"full": full, "meta": meta, "table": table, "curves": curves,
            "x": x, "y": y, "yerr": yerr}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gene", required=True, help="Gene id ('ORF:name' or bare ORF).")
    ap.add_argument("--condition", nargs="+", action="append", required=True,
                    metavar="LABEL SCREEN_DIR [COLOR]",
                    help="One per condition: label, its output dir, optional color.")
    ap.add_argument("--units", choices=["beta_e", "log2fc"], default="log2fc")
    ap.add_argument("--generations", type=float, default=DEFAULT_GENERATIONS)
    ap.add_argument("--no_points", action="store_true", help="Hide the guide points.")
    ap.add_argument("--size", type=float, nargs=2, default=[2.4, 2.2], metavar=("W", "H"),
                    help="Figure size in inches.")
    ap.add_argument("--output", required=True, help="Output image (.pdf, .png, .svg).")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
    s_grid = np.linspace(0.0, 1.0, 101)
    fig, ax = plt.subplots(figsize=tuple(args.size))

    title = None
    for k, spec in enumerate(args.condition):
        if len(spec) not in (2, 3):
            raise SystemExit("--condition takes LABEL SCREEN_DIR [COLOR]")
        label, screen_dir = spec[0], spec[1]
        color = spec[2] if len(spec) == 3 else DEFAULT_COLORS[k % len(DEFAULT_COLORS)]
        d = load_condition(label, screen_dir, args.gene, args.generations, s_grid)
        title = title or d["full"]

        curves, y, yerr = d["curves"], d["y"], d["yerr"]
        if args.units == "log2fc":
            m = d["meta"]
            rescale = lambda b: vulnerability_draws(  # noqa: E731
                b, m["mean_alpha_l"], m["mean_beta_l"], m["mean_gamma"], args.generations)
            curves, y = rescale(curves), rescale(y)
            yerr = yerr * (args.generations - m["mean_gamma"])

        if not args.no_points:
            ax.errorbar(d["x"], y, yerr=yerr, fmt="o", ms=2, lw=0.4, color=color,
                        alpha=0.35, mec="none", zorder=1)
        lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
        ax.fill_between(s_grid, lo, hi, color=color, alpha=0.2, lw=0, zorder=2)
        V = d["table"]
        ax.plot(s_grid, curves.mean(axis=0), color=color, lw=1.2, zorder=3,
                label=f"{label}  V={V['vulnerability']:.2f} [{V['l_vulnerability']:.2f}, "
                      f"{V['u_vulnerability']:.2f}]")

    ax.axhline(0, color="0.6", lw=0.5, ls="--", zorder=0)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted sgRNA strength")
    ax.set_ylabel(f"Predicted log2FC ({args.generations:g} gen)" if args.units == "log2fc"
                  else "Depletion rate beta_e (log2FC / gen)")
    ax.set_title(title, fontsize=7)
    ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
