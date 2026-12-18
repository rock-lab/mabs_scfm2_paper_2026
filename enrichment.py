#!/usr/bin/env python3
"""
Functional-category over-representation (Fisher's exact test) among
differentially vulnerable genes or differentially expressed genes.

For each direction of a comparison, a hit list (the query) is tested against
the background of all tested genes, one category at a time, with a 2x2
Fisher's exact test:

                     in category    not in category
    query (hits)        a                 b
    background - query  c                 d

The test is one-sided for over-representation by default
(--alternative two-sided is available), p values are Benjamini-Hochberg
adjusted across the categories tested for that direction, and categories with
fewer than --min_set_size background genes are not tested.

Genes are matched to categories by ORF id with underscores ignored
(MAB_0001 == MAB0001; the "ORF:name" form is reduced to the ORF). Query and
background are both restricted to genes that appear in the annotation file, so
genes with no annotation at all never count as "not in category". An
--exclude_category (e.g. "Poorly characterized") is not tested,
but its genes stay in the background: the background is all tested, annotated
genes.

Modes:
  delta   query = diff_vulnerable genes from delta_vulnerability.py, split into
          more vulnerable in B (delta < 0) and more vulnerable in A (delta > 0).
  rnaseq  query = DE genes: padj < --max_padj and |log2FoldChange| >= --min_abs_lfc,
          split into up (log2FC > 0) and down (log2FC < 0). Input is a DESeq2-
          style table (gene, log2FoldChange, padj); background = genes with a
          non-missing padj.

Usage:
    python enrichment.py delta  --input <delta.tsv> --annotation <ann.txt> --output_prefix <p>
    python enrichment.py rnaseq --input <de.tsv>    --annotation <ann.txt> --output_prefix <p>

Examples:
    python enrichment.py rnaseq \\
        --input example_data/rnaseq/DE_SCFM2_vs_7H9.tsv \\
        --annotation example_data/annotation/mabs_module_categories_v12.txt \\
        --exclude_category "Poorly characterized" \\
        --output_prefix example_out/enrichment/rnaseq_SCFM2_vs_7H9

    python enrichment.py delta \\
        --input example_out/delta/delta_vulnerability_SCFM2_vs_7H9.tsv \\
        --annotation example_data/annotation/mabs_module_categories_v12.txt \\
        --exclude_category "Poorly characterized" \\
        --label_A 7H9 --label_B SCFM2 \\
        --output_prefix example_out/enrichment/delta_SCFM2_vs_7H9

Annotation file: tab-separated `orf <TAB> category_id <TAB> category_name`
(header line starting with "orf" and lines starting with "#" are skipped);
a gene may appear on several lines. Categories are keyed by category_name.

Output: one TSV per direction, <output_prefix>_<direction>.tsv, with
category, n_cat, n_cat_query, n_cat_notquery, n_notcat_query,
n_notcat_notquery, oddsratio, log2_oddsratio, pval, padj and query_genes (the
hit genes in the category, strongest effect first). Sorted by pval.
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def canon(orf):
    return str(orf).split(":")[0].replace("_", "")


def read_annotation(path):
    """{category_name: set(canonical ORFs)} from an orf/id/name annotation file."""
    cats = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "orf" or len(parts) < 3:
                continue
            orf, name = parts[0], parts[2].strip()
            cats.setdefault(name, set()).add(canon(orf))
    return cats


def bh_adjust(p):
    """Benjamini-Hochberg adjusted p values."""
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    adj = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


def class_enrichment(query, background, categories, alternative="greater",
                     min_set_size=2, exclude=(), labels=None, order=None):
    """Fisher test of every category for one query set. Categories in
    `exclude` are not tested, but their genes remain in the background.
    `labels` maps canonical ORF -> display name and `order` ranks the query
    genes (strongest first) for the query_genes column."""
    annotated = set().union(*categories.values()) if categories else set()
    background = set(background) & annotated
    query = set(query) & background
    notquery = background - query
    labels = labels or {}
    order = order or sorted(query)

    rows = []
    for cat, members in categories.items():
        if cat in exclude:
            continue
        in_bg = background & members
        if len(in_bg) < min_set_size:
            continue
        a = len(query & members)
        b = len(query) - a
        c = len(notquery & members)
        d = len(notquery) - c
        oddsratio, pval = fisher_exact([[a, c], [b, d]], alternative=alternative)
        hits = [labels.get(g, g) for g in order if g in members and g in query]
        rows.append([cat, len(in_bg), a, c, b, d, oddsratio, pval, ",".join(hits)])

    cols = ["category", "n_cat", "n_cat_query", "n_cat_notquery", "n_notcat_query",
            "n_notcat_notquery", "oddsratio", "pval", "query_genes"]
    df = pd.DataFrame(rows, columns=cols)
    with np.errstate(divide="ignore"):
        df.insert(df.columns.get_loc("pval"), "log2_oddsratio", np.log2(df["oddsratio"].astype(float)))
    df.insert(df.columns.get_loc("pval") + 1, "padj", bh_adjust(df["pval"]))
    return df.sort_values(["pval", "oddsratio"], ascending=[True, False]).reset_index(drop=True)


def gene_labels(df, gene_col, name_col):
    """canonical ORF -> display name (name if it differs from the ORF)."""
    out = {}
    for g, n in zip(df[gene_col], df[name_col] if name_col in df.columns else df[gene_col]):
        c = canon(g)
        out[c] = str(n) if pd.notna(n) and str(n).strip() else c
    return out


def query_sets_delta(df, args):
    df = df.dropna(subset=["delta_vulnerability"])
    hit = df["diff_vulnerable"].astype(str).str.lower().isin(["true", "1"])
    background = set(df["gene"].map(canon))
    labels = gene_labels(df, "gene", "name")
    B = df[hit & (df["delta_vulnerability"] < 0)].sort_values("delta_vulnerability")
    A = df[hit & (df["delta_vulnerability"] > 0)].sort_values("delta_vulnerability", ascending=False)
    return background, labels, {
        f"more_vulnerable_in_{args.label_B}": list(B["gene"].map(canon)),
        f"more_vulnerable_in_{args.label_A}": list(A["gene"].map(canon)),
    }


def query_sets_rnaseq(df, args):
    df = df.copy()
    df[args.padj_col] = pd.to_numeric(df[args.padj_col], errors="coerce")
    df[args.lfc_col] = pd.to_numeric(df[args.lfc_col], errors="coerce")
    df = df.dropna(subset=[args.padj_col, args.lfc_col])
    sig = (df[args.padj_col] < args.max_padj) & (df[args.lfc_col].abs() >= args.min_abs_lfc)
    background = set(df[args.gene_col].map(canon))
    labels = gene_labels(df, args.gene_col, args.name_col)
    up = df[sig & (df[args.lfc_col] > 0)].sort_values(args.lfc_col, ascending=False)
    down = df[sig & (df[args.lfc_col] < 0)].sort_values(args.lfc_col)
    return background, labels, {
        "up": list(up[args.gene_col].map(canon)),
        "down": list(down[args.gene_col].map(canon)),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["delta", "rnaseq"])
    ap.add_argument("--input", required=True, help="delta_vulnerability TSV or DE table (TSV/CSV).")
    ap.add_argument("--annotation", required=True, help="orf/category_id/category_name file.")
    ap.add_argument("--output_prefix", required=True)
    ap.add_argument("--exclude_category", action="append", default=[],
                    help="Category name not to test (repeatable); its genes stay in the background.")
    ap.add_argument("--alternative", choices=["greater", "two-sided"], default="greater",
                    help="Fisher test sidedness (greater = over-representation).")
    ap.add_argument("--min_set_size", type=int, default=2,
                    help="Minimum number of background genes for a category to be tested.")
    # delta mode
    ap.add_argument("--label_A", default="A", help="[delta] name of the reference condition.")
    ap.add_argument("--label_B", default="B", help="[delta] name of the test condition.")
    # rnaseq mode
    ap.add_argument("--max_padj", type=float, default=0.05, help="[rnaseq] padj < this.")
    ap.add_argument("--min_abs_lfc", type=float, default=2.0, help="[rnaseq] |log2FC| >= this.")
    ap.add_argument("--gene_col", default="gene")
    ap.add_argument("--name_col", default="gene_symbol")
    ap.add_argument("--lfc_col", default="log2FoldChange")
    ap.add_argument("--padj_col", default="padj")
    args = ap.parse_args()

    sep = "," if args.input.endswith(".csv") else "\t"
    df = pd.read_csv(args.input, sep=sep, comment="#", low_memory=False)
    categories = read_annotation(args.annotation)
    unknown = set(args.exclude_category) - set(categories)
    if unknown:
        raise SystemExit(f"--exclude_category not in the annotation: {sorted(unknown)}")
    if args.mode == "delta":
        background, labels, queries = query_sets_delta(df, args)
    else:
        background, labels, queries = query_sets_rnaseq(df, args)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)
    for direction, query in queries.items():
        res = class_enrichment(query, background, categories, alternative=args.alternative,
                               min_set_size=args.min_set_size,
                               exclude=set(args.exclude_category), labels=labels, order=query)
        out = f"{args.output_prefix}_{direction}.tsv"
        res.to_csv(out, sep="\t", index=False, float_format="%.6g")
        n_sig = int((res["padj"] < 0.05).sum())
        print(f"  {direction}: {len(query)} hits, {len(res)} categories tested, "
              f"{n_sig} with padj < 0.05 -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
