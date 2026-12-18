#!/usr/bin/env python3
"""
Step 0 — raw sgRNA counts -> the normalized, QC-flagged long count table that
fit_passaging.py reads.

For one screen (one passaging experiment), this
  1. reads every replicate listed in the metadata sheet from its count file,
  2. normalizes each replicate by TTR (trimmed total reads: scaled so that the
     fraction of non-zero sgRNAs times the 5%-trimmed mean of the non-zero
     counts is 1000),
  3. at each timepoint, rescales the -ATc replicates so that the median count
     of the non-targeting controls matches the +ATc replicates (negative-
     control normalization; the log2FC of non-targeting guides is then ~0),
  4. rounds to integers, and
  5. sets GOOD per sgRNA x timepoint (docs/MODEL.md section 2):
       size        sgRNA length <= --max_length (25), if the library gives `size`
       present     mean raw -ATc count at the first timepoint > --min_input (20)
       detectable  mean normalized +ATc count >= --lod (20); a guide's
                   timepoints are kept up to and including the first one below
                   the limit
       flatline    for guides listed in --flatline, timepoints at and after the
                   guide's inflection generation are dropped (optional)
       exclude     guides listed in --exclude are dropped (optional)
     GOOD = all of the above.

Usage:
    python prepare_counts.py --metadata <csv> --library <tsv> --output <tsv.gz> [OPTIONS]
    python prepare_counts.py --template metadata_template.csv

Example:
    python prepare_counts.py \\
        --metadata example_data/raw/metadata_7H9.csv \\
        --library example_data/raw/library_RLC39_example.tsv \\
        --flatline example_data/raw/flatline_calls_7H9.tsv \\
        --output example_out/7H9/counts_7H9.tsv.gz

Metadata CSV (one row per replicate column; paths relative to the CSV):
    atc           "plus" (+ATc) or "minus" (-ATc)
    generations   generations of growth at this timepoint
    replicate     replicate label; the same label at every timepoint must be the
                  same culture lineage (the model shares a replicate offset
                  across timepoints)
    count_file    tab-separated count file: first column the sgRNA ID, then one
                  column of counts per replicate (several replicates may share a file)
    count_column  the column of count_file holding this replicate

Library TSV (one row per sgRNA):
    ID        sgRNA id, as in the count files
    orfs      targeted gene, "ORF:name"; non-targeting controls start with
              "Negative" (see --negative_prefix)
    Strength  predicted knockdown strength, 0-1
    size      sgRNA length in nt (optional; enables the size filter)

Flatline TSV (optional): columns ID and inflection (generation of the
flatline transition), one row per guide called flat. Exclude list (optional):
one sgRNA ID per line.

Output: the long table (ID, orfs, Strength, atc, rep, generations, data, GOOD)
plus raw counts and the individual QC flags, one row per sgRNA x timepoint x
replicate x arm.
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.stats import trim_mean


METADATA_COLUMNS = ["atc", "generations", "replicate", "count_file", "count_column"]
LIBRARY_COLUMNS = ["ID", "orfs", "Strength"]

TEMPLATE = """atc,generations,replicate,count_file,count_column
minus,0.0,A,counts/P0_minus.txt,P0_minus_A
minus,0.0,B,counts/P0_minus.txt,P0_minus_B
plus,0.0,A,counts/P0_plus.txt,P0_plus_A
plus,0.0,B,counts/P0_plus.txt,P0_plus_B
minus,5.0,A,counts/P1_minus.txt,P1_minus_A
minus,5.0,B,counts/P1_minus.txt,P1_minus_B
plus,5.0,A,counts/P1_plus.txt,P1_plus_A
plus,5.0,B,counts/P1_plus.txt,P1_plus_B
"""


def ttr(x, target=1000.0, trim=0.05):
    """TTR (trimmed total reads) scaling of one replicate's counts."""
    x = np.asarray(x, dtype=float)
    nz = x[x > 0]
    if nz.size == 0:
        return x
    return x * target / (np.mean(x > 0) * trim_mean(nz, trim))


def read_metadata(path):
    meta = pd.read_csv(path, comment="#")
    missing = [c for c in METADATA_COLUMNS if c not in meta.columns]
    if missing:
        raise SystemExit(f"Metadata {path} is missing column(s): {missing}")
    meta["atc"] = meta["atc"].astype(str).str.strip().str.lower()
    bad = set(meta["atc"]) - {"plus", "minus"}
    if bad:
        raise SystemExit(f"Metadata 'atc' must be plus/minus; found {sorted(bad)}")
    meta["generations"] = meta["generations"].astype(float)
    meta["replicate"] = meta["replicate"].astype(str)
    base = os.path.dirname(os.path.abspath(path))
    meta["count_file"] = [p if os.path.isabs(p) else os.path.join(base, p) for p in meta["count_file"]]
    dup = meta.duplicated(["atc", "generations", "replicate"])
    if dup.any():
        raise SystemExit(f"Metadata has duplicate (atc, generations, replicate) rows:\n{meta[dup]}")
    for g, grp in meta.groupby("generations"):
        if set(grp["atc"]) != {"plus", "minus"}:
            raise SystemExit(f"Timepoint {g:g} needs both plus and minus samples; has {sorted(set(grp['atc']))}")
    return meta


def load_counts(meta, ids, is_neg):
    """(n_guides, n_rows_of_meta) raw count matrix aligned to `ids`. Library
    sgRNAs missing from a count file count as 0, except non-targeting
    controls: a missing control means the library and the count files do not
    match (e.g. counted against a different FASTA), which would silently
    corrupt the normalization, so it is an error."""
    cache = {}
    cols = []
    for _, r in meta.iterrows():
        if r["count_file"] not in cache:
            df = pd.read_csv(r["count_file"], sep="\t", comment="#")
            df = df.set_index(df.columns[0])
            if df.index.duplicated().any():
                raise SystemExit(f"{r['count_file']}: duplicate sgRNA ids")
            cache[r["count_file"]] = df
        df = cache[r["count_file"]]
        if r["count_column"] not in df.columns:
            raise SystemExit(f"{r['count_file']}: no column {r['count_column']!r} "
                             f"(columns: {list(df.columns)})")
        col = df[r["count_column"]].reindex(ids)
        neg_missing = int(col.isna().to_numpy()[is_neg].sum())
        if neg_missing:
            raise SystemExit(
                f"{r['count_file']}: {neg_missing} of the library's {int(is_neg.sum())} non-targeting "
                f"controls are missing. The library and the count files must use the same sgRNA IDs.")
        n_missing = int(col.isna().sum())
        if n_missing:
            print(f"  note: {n_missing} library sgRNAs absent from {os.path.basename(r['count_file'])}"
                  f":{r['count_column']}; counted as 0", file=sys.stderr)
        cols.append(col.fillna(0).to_numpy(dtype=float))
    return np.column_stack(cols)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", help="Metadata CSV (see above).")
    ap.add_argument("--library", help="Library TSV: ID, orfs, Strength [, size].")
    ap.add_argument("--output", help="Output long count table (TSV; .gz compresses).")
    ap.add_argument("--template", metavar="PATH", help="Write a metadata template CSV and exit.")
    ap.add_argument("--flatline", default="", help="Optional TSV of flat-lining guides: ID, inflection.")
    ap.add_argument("--exclude", default="", help="Optional file of sgRNA IDs to exclude (one per line).")
    ap.add_argument("--negative_prefix", default="Negative",
                    help="orfs prefix marking non-targeting controls (default: Negative).")
    ap.add_argument("--min_input", type=float, default=20.0,
                    help="'present' filter: mean raw -ATc count at the first timepoint must exceed this.")
    ap.add_argument("--lod", type=float, default=20.0,
                    help="Limit of detection on the mean normalized +ATc count.")
    ap.add_argument("--max_length", type=int, default=25, help="Maximum sgRNA length (needs library 'size').")
    args = ap.parse_args()

    if args.template:
        with open(args.template, "w") as f:
            f.write(TEMPLATE)
        print(f"wrote {args.template}")
        return
    if not (args.metadata and args.library and args.output):
        ap.error("--metadata, --library and --output are required (or use --template)")

    meta = read_metadata(args.metadata).sort_values(["generations", "atc", "replicate"]).reset_index(drop=True)
    lib = pd.read_csv(args.library, sep="\t", comment="#")
    missing = [c for c in LIBRARY_COLUMNS if c not in lib.columns]
    if missing:
        raise SystemExit(f"Library {args.library} is missing column(s): {missing}")
    if lib["ID"].duplicated().any():
        raise SystemExit("Library has duplicate sgRNA IDs.")
    ids = lib["ID"].tolist()
    is_neg = lib["orfs"].astype(str).str.startswith(args.negative_prefix).to_numpy()
    if not is_neg.any():
        raise SystemExit(f"No non-targeting controls (orfs starting with {args.negative_prefix!r}) in the library.")

    raw = load_counts(meta, ids, is_neg)                              # (guides, samples)
    norm = np.column_stack([ttr(raw[:, k]) for k in range(raw.shape[1])])

    gens = sorted(meta["generations"].unique())
    for g in gens:
        m = ((meta["generations"] == g) & (meta["atc"] == "minus")).to_numpy()
        p = ((meta["generations"] == g) & (meta["atc"] == "plus")).to_numpy()
        med_m = np.median(norm[np.ix_(is_neg, m)])
        med_p = np.median(norm[np.ix_(is_neg, p)])
        if med_p == 0 or med_m == 0:
            med_m, med_p = np.mean(norm[np.ix_(is_neg, m)]), np.mean(norm[np.ix_(is_neg, p)])
        norm[:, m] *= med_p / med_m
    norm_float = norm
    norm = np.round(norm).astype(int)

    # ---- QC ------------------------------------------------------------------
    n = len(ids)
    first = ((meta["generations"] == gens[0]) & (meta["atc"] == "minus")).to_numpy()
    present = raw[:, first].mean(axis=1) > args.min_input
    size_ok = (lib["size"].astype(int) <= args.max_length).to_numpy() if "size" in lib else np.ones(n, bool)
    exclude_ok = np.ones(n, bool)
    if args.exclude:
        with open(args.exclude) as f:
            bad_ids = {ln.split()[0] for ln in f if ln.strip() and not ln.startswith("#")}
        exclude_ok = ~lib["ID"].isin(bad_ids).to_numpy()

    # detectable[guide, timepoint]: keep up to and including the first timepoint
    # whose mean +ATc count is below the limit of detection.
    plus_mean = np.column_stack([
        norm_float[:, ((meta["generations"] == g) & (meta["atc"] == "plus")).to_numpy()].mean(axis=1)
        for g in gens])
    above = plus_mean >= args.lod
    first_below = np.where(above.all(axis=1), len(gens), above.argmin(axis=1))
    detectable = np.arange(len(gens))[None, :] <= first_below[:, None]

    inflection = np.full(n, np.inf)
    if args.flatline:
        fl = pd.read_csv(args.flatline, sep="\t", comment="#")
        if not {"ID", "inflection"} <= set(fl.columns):
            raise SystemExit("--flatline needs columns ID and inflection")
        inflection = lib["ID"].map(dict(zip(fl["ID"], fl["inflection"].astype(float)))).fillna(np.inf).to_numpy()

    # ---- long table ------------------------------------------------------------
    gen_index = {g: i for i, g in enumerate(gens)}
    frames = []
    for k, r in meta.iterrows():
        t = gen_index[r["generations"]]
        not_flat = r["generations"] < inflection
        good = size_ok & present & exclude_ok & detectable[:, t] & not_flat
        frames.append(pd.DataFrame({
            "ID": ids,
            "orfs": lib["orfs"].to_numpy(),
            "Strength": lib["Strength"].to_numpy(),
            "atc": r["atc"],
            "rep": r["replicate"],
            "generations": r["generations"],
            "data": norm[:, k],
            "raw": raw[:, k].astype(int),
            "passed_size": size_ok,
            "passed_present": present,
            "passed_exclude": exclude_ok,
            "detectable": detectable[:, t],
            "passed_flat": not_flat,
            "GOOD": good,
        }))
    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)

    targ = ~out["orfs"].astype(str).str.startswith(args.negative_prefix)
    print(f"{len(ids)} sgRNAs ({int(is_neg.sum())} non-targeting), {len(gens)} timepoints, "
          f"{len(meta)} samples -> {args.output}", file=sys.stderr)
    print(f"GOOD: {out.loc[targ, 'GOOD'].mean():.1%} of targeting sgRNA x sample rows "
          f"(present {present[~is_neg].mean():.1%}, size {size_ok[~is_neg].mean():.1%} of sgRNAs)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
