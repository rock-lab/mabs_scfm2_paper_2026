#!/usr/bin/env python3
"""
Stage 1 — passaging model: per-gene Bayesian two-line fits on sgRNA counts.

For every gene in a long count table from prepare_counts.py, this fits
`model_passaging_twoline_v3.stan` (a negative-binomial model of the +ATc and
-ATc counts of every sgRNA at every generation; see docs/MODEL.md section 2)
and keeps, for every sgRNA, the posterior mean and standard deviation of its
exponential-phase depletion slope `beta_e`. Those per-guide summaries are the
only data the genome-wide Stage 2 model (fit_vulnerability.py) needs.

Genes are independent, so they are fit in parallel (--workers). Each gene's
summary is written as soon as it finishes, and re-running the command skips
genes that already have one, so an interrupted run can simply be restarted.

Usage:
    python fit_passaging.py --counts <counts.tsv[.gz]> --output_dir <dir> [OPTIONS]

Example:
    python fit_passaging.py \\
        --counts example_out/7H9/counts_7H9.tsv.gz \\
        --output_dir example_out/7H9/passaging \\
        --workers 8

Input (long format, one row per sgRNA x generation x replicate x ATc arm):
    ID           unique sgRNA id
    orfs         gene id the sgRNA targets, "ORF:name" (e.g. "MAB0001:dnaA")
    Strength     predicted knockdown strength of the sgRNA, in [0, 1]
    atc          "plus" (+ATc, CRISPRi induced) or "minus" (-ATc control)
    rep          replicate label
    generations  generations of growth at this timepoint
    data         normalized read count (integer; prepare_counts.py)
    GOOD         True if this sgRNA x generation passed QC
Rows with GOOD != True are dropped before fitting. A timepoint may have fewer
replicates than the others (a lost sample); the missing counts are masked out
of the likelihood.

Outputs (in --output_dir):
    genes/<gene>.tsv     per-gene summary, written as each gene finishes
    stage1_guides.tsv    all genes: one row per sgRNA
                         (gene, ID, strength, beta_e_mean, beta_e_sd,
                          alpha_l_mean, beta_l_mean, gamma_mean)
    stage1_genes.tsv     all genes: one row per gene
                         (gene, n_guides, mean_alpha_l, mean_beta_l,
                          mean_gamma, max_generation, sampler diagnostics)
stage1_guides.tsv + stage1_genes.tsv are the inputs to fit_vulnerability.py.
"""

import os
import sys
import json
import shutil
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STAN_FILE = os.path.join(SCRIPT_DIR, "model_passaging_twoline_v3.stan")

REQUIRED_COLUMNS = ["ID", "orfs", "Strength", "atc", "rep", "generations", "data", "GOOD"]

# Non-targeting / control "genes" are never fit.
CONTROL_GENE_NAMES = {"Empty", "Negative", "intergenic", "Intergenic", "empty", "negative"}

# Default sampling settings for Stage 1 (docs/MODEL.md section 2).
DEFAULT_CHAINS = 4
DEFAULT_WARMUP = 1000
DEFAULT_SAMPLING = 2000
DEFAULT_ADAPT_DELTA = 0.95
DEFAULT_MAX_TREEDEPTH = 12

RHAT_WARN = 1.05   # warn about genes whose beta_e split-R-hat exceeds this


def clean_gene_id(gene):
    """File-system-safe gene id: "MAB0001:dnaA" -> "MAB0001_dnaA"."""
    return str(gene).replace(":", "_").replace("/", "_")


def is_control(gene):
    return str(gene).split(":")[-1] in CONTROL_GENE_NAMES


def read_counts(path):
    df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"Count table {path} is missing required column(s): {missing}")
    df["GOOD"] = df["GOOD"].astype(str).str.strip().str.lower().isin(["true", "1"])
    df["atc"] = df["atc"].astype(str).str.strip().str.lower()
    bad_atc = set(df["atc"].unique()) - {"plus", "minus"}
    if bad_atc:
        raise SystemExit(f"Column 'atc' must be 'plus' or 'minus'; found {sorted(bad_atc)}")
    df["generations"] = df["generations"].astype(float)
    return df


def prepare_model_data(gene_df):
    """Build the Stan data dict for one gene from its rows of the count table.

    Cells are the unique
    (sgRNA, generation) pairs of GOOD rows, ordered by sgRNA then generation,
    and the counts of each cell are laid out as [cell, replicate] matrices for
    each arm, with as many replicate columns as the gene has replicates.

    A timepoint can have fewer replicates than the others (a lost sample):
    such entries are marked missing in the obs_minus / obs_plus masks and
    skipped by the likelihood (their placeholder count is never used).

    Returns (stan_data, guide_ids, n_missing) where guide_ids[j] is the sgRNA
    behind Stan index j+1 and n_missing counts the missing count entries.
    """
    raw = gene_df[gene_df["GOOD"]]
    if raw.empty:
        return None, [], 0

    guides = sorted(raw["ID"].unique())
    guide_to_idx = {g: i + 1 for i, g in enumerate(guides)}
    gens = sorted(raw["generations"].unique())
    gen_to_idx = {g: i + 1 for i, g in enumerate(gens)}
    # Replicates are indexed per arm: the -ATc and +ATc cultures are separate
    # lineages (the model has separate replicate offsets for each arm).
    reps = {arm: sorted(raw.loc[raw["atc"] == arm, "rep"].unique()) for arm in ("minus", "plus")}

    cells = (raw[["ID", "generations"]].drop_duplicates()
             .assign(_j=lambda d: d["ID"].map(guide_to_idx))
             .sort_values(["_j", "generations"]))
    cell_index = pd.MultiIndex.from_frame(cells[["ID", "generations"]])

    mats = {arm: (raw[raw["atc"] == arm]
                  .pivot_table(index=["ID", "generations"], columns="rep",
                               values="data", aggfunc="first")
                  .reindex(index=cell_index, columns=reps[arm]))
            for arm in ("minus", "plus")}
    n_missing = int(sum(m.isna().to_numpy().sum() for m in mats.values()))
    # Missing entries get a placeholder 0 that the masked likelihood ignores.
    counts = {arm: m.fillna(0).to_numpy().round().astype(int) for arm, m in mats.items()}
    observed = {arm: m.notna().to_numpy().astype(int) for arm, m in mats.items()}

    strength = (raw.groupby("ID")["Strength"].first()
                .reindex(guides).astype(float).to_numpy())

    stan_data = {
        "J": len(guides),
        "G": len(gens),
        "N_cells": len(cells),
        "R_minus": len(reps["minus"]),
        "R_plus": len(reps["plus"]),
        "counts_minus": counts["minus"].tolist(),
        "counts_plus": counts["plus"].tolist(),
        "obs_minus": observed["minus"].tolist(),
        "obs_plus": observed["plus"].tolist(),
        "cell_guide": cells["_j"].astype(int).tolist(),
        "cell_gen": cells["generations"].map(gen_to_idx).astype(int).tolist(),
        "cell_generation": cells["generations"].astype(float).tolist(),
        "guide_strength": strength.tolist(),
        "prior_only": 0,
    }
    return stan_data, guides, n_missing


def build_inits(stan_data, rng):
    """Per-chain initial values.

    Only the scalar entries are jittered (Gaussian noise
    with sd = max(10% of |value|, 0.01)); vector entries start at their base
    values.
    """
    J, G = stan_data["J"], stan_data["G"]
    base = {
        "mu_base": 7.0,
        "gen_effect_raw": [0.0] * G,
        "sigma_gen": 0.1,
        "guide_effect_raw": [0.0] * J,
        "sigma_guide": 0.1,
        "mu_alpha_l": 0.0,
        "sigma_alpha_l": 0.05,
        "alpha_l_raw": [0.0] * J,
        "mu_beta_l": 0.0,
        "sigma_beta_l": 0.05,
        "beta_l_raw": [0.0] * J,
        "mu_gamma_raw": 0.0,
        "sigma_gamma": 0.1,
        "gamma_raw": [0.0] * J,
        "beta_e_raw": [0.0] * J,
        "essentiality": 0.0,
        "sigma_be_base": 0.05,
        "sigma_be_scale": 0.1,
        "rep_effect_minus": [0.0] * stan_data["R_minus"],
        "rep_effect_plus": [0.0] * stan_data["R_plus"],
        "mu_log_phi_minus": 5.3,
        "mu_log_phi_plus": 5.3,
        "sigma_log_phi": 0.1,
        "log_phi_minus_raw": [0.0] * G,
        "log_phi_plus_raw": [0.0] * G,
    }
    out = {}
    for k, v in base.items():
        if isinstance(v, float):
            v = float(v + rng.normal(0.0, max(abs(v) * 0.1, 0.01)))
            # sigma_* are <lower=0> parameters; keep the jittered start inside.
            if k.startswith("sigma_"):
                v = abs(v)
        out[k] = v
    return out


def split_rhat(x):
    """Split-R-hat per parameter for draws shaped (draws, chains, params)."""
    n = x.shape[0] // 2
    halves = np.concatenate([x[:n], x[n:2 * n]], axis=1)       # (n, 2*chains, P)
    chain_means = halves.mean(axis=0)
    w = halves.var(axis=0, ddof=1).mean(axis=0)
    b = n * chain_means.var(axis=0, ddof=1)
    var_hat = (n - 1) / n * w + b / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(var_hat / w)


def summarize_gene(gene, guides, stan_data, draws, diagnostics):
    """Per-guide posterior summaries for one gene, plus the gene-level means of
    the lag-phase parameters (over all guides and draws)."""
    J = stan_data["J"]

    def cols(name):
        return draws[[f"{name}[{j}]" for j in range(1, J + 1)]].to_numpy()

    beta_e = cols("beta_e")
    alpha_l = cols("alpha_l")
    beta_l = cols("beta_l")
    gamma = cols("gamma")

    df = pd.DataFrame({
        "gene": gene,
        "ID": guides,
        "guide_idx": np.arange(1, J + 1),
        "strength": stan_data["guide_strength"],
        "beta_e_mean": beta_e.mean(axis=0),
        "beta_e_sd": beta_e.std(axis=0),
        "alpha_l_mean": alpha_l.mean(axis=0),
        "beta_l_mean": beta_l.mean(axis=0),
        "gamma_mean": gamma.mean(axis=0),
    })
    # Gene-level temporal means: the mean over all guides and all draws.
    df["mean_alpha_l"] = float(alpha_l.mean())
    df["mean_beta_l"] = float(beta_l.mean())
    df["mean_gamma"] = float(gamma.mean())
    df["max_generation"] = float(np.max(stan_data["cell_generation"]))
    for k, v in diagnostics.items():
        df[k] = v
    return df


def fit_one_gene(task):
    """Worker: fit one gene and write genes/<gene>.tsv. Returns (gene, status)."""
    (gene, gene_df, output_dir, exe_file, chains, parallel_chains, warmup,
     sampling, adapt_delta, max_treedepth, seed, keep_csv) = task
    import cmdstanpy
    cmdstanpy.disable_logging()

    out_path = os.path.join(output_dir, "genes", f"{clean_gene_id(gene)}.tsv")
    try:
        stan_data, guides, n_missing = prepare_model_data(gene_df)
    except ValueError as e:
        return gene, f"failed: {e}"
    if stan_data is None:
        return gene, "skipped: no usable rows"

    # Per-gene seed: reproducible, but different between genes.
    gene_seed = (seed + sum(map(ord, gene))) % (2**31 - 1)
    rng = np.random.default_rng(gene_seed)
    inits = [build_inits(stan_data, rng) for _ in range(chains)]

    csv_dir = os.path.join(output_dir, "cmdstan", clean_gene_id(gene))
    os.makedirs(csv_dir, exist_ok=True)
    try:
        model = cmdstanpy.CmdStanModel(exe_file=exe_file)
        fit = model.sample(
            data=stan_data,
            chains=chains,
            parallel_chains=parallel_chains,
            iter_warmup=warmup,
            iter_sampling=sampling,
            adapt_delta=adapt_delta,
            max_treedepth=max_treedepth,
            inits=inits,
            seed=gene_seed,
            output_dir=csv_dir,
            show_progress=False,
        )
        # Keep only the per-guide parameters (+ chain id for R-hat). With vars=
        # given, draws_pd returns just the listed columns, so "chain__" must be
        # requested explicitly.
        draws = fit.draws_pd(vars=["chain__", "beta_e", "alpha_l", "beta_l", "gamma"])
        divergent = int(np.sum(fit.divergences))
        be_cols = [c for c in draws.columns if c.startswith("beta_e[")]
        by_chain = np.stack([g[be_cols].to_numpy() for _, g in draws.groupby("chain__")], axis=1)
        max_rhat = float(np.nanmax(split_rhat(by_chain)))
        df = summarize_gene(gene, guides, stan_data, draws,
                            {"n_divergent": divergent, "max_rhat_beta_e": max_rhat,
                             "n_missing_obs": n_missing})
    except Exception as e:  # keep going; report at the end
        return gene, f"failed: {e}"
    finally:
        if not keep_csv:
            shutil.rmtree(csv_dir, ignore_errors=True)

    # Write atomically so a killed run never leaves a half-written summary.
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out_path), suffix=".tmp")
    os.close(fd)
    df.to_csv(tmp, sep="\t", index=False, float_format="%.6g")
    os.replace(tmp, out_path)
    if n_missing:
        return gene, f"ok ({n_missing} missing replicate counts masked)"
    return gene, "ok"


def combine(output_dir, genes):
    """Concatenate the per-gene summaries into stage1_guides.tsv / stage1_genes.tsv."""
    frames = []
    for gene in genes:
        p = os.path.join(output_dir, "genes", f"{clean_gene_id(gene)}.tsv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p, sep="\t"))
    if not frames:
        raise SystemExit("No per-gene Stage-1 summaries were produced.")
    allg = pd.concat(frames, ignore_index=True)

    guide_cols = ["gene", "ID", "guide_idx", "strength", "beta_e_mean", "beta_e_sd",
                  "alpha_l_mean", "beta_l_mean", "gamma_mean"]
    gene_cols = ["gene", "mean_alpha_l", "mean_beta_l", "mean_gamma",
                 "max_generation", "n_divergent", "max_rhat_beta_e", "n_missing_obs"]
    guides = allg[guide_cols].sort_values(["gene", "guide_idx"])
    genes_df = (allg.groupby("gene", sort=True)
                .agg(n_guides=("ID", "size"),
                     **{c: (c, "first") for c in gene_cols[1:]})
                .reset_index())

    guides.to_csv(os.path.join(output_dir, "stage1_guides.tsv"), sep="\t",
                  index=False, float_format="%.6g")
    genes_df.to_csv(os.path.join(output_dir, "stage1_genes.tsv"), sep="\t",
                    index=False, float_format="%.6g")
    return guides, genes_df


def parse_gene_filter(value):
    if not value:
        return None
    if os.path.exists(value):
        with open(value) as f:
            return [ln.split()[0] for ln in f if ln.strip() and not ln.startswith("#")]
    return [g.strip() for g in value.split(",") if g.strip()]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", required=True, help="Long count table from prepare_counts.py (TSV, may be .gz).")
    ap.add_argument("--output_dir", required=True, help="Directory for Stage-1 outputs.")
    ap.add_argument("--genes", default="",
                    help="Only fit these genes: comma-separated ids or a file with one per line. "
                         "Accepts full 'ORF:name' ids or bare ORFs.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Total CPU budget. Genes run in parallel, workers // parallel_chains at a time.")
    ap.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    ap.add_argument("--parallel_chains", type=int, default=DEFAULT_CHAINS)
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    ap.add_argument("--sampling", type=int, default=DEFAULT_SAMPLING)
    ap.add_argument("--adapt_delta", type=float, default=DEFAULT_ADAPT_DELTA)
    ap.add_argument("--max_treedepth", type=int, default=DEFAULT_MAX_TREEDEPTH)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--force", action="store_true", help="Refit genes that already have a summary.")
    ap.add_argument("--keep_csv", action="store_true", help="Keep the raw CmdStan CSV draws.")
    args = ap.parse_args()

    import cmdstanpy

    counts = read_counts(args.counts)
    all_genes = sorted(g for g in counts["orfs"].dropna().unique() if not is_control(g))
    wanted = parse_gene_filter(args.genes)
    if wanted is not None:
        wanted_set = set(wanted)
        genes = [g for g in all_genes if g in wanted_set or g.split(":")[0] in wanted_set]
        print(f"Gene filter: {len(genes)}/{len(all_genes)} genes", file=sys.stderr)
    else:
        genes = all_genes
    if not genes:
        raise SystemExit("No genes to fit.")

    os.makedirs(os.path.join(args.output_dir, "genes"), exist_ok=True)
    with open(os.path.join(args.output_dir, "stage1_settings.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, indent=2)

    todo = [g for g in genes if args.force or not os.path.exists(
        os.path.join(args.output_dir, "genes", f"{clean_gene_id(g)}.tsv"))]
    print(f"{len(genes)} genes; {len(genes) - len(todo)} already done; fitting {len(todo)}.",
          file=sys.stderr)

    if todo:
        # Compile once up front (STAN_THREADS is not needed for Stage 1).
        model = cmdstanpy.CmdStanModel(stan_file=STAN_FILE)
        exe_file = model.exe_file
        parallel_chains = max(1, min(args.parallel_chains, args.chains, args.workers))
        n_procs = max(1, args.workers // parallel_chains)
        by_gene = {g: d for g, d in counts[counts["orfs"].isin(todo)].groupby("orfs")}
        tasks = [(g, by_gene[g], args.output_dir, exe_file, args.chains, parallel_chains,
                  args.warmup, args.sampling, args.adapt_delta, args.max_treedepth,
                  args.seed, args.keep_csv) for g in todo]

        failures = []
        with ProcessPoolExecutor(max_workers=n_procs) as ex:
            futures = [ex.submit(fit_one_gene, t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                gene, status = fut.result()
                print(f"  [{i}/{len(tasks)}] {gene}: {status}", file=sys.stderr)
                if status.startswith("failed"):
                    failures.append((gene, status))
        if failures:
            print(f"WARNING: {len(failures)} gene(s) failed:", file=sys.stderr)
            for g, s in failures:
                print(f"    {g}: {s}", file=sys.stderr)

    # Assemble every gene of the count table that has a summary, so a run with
    # --genes (e.g. refitting a few genes) keeps the rest of the screen.
    guides, genes_df = combine(args.output_dir, all_genes)
    print(f"Stage 1: {len(genes_df)} genes, {len(guides)} guides -> "
          f"{os.path.join(args.output_dir, 'stage1_guides.tsv')}", file=sys.stderr)
    n_inc = int((genes_df["n_missing_obs"] > 0).sum())
    if n_inc:
        print(f"Note: {n_inc} gene(s) have timepoints with fewer replicates; the missing "
              f"counts were masked out of the likelihood (n_missing_obs in stage1_genes.tsv).",
              file=sys.stderr)
    n_div = int((genes_df["n_divergent"] > 0).sum())
    if n_div:
        print(f"Note: {n_div} gene(s) had divergent transitions (see stage1_genes.tsv).",
              file=sys.stderr)
    unmixed = genes_df[genes_df["max_rhat_beta_e"] > RHAT_WARN]
    if len(unmixed):
        print(f"WARNING: {len(unmixed)} gene(s) have beta_e R-hat > {RHAT_WARN} (chains disagree, "
              f"e.g. one chain stuck in a poor local mode): "
              f"{', '.join(unmixed['gene'].astype(str))}. Refit them with another --seed "
              f"(use --force with --genes); see max_rhat_beta_e in stage1_genes.tsv.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
