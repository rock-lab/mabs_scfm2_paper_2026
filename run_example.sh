#!/usr/bin/env bash
# =============================================================================
# run_example.sh — the runbook.
#
# Runs the WHOLE vulnerability analysis on the shipped example dataset: for
# each screen (7H9, SCFM2) raw counts -> normalized, QC-flagged count table ->
# Stage-1 passaging fits -> genome-wide Stage-2 vulnerability model; then the
# differential vulnerability between
# the two screens, functional-category enrichment (CRISPR + RNA-seq) and a
# few plots. Every step is a discrete Python script you can also run by hand;
# this file just calls them in order.
#
# USE IT AS A TEMPLATE FOR YOUR OWN DATA:
#   1. Copy this file (e.g. `run_myproject.sh`).
#   2. Edit the CONFIG block: per screen a LABEL, a metadata sheet and
#      (optionally) a flatline-call file; the shared sgRNA library; the
#      annotation and RNA-seq table. File formats: example_data/README.md and
#      `python prepare_counts.py --help`.
#   3. Run it: `bash run_myproject.sh`.
#
# Requires a CmdStan toolchain (cmdstanpy). Run from the repo root.
#
# Runtime: Stage 1 is the expensive step (one Stan fit per gene). Measured on
# a 32-core workstation with WORKERS=24: FAST=1 took ~20 min per screen; the
# default settings are roughly 5x that (1-2 h per screen). Stage 2 on the
# example takes under a minute. FAST=1 is a smoke test only (fewer
# iterations).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

# ============================ CONFIG (edit me) ===============================
PY="${PYTHON:-python}"                 # python interpreter (override: PYTHON=...)
OUTDIR="${OUTDIR:-example_out}"        # where all outputs go
WORKERS="${WORKERS:-8}"                # CPU budget for Stage 1 (genes in parallel)
THREADS_PER_CHAIN="${THREADS_PER_CHAIN:-2}"  # Stage 2 reduce_sum threads (x 4 chains)
FAST="${FAST:-0}"                      # 1 = short chains for a smoke test

# One entry per screen: LABEL, metadata sheet (one row per replicate column of
# the raw count files) and flatline calls ("" if none). The first screen is the
# reference (A) of the comparison, the second the test condition (B).
SCREEN_A="7H9";   META_A="example_data/raw/metadata_7H9.csv";   FLAT_A="example_data/raw/flatline_calls_7H9.tsv";   COLOR_A="#262626"
SCREEN_B="SCFM2"; META_B="example_data/raw/metadata_SCFM2.csv"; FLAT_B="example_data/raw/flatline_calls_SCFM2.tsv"; COLOR_B="#D55E00"
LIBRARY="example_data/raw/library.tsv"   # sgRNA ID, orfs, Strength, size

ANNOTATION="example_data/annotation/mabs_module_categories_v12.txt"
EXCLUDE_CATEGORY="Poorly characterized"
RNASEQ_DE="example_data/rnaseq/DE_SCFM2_vs_7H9.tsv"   # DESeq2 table, B vs A

PLOT_GENES=(MAB3648 MAB2639c MAB0813c MAB3498c)
# =============================================================================

if [ "$FAST" = "1" ]; then
  echo ">>> FAST=1: short chains — a smoke test only, not the default settings"
  S1_ITER=(--warmup 300 --sampling 300)
  S2_ITER=(--warmup 300 --sampling 300)
else
  S1_ITER=()
  S2_ITER=()
fi

mkdir -p "$OUTDIR"

# --- per-screen chain: raw counts -> count table -> Stage 1 -> Stage 2 ---------
run_screen () {
  local label="$1" meta="$2" flat="$3" d="$OUTDIR/$1"
  local flat_arg=()
  [ -n "$flat" ] && flat_arg=(--flatline "$flat")

  echo ">>> [$label] step 1/3  normalize raw counts + QC flags"
  "$PY" prepare_counts.py --metadata "$meta" --library "$LIBRARY" "${flat_arg[@]}" \
        --output "$d/counts_$label.tsv.gz"

  echo ">>> [$label] step 2/3  Stage 1: per-gene two-line passaging fits (Stan)"
  "$PY" fit_passaging.py --counts "$d/counts_$label.tsv.gz" --output_dir "$d/passaging" \
        --workers "$WORKERS" "${S1_ITER[@]}"

  echo ">>> [$label] step 3/3  Stage 2: genome-wide 3-class vulnerability model (Stan)"
  "$PY" fit_vulnerability.py --stage1_dir "$d/passaging" --output_dir "$d/vulnerability" \
        --label "$label" --threads_per_chain "$THREADS_PER_CHAIN" "${S2_ITER[@]}"
}

run_screen "$SCREEN_A" "$META_A" "$FLAT_A"
run_screen "$SCREEN_B" "$META_B" "$FLAT_B"

# --- comparison: B vs A -------------------------------------------------------
CMP="${SCREEN_B}_vs_${SCREEN_A}"
DELTA="$OUTDIR/delta/delta_vulnerability_${CMP}.tsv"

echo ">>> [compare] step 1/4  differential vulnerability (posterior draws)"
"$PY" delta_vulnerability.py \
      --dir_A "$OUTDIR/$SCREEN_A/vulnerability" --label_A "$SCREEN_A" \
      --dir_B "$OUTDIR/$SCREEN_B/vulnerability" --label_B "$SCREEN_B" \
      --output "$DELTA"

echo ">>> [compare] step 2/4  category enrichment of differentially vulnerable genes"
# With only 20 example genes this table is a demonstration of the step, not a
# meaningful enrichment; run it on a full-library delta table.
"$PY" enrichment.py delta --input "$DELTA" --annotation "$ANNOTATION" \
      --exclude_category "$EXCLUDE_CATEGORY" \
      --label_A "$SCREEN_A" --label_B "$SCREEN_B" \
      --output_prefix "$OUTDIR/enrichment/delta_${CMP}"

echo ">>> [compare] step 3/4  category enrichment of RNA-seq DE genes"
"$PY" enrichment.py rnaseq --input "$RNASEQ_DE" --annotation "$ANNOTATION" \
      --exclude_category "$EXCLUDE_CATEGORY" \
      --max_padj 0.05 --min_abs_lfc 2 \
      --output_prefix "$OUTDIR/enrichment/rnaseq_${CMP}"

echo ">>> [compare] step 4/4  plots"
"$PY" plot_enrichment.py \
      --left  "$OUTDIR/enrichment/rnaseq_${CMP}_down.tsv" \
      --right "$OUTDIR/enrichment/rnaseq_${CMP}_up.tsv" \
      --left_label "down in $SCREEN_B" --right_label "up in $SCREEN_B" \
      --left_color "$COLOR_A" --right_color "$COLOR_B" \
      --p_column pval --max_p 0.05 --min_abs_log2_or 2 \
      --output "$OUTDIR/plots/enrichment_rnaseq_${CMP}.pdf"
for g in "${PLOT_GENES[@]}"; do
  "$PY" plot_gene_curve.py --gene "$g" \
        --condition "$SCREEN_A" "$OUTDIR/$SCREEN_A" "$COLOR_A" \
        --condition "$SCREEN_B" "$OUTDIR/$SCREEN_B" "$COLOR_B" \
        --units log2fc --output "$OUTDIR/plots/curve_${g}.pdf"
done

echo
echo "Done. Outputs in $OUTDIR/:"
echo "  <screen>/counts_<screen>.tsv.gz                   normalized, QC-flagged counts"
echo "  <screen>/passaging/stage1_{guides,genes}.tsv     Stage-1 per-guide summaries"
echo "  <screen>/vulnerability/vulnerability_<screen>.tsv per-gene vulnerability table"
echo "  delta/delta_vulnerability_${CMP}.tsv              differential vulnerability"
echo "  enrichment/                                       category enrichment tables"
echo "  plots/                                            dose-response + enrichment plots"
