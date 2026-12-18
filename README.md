# Repository for the *M. abscessus* SCFM2 paper

Code accompanying Tornow et al., *Genome-scale vulnerability mapping reveals a
self-poisoning metabolic pathway and its cryptic bypass in Mycobacterium
abscessus* (submitted; see [Citation](#citation)).

Contents:

- [CRISPRi vulnerability model](#crispri-vulnerability-model): the two-stage
  Bayesian vulnerability model, differential vulnerability and functional
  enrichment, with an example dataset.

## Install

```bash
conda env create -f environment.yml
conda activate mabs_scfm2_paper_2026
```

Run everything with the environment activated (cmdstanpy then uses the
environment's CmdStan). With pip instead: `pip install -r requirements.txt`,
then `python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"` once.

## CRISPRi vulnerability model

The two-stage Bayesian CRISPRi vulnerability model, with helper code to run it
on your own screens and a small example dataset
([`example_data/`](example_data/)) to test the pipeline. The models are the two
Stan programs ([`model_passaging_twoline_v3.stan`](model_passaging_twoline_v3.stan),
[`model_genomewide_v1.stan`](model_genomewide_v1.stan)); equations, priors and
decision rules are in [`docs/MODEL.md`](docs/MODEL.md).

### Quick start

```bash
bash run_example.sh            # full analysis of the example, outputs in example_out/
FAST=1 bash run_example.sh     # short chains, for a quick test
```

Stage 1 fits one Stan model per gene and takes most of the time; set
`WORKERS` to the number of cores to use.

### Steps

Steps 0–2 run once per screen (shown for `7H9`; repeat for `SCFM2`).

**0. Normalize counts and flag usable data**

```bash
python prepare_counts.py \
    --metadata example_data/raw/metadata_7H9.csv \
    --library  example_data/raw/library.tsv \
    --flatline example_data/raw/flatline_calls_7H9.tsv \
    --output   example_out/7H9/counts_7H9.tsv.gz
```

Inputs:

- **count files**: tab-separated, sgRNA ID in the first column, one column of
  raw counts per replicate.
- **metadata** (CSV, one row per replicate column): `atc` (`plus`/`minus`),
  `generations`, `replicate`, `count_file`, `count_column`. A replicate label
  must name the same culture at every timepoint.
  `python prepare_counts.py --template metadata.csv` writes a template.
- **library** (TSV, one row per sgRNA): `ID`, `orfs` (`ORF:name`;
  non-targeting controls start with `Negative`), `Strength`, optional `size`.
  `Strength` is the predicted knockdown strength (0–1) from the model of
  Bosch, DeJesus et al., *Cell* 2021.
- **flatline calls** (optional TSV: `ID`, `inflection`) and an **exclusion
  list** (optional, `--exclude`).

**1. Stage 1: per-gene passaging fits**

```bash
python fit_passaging.py --counts example_out/7H9/counts_7H9.tsv.gz \
    --output_dir example_out/7H9/passaging --workers 8
```

Writes `stage1_guides.tsv` (each sgRNA's depletion rate β_e, mean and SD) and
`stage1_genes.tsv`. Interrupted runs resume; `--genes` fits a subset.

**2. Stage 2: genome-wide vulnerability model**

```bash
python fit_vulnerability.py --stage1_dir example_out/7H9/passaging \
    --output_dir example_out/7H9/vulnerability --label 7H9
```

Writes `vulnerability_7H9.tsv`: per gene, vulnerability (log2FC at 25
generations, with 95% HDI), class probabilities (`P_essential`, `P_flat`,
`P_growthadv`), `class_call` and `confidence`. Fit all genes of a screen in one
run.

**3. Differential vulnerability**

```bash
python delta_vulnerability.py \
    --dir_A example_out/7H9/vulnerability   --label_A 7H9 \
    --dir_B example_out/SCFM2/vulnerability --label_B SCFM2 \
    --output example_out/delta/delta_vulnerability_SCFM2_vs_7H9.tsv
```

`delta_vulnerability` = V_B − V_A (negative = more vulnerable in B);
`diff_vulnerable` marks genes whose 95% HDI excludes 0, with minimum
confidence ≥ 0.5 and |ΔV| ≥ 2.

**4. Functional-category enrichment**

```bash
python enrichment.py rnaseq --input example_data/rnaseq/DE_SCFM2_vs_7H9.tsv \
    --annotation example_data/annotation/mabs_module_categories_v12.txt \
    --exclude_category "Poorly characterized" \
    --output_prefix example_out/enrichment/rnaseq_SCFM2_vs_7H9

python enrichment.py delta --input example_out/delta/delta_vulnerability_SCFM2_vs_7H9.tsv \
    --annotation example_data/annotation/mabs_module_categories_v12.txt \
    --exclude_category "Poorly characterized" --label_A 7H9 --label_B SCFM2 \
    --output_prefix example_out/enrichment/delta_SCFM2_vs_7H9
```

The RNA-seq input is a DESeq2 table (`gene`, `log2FoldChange`, `padj`); the
RNA-seq processing is at https://github.com/nicolai-tornow/bac-rnaseq. The
annotation is `orf <TAB> category_id <TAB> category_name`.

**5. Plots**

```bash
python plot_gene_curve.py --gene MAB3648 \
    --condition 7H9 example_out/7H9 '#262626' \
    --condition SCFM2 example_out/SCFM2 '#D55E00' \
    --output example_out/plots/curve_MAB3648.pdf

python plot_enrichment.py \
    --left example_out/enrichment/rnaseq_SCFM2_vs_7H9_down.tsv \
    --right example_out/enrichment/rnaseq_SCFM2_vs_7H9_up.tsv \
    --left_label "down in SCFM2" --right_label "up in SCFM2" \
    --p_column pval --output example_out/plots/enrichment_rnaseq_SCFM2_vs_7H9.pdf
```

Every script takes `--help`.

### Your own data

Copy `run_example.sh`, point its CONFIG block at your metadata, library,
annotation and DE table, and run it.

## Citation

Tornow SN, et al. Genome-scale vulnerability mapping reveals a self-poisoning
metabolic pathway and its cryptic bypass in *Mycobacterium abscessus*
(submitted). See [`CITATION.cff`](CITATION.cff).

## License

GPL-3.0-or-later; see [`LICENSE`](LICENSE).
