# The vulnerability model

Method and equations reference for the CRISPRi vulnerability pipeline:
count normalization and QC, the passaging
model `twoline_v3`, the genome-wide vulnerability model `genomewide_v1`,
differential vulnerability and functional enrichment. Every equation below is
transcribed from the Stan programs and the Python in this repository, and file
references are given so the math can be checked against the code.

Contents:

1. [Overview](#1-overview)
2. [Stage 1: the passaging model](#2-stage-1-the-passaging-model) (2.1 [Count normalization and QC](#21-count-normalization-and-qc))
3. [Stage 2: the genome-wide dose-response mixture](#3-stage-2-the-genome-wide-dose-response-mixture)
4. [Vulnerability, class calls and confidence](#4-vulnerability-class-calls-and-confidence)
5. [Differential vulnerability](#5-differential-vulnerability)
6. [Functional-category enrichment](#6-functional-category-enrichment)

Notation: *j* indexes sgRNAs (guides), *g* genes, *t* generations, *r*
replicates. *s*ⱼ ∈ [0, 1] is guide *j*'s predicted knockdown strength, from the
sgRNA strength model of Bosch, DeJesus et al., *Cell* 2021. log2FC
is +ATc over −ATc.

---

## 1. Overview

A gene's **vulnerability** V is the model-predicted sgRNA depletion (log2FC)
after 25 generations, averaged over the whole range of predicted sgRNA
strength. More negative = more vulnerable. It is estimated in two stages, which
separate time from dose:

```
raw counts ──Step 0──▶ normalized counts + GOOD flags
counts ──Stage 1 (per gene)──▶ per-guide depletion rate β_e (mean, SD)
                                   + gene-level lag parameters ᾱ_l, β̄_l, γ̄
β_e, SD, strength ──Stage 2 (one fit, all genes)──▶ per-gene dose-response
                                   curve, class probabilities, vulnerability_dr
vulnerability_dr, ᾱ_l, β̄_l, γ̄ ──▶ V = log2FC at 25 generations
```

| Step | Script | Stan model |
|------|--------|------------|
| Normalization + QC | `prepare_counts.py` | — |
| Stage 1 | `fit_passaging.py` | `model_passaging_twoline_v3.stan` |
| Stage 2 + V | `fit_vulnerability.py` | `model_genomewide_v1.stan` |
| ΔV | `delta_vulnerability.py` | — |
| Enrichment | `enrichment.py` | — |

## 2. Stage 1: the passaging model

`model_passaging_twoline_v3.stan`, fit **separately for every gene** on the
counts of that gene's sgRNAs (rows with `GOOD == True`). It works directly on
counts rather than on precomputed fold changes.

**Likelihood.** For each cell (guide *j*, generation *t*) and each replicate *r*
observed at that timepoint (missing replicates are masked out):

```
counts_minus[j,t,r] ~ NegBinomial2_log( η⁻[j,t] + ρ⁻_r , φ⁻_t )
counts_plus [j,t,r] ~ NegBinomial2_log( η⁺[j,t] + ρ⁺_r , φ⁺_t )

η⁻[j,t] = μ_base + gen_effect_t + guide_effect_j
η⁺[j,t] = η⁻[j,t] + log(2) · log2FC_j(t)
```

Both η are clipped to [−7, 28]. The −ATc arm is the baseline abundance; the
+ATc arm adds the guide's log2 fold change, a **two-line** function of
generations:

```
log2FC_j(t) = α_l,j + β_l,j · t                               t ≤ γ_j   (lag)
            = α_l,j + β_l,j · γ_j + β_e,j · (t − γ_j)          t > γ_j   (depletion)
```

**Priors** (N⁺ = half-normal on a `<lower=0>` parameter):

| Parameter | Prior |
|-----------|-------|
| μ_base | N(7, 1) |
| gen_effect_t = σ_gen · z_t | σ_gen ~ N⁺(0, 0.5), z ~ N(0, 1) |
| guide_effect_j = σ_guide · z_j | σ_guide ~ N⁺(0, 0.3) |
| α_l,j = μ_α + σ_α · z_j | μ_α ~ N(0, 0.2), σ_α ~ N⁺(0, 0.2) |
| β_l,j = μ_β + σ_β · z_j | μ_β ~ N(0, 0.2), σ_β ~ N⁺(0, 0.1) |
| γ_j = softplus(μ_γ + σ_γ · z_j) | μ_γ ~ N(log(t_min + (t_max − t_min)/8), 0.5), σ_γ ~ N⁺(0, 0.2) |
| ρ⁻_r, ρ⁺_r (replicate offsets) | N(0, 0.05) |
| φ_t = exp(μ_logφ + σ_logφ · z_t) + 10⁻⁸, per arm | μ_logφ ~ N(5.3, 0.5), σ_logφ ~ Exp(5) |

**Strength-informed depletion slope.** β_e is non-centered and shrunk toward a
gene-level strength response through the origin:

```
β_e,j  = −s_j · essentiality + σ_be,j · z_j ,     z_j ~ N(0, 1)
σ_be,j = σ_be_base + s_j · σ_be_scale

essentiality ~ N(0, 2)        (> 0 depleting, < 0 growth advantage)
σ_be_base    ~ N⁺(0, 0.1)
σ_be_scale   ~ N⁺(0, 0.5)
```

Weak guides (s ≈ 0) are held near zero; strong guides have more room. This
bounds the posterior SD of strong guides whose counts hit the detection floor
early, which an independent wide prior would otherwise inflate.

**Sampling (defaults).** 4 chains × (1,000 warmup + 2,000 sampling), adapt_delta
0.95, max_treedepth 12 (`fit_passaging.py` defaults).

**Carried forward to Stage 2** (`stage1_guides.tsv`, `stage1_genes.tsv`):

- per guide: posterior mean and SD of β_e,j, and s_j;
- per gene: ᾱ_l, β̄_l, γ̄, the means of α_l, β_l, γ over all guides and draws.

### 2.1 Count normalization and QC

`prepare_counts.py` produces the counts and the `GOOD` flags that Stage 1
reads. For each replicate *k* of each sample (raw counts x₁…x_n over the
library's sgRNAs):

```
TTR:  x'_i = x_i · 1000 / ( f_k · m_k )
      f_k = fraction of sgRNAs with x > 0
      m_k = 5%-trimmed mean of the non-zero counts
```

Then, at each timepoint, the −ATc replicates are rescaled so the non-targeting
controls agree between arms:

```
x'_minus ← x'_minus · median(controls, +ATc) / median(controls, −ATc)
```

(medians pooled over the replicates of each arm; means are used if a median is
0), and all values are rounded to integers. The log2FC of a non-targeting
guide is therefore ≈ 0 at every timepoint, and the model's log2FC is relative
to the controls.

`GOOD` for sgRNA *j* at timepoint *t* is the AND of:

| Filter | Rule |
|--------|------|
| size | sgRNA length ≤ 25 nt |
| present | mean **raw** −ATc count at the first timepoint > 20 |
| detectable | mean **normalized** +ATc count ≥ 20; timepoints are kept up to and including the first one below the limit, and dropped after it |
| flatline | for guides called flat-lining (an input), timepoints with generation ≥ the guide's inflection are dropped |
| exclude | guides on an exclusion list (an input) are dropped |

Flatline calls (guides whose depletion plateaus) and the exclusion list are
optional inputs.

## 3. Stage 2: the genome-wide dose-response mixture

`model_genomewide_v1.stan`, **one fit over all genes**. Data per guide: the
Stage-1 posterior mean b_j = E[β_e,j], its posterior SD se_j (entered as known
measurement error; floored at 10⁻⁴ in Python and 10⁻³ in Stan) and the strength s_j.

**Dose-response curve.** A logistic in strength rescaled to pass through fixed
endpoints, f(0) = L0 and f(1) = L1:

```
f(s; L0, L1, H, M) = L0 + (L1 − L0) · [σ(H(s − M)) − σ(−HM)] / [σ(H(1 − M)) − σ(−HM)]
```

(σ = inverse logit; linear in *s* if the denominator is < 10⁻¹⁰.)

**Three classes per gene**, with the class marginalized:

| Class | Expected β_e at strength s | Residual scale σ_local |
|-------|----------------------------|------------------------|
| flat (unaffected) | c_g | 0.02 |
| depleting | f(s; L0_dep,g, L1_dep,g, H_g, M_g), L1_dep = L0_dep − δ_dep | 0.02 + σ_dep_scale · \|f − L0_dep\| |
| growth advantage | f(s; L0_adv,g, L1_adv,g, H_g, M_g), L1_adv = L0_adv + δ_adv | 0.02 + σ_adv_scale · \|f − L0_adv\| |

Writing the strong-end value as the weak-end value minus (depleting) or plus
(growth advantage) a non-negative offset δ ≥ 0.06 makes every posterior draw
monotone in strength. H and M are shared by the two curved classes of a gene.

**Likelihood.**

```
p(b_g | θ) = Σ_k π_k Π_j StudentT( b_j | ν = 5, μ_k(s_j), sqrt(se_j² + σ_local,k(s_j)²) )
```

The Student-t(5) limits the influence of outlying guides. The residual floor
0.02 is the same for all classes, so a curved class cannot fit tighter than the
flat class at low strength and absorb flat genes.

**Priors.**

| Parameter | Support | Prior |
|-----------|---------|-------|
| π (flat, depleting, growth adv.) | simplex | Dirichlet(70, 25, 5) |
| σ_dep_scale | ≥ 0 | N⁺(0, 0.3) |
| σ_adv_scale | ≥ 0 | N⁺(0, 0.15) |
| c_g | [−0.3, 0.3] | N(0, 0.1) |
| L0_dep,g | [−0.5, 0.01] | N(0, 0.03) |
| L0_adv,g | [−0.01, 0.5] | N(0, 0.1) |
| δ_dep,g, δ_adv,g | [0.06, 2.01] | N(0.30, 0.45) |
| H_g | [0, 50] | N(10, 5) |
| M_g | [0, 1] | Beta(2, 2) |

The mixture weights π are shared by the whole genome, which is why Stage 2
must be fit on the full library: a gene subset (like the example) runs, but
its class probabilities differ from a genome-wide fit.

**Generated quantities, per draw.** Class probabilities given the draw's
parameters,

```
P_k,g = π_k L_k,g / Σ_k' π_k' L_k',g      (L_k,g = class-k likelihood of gene g's guides)
```

reported as `P_flat`, `P_essential` (depleting), `P_growthadv`; and the
class-weighted strength-averaged depletion rate (50-point midpoint rule,
s_m = (m − 0.5)/50):

```
vulnerability_dr_g = P_flat · c_g
                   + P_essential · (1/50) Σ_m f(s_m; L0_dep, L1_dep, H, M)
                   + P_growthadv · (1/50) Σ_m f(s_m; L0_adv, L1_adv, H, M)
```

**Sampling (defaults).** 4 chains × (1,000 warmup + 1,000 sampling), adapt_delta
0.95, max_treedepth 10 (`fit_vulnerability.py` defaults). The likelihood uses
`reduce_sum`, so the model is compiled with `STAN_THREADS`.

## 4. Vulnerability, class calls and confidence

Computed in `fit_vulnerability.py` (`compute_results`).

**Vulnerability.** For each posterior draw, the strength-averaged depletion
rate is converted to a log2FC at G = 25 generations through the gene's Stage-1
lag parameters:

```
V_g = ᾱ_l,g + β̄_l,g · γ̄_g + (G − γ̄_g) · vulnerability_dr_g
```

`vulnerability` is the posterior mean of V; `l_vulnerability` /
`u_vulnerability` bound its 95% highest-density interval (the shortest interval
holding 95% of the draws). ᾱ_l, β̄_l, γ̄ enter as point values, so the HDI
reflects Stage-2 uncertainty in the dose-response, not Stage-1 uncertainty in
the lag phase.

**Class call** (`class_call`): `essential` if P_essential > 0.95, `flat` if
P_flat > 0.95, `growth_adv` if P_growthadv > 0.95, else `ambiguous`.

**Confidence** (`confidence`), the unweighted geometric mean of three scores in
[0, 1]. Each score is a linear ramp, clipped to [0, 1]:

| Score | Quantity | 1 at | 0 at |
|-------|----------|------|------|
| `conf_precision` | HDI width / max(\|V\|, 4) | ≤ 0.30 | ≥ 1.20 |
| `conf_coverage` | number of strong guides (s > 0.66) | ≥ 10 | 0 |
| `conf_consistency` | IQR of b_j over strong guides | ≤ 0.10 | ≥ 0.50 |

`conf_consistency` is 1 when fewer than two strong guides exist. Tiers: high ≥
0.6, low < 0.3, medium otherwise.

## 5. Differential vulnerability

`delta_vulnerability.py`. For each gene fit in both conditions A (reference)
and B, the V draws of each condition are reconstructed as in §4, the two sets
are matched in number by random subsampling without replacement (the
conditions are independent fits, so any pairing is valid; `--seed` fixes it),
and differenced draw by draw:

```
ΔV = V_B − V_A        (negative = more vulnerable in B)
```

`delta_vulnerability` is the posterior mean of ΔV, with a 95% HDI. A gene is
**differentially vulnerable** (`diff_vulnerable`) when

- the 95% HDI of ΔV excludes 0 (`sig_delta_vulnerability`),
- min(confidence_A, confidence_B) ≥ 0.5, and
- |ΔV| ≥ 2 log2FC units.

No correction for multiple comparisons is applied.

## 6. Functional-category enrichment

`enrichment.py`. Over-representation of a functional category among a hit list
(the query), against a background of all tested genes, by Fisher's exact test
on

|                   | in category | not in category |
|-------------------|-------------|-----------------|
| query             | a           | b               |
| background − query| c           | d               |

- one-sided (`alternative="greater"`, over-representation) by default;
- Benjamini-Hochberg adjustment across the categories tested for that hit list;
- categories with fewer than 2 background genes are not tested;
- the background is all tested genes that appear in the annotation (for the
  module annotation, every gene); an excluded category (e.g. "Poorly
  characterized") is not tested, but its genes stay in the background.

Hit lists:

| Mode | Query | Directions |
|------|-------|------------|
| `delta` | `diff_vulnerable` genes (§5) | ΔV < 0 (more vulnerable in B), ΔV > 0 (in A) |
| `rnaseq` | padj < 0.05 and \|log2FC\| ≥ 2 (DESeq2) | up, down |

Categories: the 169 functional modules of the gene categorization
(`example_data/annotation/mabs_module_categories_v12.txt`). Suggested display
filters (`plot_enrichment.py`): RNA-seq, unadjusted P < 0.05 and
\|log2 OR\| > 2; vulnerability, BH-adjusted P < 0.05 and \|log2 OR\| > 2.
