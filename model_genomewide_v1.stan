// Stage 2 (vulnerability) model: genome-wide 3-class dose-response mixture.
// model_genomewide_v1.stan
//
// ONE fit over ALL genes. Data are each sgRNA's Stage-1 beta_e posterior mean
// (beta_e_obs), its posterior SD (se_beta_e, entered as known measurement error)
// and its predicted knockdown strength in [0, 1]. Each gene g belongs to one of
// three classes, marginalized per gene, with genome-wide weights pi ~ Dirichlet:
//
//   flat       : E[beta_e] = c[g]
//   depleting  : E[beta_e] = endpoint_logistic(s; L0_dep, L1_dep, H, M)
//                with L1_dep = L0_dep - delta_dep, delta_dep >= 0.06
//   growth-adv : E[beta_e] = endpoint_logistic(s; L0_adv, L1_adv, H, M)
//                with L1_adv = L0_adv + delta_adv, delta_adv >= 0.06
//
// endpoint_logistic is a logistic in strength rescaled so that f(0) = L0 and
// f(1) = L1; the delta reparameterization makes every posterior draw monotone.
// The likelihood is Student-t(5) with scale
//     sqrt(se^2 + sigma_local^2),  sigma_local = 0.02 + sigma_scale * |f - L0|.
//
// Generated quantities: per-gene class probabilities P_flat / P_essential /
// P_growthadv and vulnerability_dr, the class-weighted mean of the curve over
// s in [0, 1] (50-point midpoint rule). Vulnerability (log2FC at G generations)
// is computed from vulnerability_dr in fit_vulnerability.py.
//
// Uses reduce_sum, so it must be compiled with STAN_THREADS=TRUE.
// Default sampling: 4 chains x (1000 warmup + 1000 sampling), adapt_delta=0.95,
// max_treedepth=10. See docs/MODEL.md section 3.

functions {
  real endpoint_logistic(real x, real L0, real L1, real H, real M) {
    real W0 = inv_logit(-H * M);
    real W1 = inv_logit(H * (1.0 - M));
    real Wx = inv_logit(H * (x - M));
    real denom = W1 - W0;
    if (abs(denom) < 1e-10) {
      return L0 + (L1 - L0) * x;
    }
    return L0 + (L1 - L0) * (Wx - W0) / denom;
  }

  real gene_mixture_partial(
    array[] int gene_slice, int start, int end,
    array[] int gene_start, array[] int gene_end,
    vector beta_e_obs, vector se2, vector strength,
    vector c,
    vector L0_dep, vector L1_dep,
    vector L0_adv, vector L1_adv,
    vector H, vector M,
    real sigma_flat,
    real sigma_dep_base, real sigma_dep_scale,
    real sigma_adv_base, real sigma_adv_scale,
    vector log_pi, real nu_t
  ) {
    real accum = 0;
    real s2_flat = square(sigma_flat);
    for (gi in 1:size(gene_slice)) {
      int g  = gene_slice[gi];
      int js = gene_start[g];
      int je = gene_end[g];
      real lp_flat = 0;
      real lp_dep  = 0;
      real lp_adv  = 0;
      for (j in js:je) {
        real se_f = sqrt(se2[j] + s2_flat);
        real f_dep = endpoint_logistic(strength[j], L0_dep[g], L1_dep[g], H[g], M[g]);
        real f_adv = endpoint_logistic(strength[j], L0_adv[g], L1_adv[g], H[g], M[g]);
        real sigma_dep_local = sigma_dep_base + sigma_dep_scale * abs(f_dep - L0_dep[g]);
        real sigma_adv_local = sigma_adv_base + sigma_adv_scale * abs(f_adv - L0_adv[g]);
        real se_d = sqrt(se2[j] + square(sigma_dep_local));
        real se_a = sqrt(se2[j] + square(sigma_adv_local));
        lp_flat += student_t_lpdf(beta_e_obs[j] | nu_t, c[g], se_f);
        lp_dep  += student_t_lpdf(beta_e_obs[j] | nu_t, f_dep, se_d);
        lp_adv  += student_t_lpdf(beta_e_obs[j] | nu_t, f_adv, se_a);
      }
      accum += log_sum_exp([log_pi[1] + lp_flat,
                            log_pi[2] + lp_dep,
                            log_pi[3] + lp_adv]');
    }
    return accum;
  }
}

data {
  int<lower=1> G;
  int<lower=1> J;
  array[J] int<lower=1, upper=G> gene_idx;
  vector[J] beta_e_obs;
  vector<lower=0>[J] se_beta_e;
  vector<lower=0, upper=1>[J] strength;
  int<lower=0, upper=1> prior_only;
  int<lower=0> grainsize;
}

transformed data {
  vector[J] se2;
  array[G] int gene_start;
  array[G] int gene_end;
  array[G] int gene_ids;
  real nu_t = 5.0;

  // Residual noise floor shared by all three classes: at low strength
  // (|f - L0| ~ 0) the curved classes are no tighter than the flat class, so
  // they cannot absorb flat genes.
  real sigma_flat     = 0.02;
  real sigma_dep_base = 0.02;
  real sigma_adv_base = 0.02;

  for (j in 1:J) se2[j] = square(fmax(se_beta_e[j], 0.001));
  for (g in 1:G) { gene_start[g] = 0; gene_end[g] = 0; gene_ids[g] = g; }
  for (j in 1:J) {
    int g = gene_idx[j];
    if (gene_start[g] == 0) gene_start[g] = j;
    gene_end[g] = j;
  }
  for (g in 1:G) {
    if (gene_start[g] == 0) reject("gene index ", g, " has zero guides");
  }
}

parameters {
  simplex[3] pi;

  // Growth of the residual SD with distance from the baseline, per class
  real<lower=0> sigma_dep_scale;
  real<lower=0> sigma_adv_scale;

  vector<lower=-0.3, upper=0.3>[G] c;

  vector<lower=-0.5,  upper=0.01>[G] L0_dep;
  vector<lower=-0.01, upper=0.5 >[G] L0_adv;

  // Strong-end values as offsets from the weak end: L1 = L0 -/+ delta with
  // delta >= 0.06, so every posterior draw is monotone in strength (depleting
  // curves fall, growth-advantage curves rise), L1_dep <= -0.05 and
  // L1_adv >= +0.05. The upper bound allows L1_dep down to about -2.5 and
  // L1_adv up to about +2.5.
  vector<lower=0.06, upper=2.01>[G] delta_dep;
  vector<lower=0.06, upper=2.01>[G] delta_adv;

  vector<lower=0, upper=50>[G] H;
  vector<lower=0, upper=1>[G] M;
}

transformed parameters {
  // Strong-end values of the two curved classes
  vector[G] L1_dep = L0_dep - delta_dep;
  vector[G] L1_adv = L0_adv + delta_adv;
}

model {
  pi ~ dirichlet([70, 25, 5]');

  sigma_dep_scale ~ normal(0, 0.3);
  // Tighter than sigma_dep_scale: few genes are growth-advantaged, so the
  // data constrain this scale weakly.
  sigma_adv_scale ~ normal(0, 0.15);

  c      ~ normal(0, 0.1);

  // Tight prior on L0_dep: the weak-end value is close to zero for depleting
  // genes, and leaving it loose creates an (L0_dep, M) identifiability ridge.
  L0_dep ~ normal(0, 0.03);
  L0_adv ~ normal(0, 0.1);

  // Priors on the offsets; with L0_dep ~ N(0, 0.03) the implied prior on
  // L1_dep = L0_dep - delta_dep is about N(-0.30, 0.45), and with
  // L0_adv ~ N(0, 0.1) the prior on L1_adv is about N(+0.30, 0.46).
  delta_dep ~ normal(0.30, 0.45);
  delta_adv ~ normal(0.30, 0.45);

  H ~ normal(10, 5);
  M ~ beta(2, 2);

  if (prior_only == 0) {
    vector[3] log_pi = log(pi);
    int gs = grainsize > 0 ? grainsize : 1;
    target += reduce_sum(gene_mixture_partial, gene_ids, gs,
                         gene_start, gene_end,
                         beta_e_obs, se2, strength,
                         c,
                         L0_dep, L1_dep,
                         L0_adv, L1_adv,
                         H, M,
                         sigma_flat,
                         sigma_dep_base, sigma_dep_scale,
                         sigma_adv_base, sigma_adv_scale,
                         log_pi, nu_t);
  }
}

generated quantities {
  vector[G] P_flat;
  vector[G] P_essential;
  vector[G] P_growthadv;
  vector[G] vulnerability_dr;

  {
    vector[3] log_pi = log(pi);
    vector[G] lp_flat = rep_vector(0.0, G);
    vector[G] lp_dep  = rep_vector(0.0, G);
    vector[G] lp_adv  = rep_vector(0.0, G);
    for (j in 1:J) {
      int g = gene_idx[j];
      real se_f = sqrt(se2[j] + square(sigma_flat));
      real f_dep = endpoint_logistic(strength[j], L0_dep[g], L1_dep[g], H[g], M[g]);
      real f_adv = endpoint_logistic(strength[j], L0_adv[g], L1_adv[g], H[g], M[g]);
      real sigma_dep_local = sigma_dep_base + sigma_dep_scale * abs(f_dep - L0_dep[g]);
      real sigma_adv_local = sigma_adv_base + sigma_adv_scale * abs(f_adv - L0_adv[g]);
      real se_d = sqrt(se2[j] + square(sigma_dep_local));
      real se_a = sqrt(se2[j] + square(sigma_adv_local));
      lp_flat[g] += student_t_lpdf(beta_e_obs[j] | 5.0, c[g], se_f);
      lp_dep[g]  += student_t_lpdf(beta_e_obs[j] | 5.0, f_dep, se_d);
      lp_adv[g]  += student_t_lpdf(beta_e_obs[j] | 5.0, f_adv, se_a);
    }
    for (g in 1:G) {
      real lw_flat = log_pi[1] + lp_flat[g];
      real lw_dep  = log_pi[2] + lp_dep[g];
      real lw_adv  = log_pi[3] + lp_adv[g];
      real lw_tot  = log_sum_exp([lw_flat, lw_dep, lw_adv]');
      P_flat[g]      = exp(lw_flat - lw_tot);
      P_essential[g] = exp(lw_dep  - lw_tot);
      P_growthadv[g] = exp(lw_adv  - lw_tot);
    }
  }

  for (g in 1:G) {
    real vuln_flat = c[g];
    real vuln_dep = 0;
    real vuln_adv = 0;
    for (k in 1:50) {
      real x = (k - 0.5) / 50.0;
      vuln_dep += endpoint_logistic(x, L0_dep[g], L1_dep[g], H[g], M[g]) / 50.0;
      vuln_adv += endpoint_logistic(x, L0_adv[g], L1_adv[g], H[g], M[g]) / 50.0;
    }
    vulnerability_dr[g] = P_flat[g]      * vuln_flat
                        + P_essential[g] * vuln_dep
                        + P_growthadv[g] * vuln_adv;
  }
}
