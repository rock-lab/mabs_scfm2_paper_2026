// Stage 1 (passaging) model: Bayesian two-line temporal model on counts.
// model_passaging_twoline_v3.stan
//
// Fit once PER GENE. For every sgRNA j of the gene, the +ATc and -ATc counts at
// every generation are negative binomial. The -ATc arm has log mean
//     mu_base + gen_effect[g] + guide_effect[j] (+ replicate offset);
// the +ATc arm adds the sgRNA's log2 fold change (x log 2), a two-line function
// of generations:
//     log2FC(t) = alpha_l + beta_l * t                          for t <= gamma
//               = alpha_l + beta_l * gamma + beta_e * (t - gamma) for t >  gamma
// alpha_l, beta_l, gamma are hierarchical across the gene's sgRNAs. The
// depletion slope beta_e has a strength-informed, non-centered prior:
//     beta_e[j]  = -strength[j] * essentiality + sigma_be_j * beta_e_raw[j]
//     sigma_be_j =  sigma_be_base + strength[j] * sigma_be_scale
// so each guide's slope is shrunk toward a gene-level strength response through
// the origin, with more room for strong guides.
//
// Observation masks obs_minus / obs_plus let a timepoint have fewer
// replicates than the others (a lost sample): masked entries are skipped by
// the likelihood (and get log_lik = 0).
//
// What Stage 2 consumes: the posterior mean and SD of beta_e[j] for every guide,
// and the gene-level means of alpha_l, beta_l and gamma.
//
// Default sampling: 4 chains x (1000 warmup + 2000 sampling), adapt_delta=0.95,
// max_treedepth=12. See docs/MODEL.md section 2.

data {
  int<lower=1> J;                              // Number of guides
  int<lower=1> G;                              // Number of generations
  int<lower=1> N_cells;                        // Number of guide×gen combinations
  int<lower=1> R_minus;                        // Replicates in minus condition
  int<lower=1> R_plus;                         // Replicates in plus condition

  // Matrix format: counts[cell, replicate]
  array[N_cells, R_minus] int<lower=0> counts_minus;
  array[N_cells, R_plus] int<lower=0> counts_plus;

  // Observation masks (1 = observed). A timepoint that lost a replicate has
  // fewer observations; its missing entries in counts_* are placeholders that
  // the likelihood skips.
  array[N_cells, R_minus] int<lower=0, upper=1> obs_minus;
  array[N_cells, R_plus] int<lower=0, upper=1> obs_plus;

  // Cell indexing
  array[N_cells] int<lower=1, upper=J> cell_guide;
  array[N_cells] int<lower=1, upper=G> cell_gen;
  vector[N_cells] cell_generation;

  // Predicted knockdown strength of each guide, in [0, 1] (beta_e prior)
  vector[J] guide_strength;

  // Priors/settings
  int<lower=0, upper=1> prior_only;
}

transformed data {
  int N_obs = N_cells * (R_minus + R_plus);

  // Generation statistics
  real gen_min = min(cell_generation);
  real gen_max = max(cell_generation);
  real gen_range = gen_max - gen_min;
  real gen_first_quartile = gen_min + gen_range / 8.0;   // centres the gamma prior

  // Constants
  real PHI_FLOOR = 1e-8;
}

parameters {
  // Baseline parameters
  real mu_base;
  vector[G] gen_effect_raw;
  real<lower=0> sigma_gen;
  vector[J] guide_effect_raw;
  real<lower=0> sigma_guide;

  // Log2FC intercept (hierarchical)
  real mu_alpha_l;
  real<lower=0> sigma_alpha_l;
  vector[J] alpha_l_raw;

  // Phase-1 slope (hierarchical)
  real mu_beta_l;
  real<lower=0> sigma_beta_l;
  vector[J] beta_l_raw;

  // Transition point gamma
  real mu_gamma_raw;
  real<lower=0> sigma_gamma;
  vector[J] gamma_raw;

  // Depletion slope, non-centered:
  // beta_e[j] = -strength[j] * essentiality + sigma_be_j * beta_e_raw[j]
  // (computed in transformed parameters; beta_e_raw ~ std_normal())
  vector[J] beta_e_raw;
  real essentiality;               // per-gene: > 0 → depleting, < 0 → growth-adv
  real<lower=0> sigma_be_base;     // residual SD baseline (mostly affects weak guides)
  real<lower=0> sigma_be_scale;    // additional SD per unit strength

  // Replicate effects
  vector[R_minus] rep_effect_minus;
  vector[R_plus] rep_effect_plus;

  // Per-generation overdispersion
  real mu_log_phi_minus;
  real mu_log_phi_plus;
  real<lower=0> sigma_log_phi;
  vector[G] log_phi_minus_raw;
  vector[G] log_phi_plus_raw;
}

transformed parameters {
  // Baseline components
  vector[G] gen_effect = sigma_gen * gen_effect_raw;
  vector[J] guide_effect = sigma_guide * guide_effect_raw;

  // Log2FC parameters
  vector[J] alpha_l = mu_alpha_l + sigma_alpha_l * alpha_l_raw;
  vector[J] beta_l = mu_beta_l + sigma_beta_l * beta_l_raw;

  // Gamma via softplus
  real<lower=0> mu_gamma = log1p_exp(mu_gamma_raw);
  vector<lower=0>[J] gamma;
  for (j in 1:J) {
    gamma[j] = log1p_exp(mu_gamma_raw + sigma_gamma * gamma_raw[j]);
  }

  // beta_e from its non-centered latent; the non-centered form avoids a
  // funnel between beta_e and (essentiality, sigma_be_*).
  vector[J] beta_e;
  for (j in 1:J) {
    real sigma_be_j = sigma_be_base + guide_strength[j] * sigma_be_scale;
    beta_e[j] = -guide_strength[j] * essentiality + sigma_be_j * beta_e_raw[j];
  }

  // Per-generation phi
  vector<lower=0>[G] phi_minus;
  vector<lower=0>[G] phi_plus;
  for (g in 1:G) {
    phi_minus[g] = exp(mu_log_phi_minus + sigma_log_phi * log_phi_minus_raw[g]) + PHI_FLOOR;
    phi_plus[g] = exp(mu_log_phi_plus + sigma_log_phi * log_phi_plus_raw[g]) + PHI_FLOOR;
  }

  // Compute eta for each cell
  vector[N_cells] eta_minus;
  vector[N_cells] eta_plus;

  real ETA_MIN = -7;
  real ETA_MAX = 28;

  for (c in 1:N_cells) {
    int j = cell_guide[c];
    int g = cell_gen[c];
    real gen = cell_generation[c];

    real log_mu = mu_base + gen_effect[g] + guide_effect[j];
    eta_minus[c] = fmin(fmax(log_mu, ETA_MIN), ETA_MAX);

    real log2fc;
    if (gen <= gamma[j]) {
      log2fc = alpha_l[j] + beta_l[j] * gen;
    } else {
      log2fc = alpha_l[j] + beta_l[j] * gamma[j] + beta_e[j] * (gen - gamma[j]);
    }
    real eta_raw = log_mu + log2fc * log(2);
    eta_plus[c] = fmin(fmax(eta_raw, ETA_MIN), ETA_MAX);
  }
}

model {
  // Priors - baseline
  mu_base ~ normal(7, 1);
  sigma_gen ~ normal(0, 0.5);
  gen_effect_raw ~ std_normal();
  sigma_guide ~ normal(0, 0.3);
  guide_effect_raw ~ std_normal();

  // Priors - log2FC
  mu_alpha_l ~ normal(0, 0.2);
  sigma_alpha_l ~ normal(0, 0.2);
  alpha_l_raw ~ std_normal();

  mu_beta_l ~ normal(0, 0.2);
  sigma_beta_l ~ normal(0, 0.1);
  beta_l_raw ~ std_normal();

  // Priors - gamma
  mu_gamma_raw ~ normal(log(gen_first_quartile), 0.5);
  sigma_gamma ~ normal(0, 0.2);
  gamma_raw ~ std_normal();

  // Priors - strength-informed beta_e (beta_e itself is computed in
  // transformed parameters)
  essentiality    ~ normal(0, 2);     // weak per-gene prior on essentiality magnitude
  sigma_be_base   ~ normal(0, 0.1);   // tight for weak guides (s≈0 → SD≈base)
  sigma_be_scale  ~ normal(0, 0.5);   // looser for strong guides (s=1 → SD≈base+scale)
  beta_e_raw      ~ std_normal();     // non-centered latent for beta_e

  // Priors - replicate effects
  rep_effect_minus ~ normal(0, 0.05);
  rep_effect_plus ~ normal(0, 0.05);

  // Priors - phi
  mu_log_phi_minus ~ normal(5.3, 0.5);
  mu_log_phi_plus ~ normal(5.3, 0.5);
  sigma_log_phi ~ exponential(5);
  log_phi_minus_raw ~ std_normal();
  log_phi_plus_raw ~ std_normal();

  // Likelihood
  if (prior_only == 0) {
    for (c in 1:N_cells) {
      int g = cell_gen[c];
      for (r in 1:R_minus) {
        if (obs_minus[c, r] == 1)
          counts_minus[c, r] ~ neg_binomial_2_log(eta_minus[c] + rep_effect_minus[r], phi_minus[g]);
      }
      for (r in 1:R_plus) {
        if (obs_plus[c, r] == 1)
          counts_plus[c, r] ~ neg_binomial_2_log(eta_plus[c] + rep_effect_plus[r], phi_plus[g]);
      }
    }
  }
}

generated quantities {
  vector[N_obs] log_lik;

  // Posterior predictive samples
  array[N_cells, R_minus] int y_rep_minus;
  array[N_cells, R_plus] int y_rep_plus;

  // Log-likelihood for counts (for LOO if needed)
  {
    int idx = 1;
    for (c in 1:N_cells) {
      int g = cell_gen[c];
      for (r in 1:R_minus) {
        real eta_r = eta_minus[c] + rep_effect_minus[r];
        eta_r = fmin(fmax(eta_r, -20), 20);
        log_lik[idx] = (prior_only || obs_minus[c, r] == 0) ? 0 : neg_binomial_2_log_lpmf(counts_minus[c, r] | eta_r, phi_minus[g]);
        idx += 1;
      }
      for (r in 1:R_plus) {
        real eta_r = eta_plus[c] + rep_effect_plus[r];
        eta_r = fmin(fmax(eta_r, -20), 20);
        log_lik[idx] = (prior_only || obs_plus[c, r] == 0) ? 0 : neg_binomial_2_log_lpmf(counts_plus[c, r] | eta_r, phi_plus[g]);
        idx += 1;
      }
    }
  }

  // Posterior predictive
  for (c in 1:N_cells) {
    int g = cell_gen[c];
    for (r in 1:R_minus) {
      real eta_r = fmin(fmax(eta_minus[c] + rep_effect_minus[r], -20), 20);
      y_rep_minus[c, r] = neg_binomial_2_log_rng(eta_r, phi_minus[g]);
    }
    for (r in 1:R_plus) {
      real eta_r = fmin(fmax(eta_plus[c] + rep_effect_plus[r], -20), 20);
      y_rep_plus[c, r] = neg_binomial_2_log_rng(eta_r, phi_plus[g]);
    }
  }
}
