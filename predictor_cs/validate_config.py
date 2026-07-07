"""
Significance check for a candidate hyperparameter config against the current
defaults, before adopting it in config.py.

Motivation: tune_hyperparams.py picks the single best config out of many
random trials by pooled log loss. That "best" is subject to the winner's
curse -- with enough trials, some config beats the baseline by chance alone.
Before baking a tuned config into config.py, this script quantifies how
robust the improvement actually is: it re-runs BOTH configs through the same
walk-forward folds, pairs the per-match log loss (both configs score the
exact same test matches), and puts a block-bootstrap 95% CI on the mean
per-match difference.

Block bootstrap over folds (not over individual matches) because matches
within a year aren't independent -- resampling whole folds respects that
temporal structure, giving an honest, not over-narrow, interval.

Scored on DixonColesModel, matching what tune_hyperparams optimizes and what
predict_match actually serves.

Caveat this script cannot fix: the candidate was chosen on this same data,
so even a CI that excludes 0 is optimistic. Treat a marginal result (CI
barely clearing 0) as "not proven", not "adopt".

Run as: python -m predictor_cs.validate_config
"""

from dataclasses import replace

import numpy as np

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.models.dixon_coles import DixonColesModel
from predictor_cs.metrics import LABELS

# The candidate produced by the 30-trial random search (seed 42) run this
# session. k_scale multiplies every Elo K-factor tier uniformly.
CANDIDATE = {
    "home_advantage": 128.07,
    "k_scale": 0.9589,
    "form_window": 13,
    "h2h_window": 7,
    "k_attack": 0.07097,
    "k_defense": 0.06718,
}

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 7


def build_configs(params: dict) -> tuple[EloConfig, FormConfig, AttackDefenseConfig]:
    base_elo = EloConfig()
    k_factors = {tier: v * params["k_scale"] for tier, v in base_elo.k_factors.items()}
    elo_config = replace(base_elo, home_advantage=params["home_advantage"], k_factors=k_factors)
    form_config = FormConfig(form_window=params["form_window"], h2h_window=params["h2h_window"])
    ad_config = AttackDefenseConfig(k_attack=params["k_attack"], k_defense=params["k_defense"])
    return elo_config, form_config, ad_config


def per_match_log_loss(played, elo_config, form_config, ad_config):
    """Return (fold_ids, nll) arrays: negative log loss for every test match
    across all folds, tagged with which fold each match came from (for the
    block bootstrap)."""
    fold_ids = []
    nll = []
    label_idx = {label: i for i, label in enumerate(LABELS)}

    for fold_num, (year, train_result, test_result) in enumerate(
        walk_forward_folds(played, elo_config, form_config, ad_config)
    ):
        model = DixonColesModel(ad_config)
        model.fit(train_result.match_table)
        probs = model.predict_proba(test_result.match_table)  # [A, D, H]
        y = test_result.match_table["result"].to_numpy()

        for i, outcome in enumerate(y):
            p = probs[i, label_idx[outcome]]
            nll.append(-np.log(max(p, 1e-12)))
            fold_ids.append(fold_num)

    return np.array(fold_ids), np.array(nll)


def block_bootstrap_ci(fold_ids, diff, n_replicates, seed):
    """Block bootstrap over folds: resample folds with replacement, pool the
    per-match diffs from the sampled folds, take the mean. Returns
    (mean, lo, hi) for a 95% CI."""
    rng = np.random.default_rng(seed)
    unique_folds = np.unique(fold_ids)
    by_fold = {f: diff[fold_ids == f] for f in unique_folds}

    means = np.empty(n_replicates)
    for b in range(n_replicates):
        sampled = rng.choice(unique_folds, size=len(unique_folds), replace=True)
        pooled = np.concatenate([by_fold[f] for f in sampled])
        means[b] = pooled.mean()

    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    played, _future = load_clean_matches()

    default_elo, default_form, default_ad = EloConfig(), FormConfig(), AttackDefenseConfig()
    cand_elo, cand_form, cand_ad = build_configs(CANDIDATE)

    print("Scoring baseline (current defaults)...")
    base_folds, base_nll = per_match_log_loss(played, default_elo, default_form, default_ad)
    print("Scoring candidate (tuned)...")
    cand_folds, cand_nll = per_match_log_loss(played, cand_elo, cand_form, cand_ad)

    assert np.array_equal(base_folds, cand_folds), "fold/match alignment mismatch"

    # diff > 0 means candidate has HIGHER log loss = WORSE; we want diff < 0.
    diff = cand_nll - base_nll
    mean_diff, lo, hi = block_bootstrap_ci(base_folds, diff, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)

    print(f"\nMatches evaluated: {len(diff):,}")
    print(f"Baseline pooled log loss:  {base_nll.mean():.4f}")
    print(f"Candidate pooled log loss: {cand_nll.mean():.4f}")
    print(f"\nMean per-match log-loss difference (candidate - baseline): {mean_diff:+.5f}")
    print(f"Block-bootstrap 95% CI: [{lo:+.5f}, {hi:+.5f}]  ({BOOTSTRAP_REPLICATES} resamples over folds)")

    print()
    if hi < 0:
        print("VERDICT: candidate is significantly BETTER (entire 95% CI below 0).")
        print("  -> Reasonable to adopt, bearing in mind the winner's-curse caveat.")
    elif lo > 0:
        print("VERDICT: candidate is significantly WORSE (entire 95% CI above 0). Do NOT adopt.")
    else:
        print("VERDICT: not distinguishable from the baseline (CI straddles 0).")
        print("  -> The tuning gain is within noise. Keep the current defaults.")


if __name__ == "__main__":
    main()
