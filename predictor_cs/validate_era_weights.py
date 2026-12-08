"""
Significance check for a candidate ERA_WEIGHT_SCHEDULE against the current
one, following the same paired block-bootstrap approach as
validate_config.py (see that module's docstring for the full rationale).

Both schedules use the SAME year boundaries (1900/1925/1950/1975/1990/2005/
2015/2020) -- only the weight values change -- so this isolates the effect
of "how much to discount older matches" from any change in where the
buckets fall.

Scored on DixonColesModel, matching tune_hyperparams/validate_config and
what predict_match actually serves. Era weight affects both the Elo engine
and the attack/defense engine (era_weight is read as a module-global inside
config.py, so monkeypatching predictor_cs.config.ERA_WEIGHT_SCHEDULE here
changes both without touching either engine's code).

Note (2026-12): Dixon-Coles reads only the attack/defense features, so the
2026-07 results here measured the schedule's effect on the attack/defense
engine alone. The Elo engine no longer uses this schedule by default
(EloConfig.use_era_weight=False; see predictor_cs.tune_elo_weights).

Run as: python -m predictor_cs.validate_era_weights
"""

import numpy as np

import predictor_cs.config as cfg
from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.models.dixon_coles import DixonColesModel
from predictor_cs.metrics import LABELS

CURRENT_SCHEDULE = list(cfg.ERA_WEIGHT_SCHEDULE)

# All candidates share CURRENT_SCHEDULE's year boundaries (1900/1925/1950/
# 1975/1990/2005/2015/2020) -- only weight values change. The first three
# entries (pre-1950) are unreachable in the default pipeline (excluded by
# TRAINING_START_YEAR); kept as a sensible decreasing tail in case anyone
# runs with exclude_pre_start_year=False.
CANDIDATES = {
    # User's original ask: heavier discount on all pre-2020 eras. Already
    # tested and rejected (log loss 0.8695 -> 0.8786, 95% CI [+0.0047,
    # +0.0148], significantly worse) -- kept here for the record/comparison.
    "user_heavier_discount": [
        (1900, 0.01), (1925, 0.02), (1950, 0.05),
        (1975, 0.05), (1990, 0.10), (2005, 0.25),
        (2015, 0.50), (2020, 0.75), (float("inf"), 1.00),
    ],
    # A: milder version of the same idea -- halfway between CURRENT and the
    # rejected candidate, testing whether a smaller nudge in that direction
    # still hurts or was just an overshoot.
    "A_milder_discount": [
        (1900, 0.01), (1925, 0.03), (1950, 0.08),
        (1975, 0.15), (1990, 0.30), (2005, 0.50),
        (2015, 0.70), (2020, 0.88), (float("inf"), 1.00),
    ],
    # B: bump every pre-2020 era up slightly -- more trust in older data,
    # the opposite direction from the user's ask.
    "B_bump_up": [
        (1900, 0.02), (1925, 0.08), (1950, 0.15),
        (1975, 0.35), (1990, 0.50), (2005, 0.70),
        (2015, 0.85), (2020, 0.95), (float("inf"), 1.00),
    ],
    # C: steeper pivot at 2005 -- down before, up after, instead of a smooth
    # gradient across all eras.
    "C_pivot_2005": [
        (1900, 0.01), (1925, 0.02), (1950, 0.05),
        (1975, 0.15), (1990, 0.25), (2005, 0.45),
        (2015, 0.85), (2020, 0.95), (float("inf"), 1.00),
    ],
}

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 11


def per_match_log_loss(played, schedule):
    """Set the module-global era schedule, run the walk-forward folds, and
    return (fold_ids, nll) arrays -- same shape/semantics as
    validate_config.per_match_log_loss."""
    cfg.ERA_WEIGHT_SCHEDULE = schedule

    elo_config, form_config, ad_config = EloConfig(), FormConfig(), AttackDefenseConfig()
    fold_ids, nll = [], []
    label_idx = {label: i for i, label in enumerate(LABELS)}

    for fold_num, (year, train_result, test_result) in enumerate(
        walk_forward_folds(played, elo_config, form_config, ad_config)
    ):
        model = DixonColesModel(ad_config)
        model.fit(train_result.match_table)
        probs = model.predict_proba(test_result.match_table)
        y = test_result.match_table["result"].to_numpy()
        for i, outcome in enumerate(y):
            p = probs[i, label_idx[outcome]]
            nll.append(-np.log(max(p, 1e-12)))
            fold_ids.append(fold_num)

    return np.array(fold_ids), np.array(nll)


def block_bootstrap_ci(fold_ids, diff, n_replicates, seed):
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

    print("Current schedule:", CURRENT_SCHEDULE)
    print()
    print("Scoring baseline (current era weights)...")
    base_folds, base_nll = per_match_log_loss(played, CURRENT_SCHEDULE)
    print(f"Baseline pooled log loss: {base_nll.mean():.4f}\n")

    results = []
    for name, schedule in CANDIDATES.items():
        print(f"Scoring {name}: {schedule}")
        cand_folds, cand_nll = per_match_log_loss(played, schedule)
        assert np.array_equal(base_folds, cand_folds), "fold/match alignment mismatch"

        diff = cand_nll - base_nll  # negative = candidate better
        mean_diff, lo, hi = block_bootstrap_ci(base_folds, diff, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)

        if hi < 0:
            verdict = "BETTER (significant)"
        elif lo > 0:
            verdict = "WORSE (significant)"
        else:
            verdict = "not distinguishable"
        results.append((name, cand_nll.mean(), mean_diff, lo, hi, verdict))
        print(f"  log_loss={cand_nll.mean():.4f}  diff={mean_diff:+.5f}  "
              f"95% CI=[{lo:+.5f}, {hi:+.5f}]  -> {verdict}\n")

    # Restore the real schedule regardless of outcome.
    cfg.ERA_WEIGHT_SCHEDULE = CURRENT_SCHEDULE

    print("=" * 70)
    print(f"{'variant':<24}{'log_loss':>10}{'vs baseline':>14}{'95% CI':>24}   verdict")
    print(f"{'(baseline)':<24}{base_nll.mean():>10.4f}")
    for name, ll, diff, lo, hi, verdict in results:
        print(f"{name:<24}{ll:>10.4f}{diff:>+14.5f}   [{lo:+.5f}, {hi:+.5f}]  {verdict}")


if __name__ == "__main__":
    main()
