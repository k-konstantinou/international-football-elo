"""
Random search over the upstream engines' hand-picked constants (Elo home
advantage and K-factor scale, form/H2H window sizes, attack/defense
learning rates), scored against the walk-forward pooled log loss of the
Dixon-Coles model.

Why tune against Dixon-Coles specifically rather than refitting all 5
downstream models per trial: it's the cheapest model to fit (a single
scalar MLE per tier) and, per compare_models.py, it's already the strongest
individual model -- every other classifier's score depends on the exact
same elo_diff/mu_home/mu_away features, so whatever helps Dixon-Coles here
should help them too. This script only searches the engines that produce
those shared features; it doesn't touch each classifier's own
hyperparameters.

Run as: python -m predictor_cs.tune_hyperparams [n_trials]
"""

import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig, DATA_DIR
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.models.dixon_coles import DixonColesModel
from predictor_cs.metrics import evaluate_all

DEFAULT_N_TRIALS = 25

# Tuning runs write one CSV per invocation here (gitignored), so results
# persist and are comparable across sessions instead of scrolling off in
# the terminal.
TUNING_RESULTS_DIR = Path(DATA_DIR) / "tuning_results"

# Metrics carried into each CSV row (alongside the trial's sampled params).
_LOGGED_METRICS = ["log_loss", "rps", "roc_auc_ovr", "brier_score", "ece", "accuracy"]


def sample_configs(rng: np.random.Generator) -> tuple[EloConfig, FormConfig, AttackDefenseConfig, dict]:
    base_elo = EloConfig()
    home_advantage = float(rng.uniform(50.0, 150.0))
    k_scale = float(rng.uniform(0.5, 1.5))
    k_factors = {tier: v * k_scale for tier, v in base_elo.k_factors.items()}
    elo_config = replace(base_elo, home_advantage=home_advantage, k_factors=k_factors)

    form_window = int(rng.integers(5, 21))
    h2h_window = int(rng.integers(3, 11))
    form_config = FormConfig(form_window=form_window, h2h_window=h2h_window)

    k_attack = float(rng.uniform(0.05, 0.20))
    k_defense = float(rng.uniform(0.05, 0.20))
    ad_config = AttackDefenseConfig(k_attack=k_attack, k_defense=k_defense)

    trial_params = {
        "home_advantage": home_advantage,
        "k_scale": k_scale,
        "form_window": form_window,
        "h2h_window": h2h_window,
        "k_attack": k_attack,
        "k_defense": k_defense,
    }
    return elo_config, form_config, ad_config, trial_params


def evaluate_configs(
    played, elo_config: EloConfig, form_config: FormConfig, ad_config: AttackDefenseConfig
) -> dict:
    pooled_true = []
    pooled_probs = []
    for year, train_result, test_result in walk_forward_folds(played, elo_config, form_config, ad_config):
        model = DixonColesModel(ad_config)
        model.fit(train_result.match_table)
        probs = model.predict_proba(test_result.match_table)
        pooled_true.append(test_result.match_table["result"].to_numpy())
        pooled_probs.append(probs)

    y_true = np.concatenate(pooled_true)
    y_prob = np.concatenate(pooled_probs, axis=0)
    return evaluate_all(y_true, y_prob)


def _log_row(trial: int, params: dict, metrics: dict, is_baseline: bool) -> dict:
    """One flat CSV row: trial index + sampled params + logged metrics."""
    row = {"trial": trial, "is_baseline": is_baseline}
    row.update(params)
    row.update({m: metrics[m] for m in _LOGGED_METRICS})
    return row


def _write_results_csv(log_rows: list) -> Path:
    """Write all trial rows to a timestamped CSV under TUNING_RESULTS_DIR."""
    TUNING_RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = TUNING_RESULTS_DIR / f"tune_{timestamp}.csv"
    pd.DataFrame(log_rows).to_csv(out_path, index=False)
    return out_path


def main():
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N_TRIALS
    played, _future = load_clean_matches()

    print(f"Tuning over {n_trials} random trials, scored on pooled walk-forward log loss "
          f"(Dixon-Coles, friendlies excluded)...\n")

    default_elo, default_form, default_ad = EloConfig(), FormConfig(), AttackDefenseConfig()
    t0 = time.time()
    baseline_metrics = evaluate_configs(played, default_elo, default_form, default_ad)
    print(f"Baseline (current config.py defaults): log_loss={baseline_metrics['log_loss']:.4f}  "
          f"rps={baseline_metrics['rps']:.4f}  auc={baseline_metrics['roc_auc_ovr']:.4f}  "
          f"acc={baseline_metrics['accuracy']:.4f}  ({time.time()-t0:.1f}s)\n")

    rng = np.random.default_rng(42)
    best = {"log_loss": baseline_metrics["log_loss"], "params": None, "metrics": baseline_metrics}

    # One row per trial (including trial 0 = the current-defaults baseline),
    # written to CSV at the end.
    log_rows = [_log_row(0, {"home_advantage": default_elo.home_advantage, "k_scale": 1.0,
                             "form_window": default_form.form_window, "h2h_window": default_form.h2h_window,
                             "k_attack": default_ad.k_attack, "k_defense": default_ad.k_defense},
                         baseline_metrics, is_baseline=True)]

    for trial in range(1, n_trials + 1):
        elo_config, form_config, ad_config, params = sample_configs(rng)
        t0 = time.time()
        metrics = evaluate_configs(played, elo_config, form_config, ad_config)
        elapsed = time.time() - t0

        marker = ""
        if metrics["log_loss"] < best["log_loss"]:
            best = {"log_loss": metrics["log_loss"], "params": params, "metrics": metrics}
            marker = "  <-- new best"

        log_rows.append(_log_row(trial, params, metrics, is_baseline=False))

        print(
            f"[{trial:2d}/{n_trials}] log_loss={metrics['log_loss']:.4f} rps={metrics['rps']:.4f} "
            f"auc={metrics['roc_auc_ovr']:.4f} acc={metrics['accuracy']:.4f}  "
            f"(home_adv={params['home_advantage']:.0f} k_scale={params['k_scale']:.2f} "
            f"form_w={params['form_window']} h2h_w={params['h2h_window']} "
            f"k_atk={params['k_attack']:.3f} k_def={params['k_defense']:.3f})  "
            f"[{elapsed:.1f}s]{marker}"
        )

    out_path = _write_results_csv(log_rows)
    print(f"\nSaved {len(log_rows)} rows (baseline + {n_trials} trials) to {out_path}")

    print("\nBest found:")
    if best["params"] is None:
        print("  Nothing beat the current defaults across", n_trials, "trials.")
    else:
        print(" ", best["params"])
        print(f"  log_loss={best['metrics']['log_loss']:.4f}  rps={best['metrics']['rps']:.4f}  "
              f"auc={best['metrics']['roc_auc_ovr']:.4f}  acc={best['metrics']['accuracy']:.4f}")
        print(f"  vs. baseline log_loss={baseline_metrics['log_loss']:.4f}  rps={baseline_metrics['rps']:.4f}  "
              f"auc={baseline_metrics['roc_auc_ovr']:.4f}  acc={baseline_metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
