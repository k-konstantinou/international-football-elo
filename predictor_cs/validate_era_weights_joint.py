"""
Answers a sharper question than validate_era_weights.py: is the current
ERA_WEIGHT_SCHEDULE actually a good choice, or does it only look optimal
because home_advantage/k_scale/form_window/h2h_window/k_attack/k_defense
were tuned (by tune_hyperparams.py) while this exact schedule was held
fixed -- a coordinate-ascent trap where whichever variable you tune last
looks locally optimal simply because everything else already molded itself
around it?

The only honest way to check: re-run the SAME random hyperparameter search
independently for each era-schedule candidate (monkeypatching
predictor_cs.config.ERA_WEIGHT_SCHEDULE before each), and compare their
BEST-OF-SEARCH results against each other. If an alternative schedule's own
best jointly-tuned config still loses to the current schedule's best
jointly-tuned config, that's real evidence the schedule choice matters on
its own merits -- not an artifact of what got tuned around it first.

Run as: python -m predictor_cs.validate_era_weights_joint [n_trials_per_schedule]
"""

import sys
import time

import numpy as np

import predictor_cs.config as cfg
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.tune_hyperparams import sample_configs, evaluate_configs

DEFAULT_TRIALS_PER_SCHEDULE = 15
SEED = 123

SCHEDULES = {
    "current": list(cfg.ERA_WEIGHT_SCHEDULE),
    "user_heavier_discount": [
        (1900, 0.01), (1925, 0.02), (1950, 0.05),
        (1975, 0.05), (1990, 0.10), (2005, 0.25),
        (2015, 0.50), (2020, 0.75), (float("inf"), 1.00),
    ],
    "A_milder_discount": [
        (1900, 0.01), (1925, 0.03), (1950, 0.08),
        (1975, 0.15), (1990, 0.30), (2005, 0.50),
        (2015, 0.70), (2020, 0.88), (float("inf"), 1.00),
    ],
    "B_bump_up": [
        (1900, 0.02), (1925, 0.08), (1950, 0.15),
        (1975, 0.35), (1990, 0.50), (2005, 0.70),
        (2015, 0.85), (2020, 0.95), (float("inf"), 1.00),
    ],
    "D_bump_up_more": [
        (1900, 0.05), (1925, 0.15), (1950, 0.30),
        (1975, 0.45), (1990, 0.60), (2005, 0.75),
        (2015, 0.88), (2020, 0.97), (float("inf"), 1.00),
    ],
    # E: push further still in the "trust history more" direction than D,
    # to see whether the plateau keeps going or turns over.
    "E_push_further": [
        (1900, 0.10), (1925, 0.25), (1950, 0.45),
        (1975, 0.65), (1990, 0.75), (2005, 0.85),
        (2015, 0.92), (2020, 0.98), (float("inf"), 1.00),
    ],
    # F: no era discounting at all -- every match counts equally regardless
    # of year. A single (inf, 1.0) entry means era_weight always returns 1.0.
    "F_flat_all_ones": [(float("inf"), 1.00)],
}


def search_best(played, schedule, n_trials, seed):
    cfg.ERA_WEIGHT_SCHEDULE = schedule

    # Score the untuned defaults too, so "best" always includes the
    # possibility that no found trial beats doing nothing.
    from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig
    default_metrics = evaluate_configs(played, EloConfig(), FormConfig(), AttackDefenseConfig())

    best = {"log_loss": default_metrics["log_loss"], "params": None}
    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        elo_config, form_config, ad_config, params = sample_configs(rng)
        metrics = evaluate_configs(played, elo_config, form_config, ad_config)
        if metrics["log_loss"] < best["log_loss"]:
            best = {"log_loss": metrics["log_loss"], "params": params}
    return best


def main():
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TRIALS_PER_SCHEDULE
    # Optional: extra argv entries restrict which schedules run (so re-runs
    # adding a new candidate don't have to redo ones already tested).
    only = set(sys.argv[2:]) if len(sys.argv) > 2 else None
    schedules_to_run = {k: v for k, v in SCHEDULES.items() if only is None or k in only}

    played, _future = load_clean_matches()

    print(f"Jointly re-tuning hyperparameters for each era schedule "
          f"({n_trials} trials/schedule + untuned-default check)...\n")

    results = {}
    for name, schedule in schedules_to_run.items():
        t0 = time.time()
        best = search_best(played, schedule, n_trials, SEED)
        elapsed = time.time() - t0
        results[name] = best
        tag = " (no trial beat the untuned defaults)" if best["params"] is None else ""
        print(f"{name:<24} best log_loss={best['log_loss']:.4f}  ({elapsed:.0f}s){tag}")
        if best["params"] is not None:
            print(f"    {best['params']}")

    cfg.ERA_WEIGHT_SCHEDULE = SCHEDULES["current"]  # restore

    print("\n" + "=" * 70)
    print("Best-of-search log loss per schedule (lower is better), each with")
    print("ITS OWN independently re-tuned hyperparameters:\n")
    ranked = sorted(results.items(), key=lambda kv: kv[1]["log_loss"])
    for name, best in ranked:
        print(f"  {name:<24} {best['log_loss']:.4f}")

    print(f"\nWinner: {ranked[0][0]}")
    if ranked[0][0] == "current":
        print("-> The current era schedule still wins even when every other schedule gets")
        print("   its own fresh hyperparameter search. Not a tuning-order artifact.")
    else:
        print("-> An alternative schedule wins once ITS OWN hyperparameters are tuned too --")
        print("   the earlier single-hyperparameter-set comparison WAS misleading.")


if __name__ == "__main__":
    main()
