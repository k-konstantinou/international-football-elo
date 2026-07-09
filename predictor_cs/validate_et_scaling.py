"""
Significance check for knockout.py's extra-time (ET) scoring-rate
assumption: mu_et = mu_full * (EXTRA_TIME_MINUTES / FULL_MATCH_MINUTES),
i.e. ET goals scored at the exact same per-minute rate as regulation.

A raw audit of the data suggested this might be an underestimate: across
846 matches confirmed to have reached ET (682 real shootouts from
International Shootouts.csv, plus 164 more matches with a genuine
extra-time goal -- minute 91-120 -- in Goalscorers.csv that settled the
tie without a shootout), the observed ET scoring rate was 1.14x the
regulation rate (0.00512 vs 0.00449 goals/min/team), though a naive
binomial test on that ratio only reached p=0.077. That raw check isn't
this project's real validation methodology, so this script does the same
thing the era-weight and hyperparameter candidates went through: leak-free
walk-forward mu, per-match Poisson log loss on the *observed ET score*
under the current fraction vs a set of candidate fractions, block-bootstrap
by fold. Only a candidate whose 95% CI excludes zero should be adopted.

Coverage caveat: walk-forward mu is only available for matches falling in
a walk-forward test-fold year (see validation.get_fold_years) -- so the
matches actually scored here are a subset of the 846, not all of them.
Same limitation validate_in_play.py already accepts for its own join.

Run as: python -m predictor_cs.validate_et_scaling
"""

import numpy as np
import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig, DATA_DIR
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.validation import walk_forward_folds
from predictor_cs.scoreline import score_matrix
from predictor_cs.knockout import EXTRA_TIME_MINUTES
from predictor_cs.in_play import FULL_MATCH_MINUTES

SHOOTOUTS_CSV = f"{DATA_DIR}/International Shootouts.csv"
GOALSCORERS_CSV = f"{DATA_DIR}/Goalscorers.csv"

BASELINE_FRACTION = EXTRA_TIME_MINUTES / FULL_MATCH_MINUTES  # 1/3, current knockout.py behavior
# Grid brackets the NLL-minimizing fraction found by an initial wide sweep
# (0.10-0.40): pooled log loss bottoms out around 0.13, well away from the
# current flat 1/3 assumption.
CANDIDATES = {"f_0.13": 0.13, "f_0.20": 0.20, "f_0.28": 0.28, "f_0.38": 0.38}

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 17


def load_reached_et_matches() -> dict:
    """(date, home, away) -> (home_et_goals, away_et_goals) for every match
    confirmed to have reached extra time: every shootout (default 0-0 ET
    unless a genuine ET goal is also on record) plus every match with a
    goal at minute 91-120 that isn't in the shootout list."""
    so = pd.read_csv(SHOOTOUTS_CSV)
    so["date"] = pd.to_datetime(so["date"])
    shootout_keys = set(zip(so["date"], so["home_team"], so["away_team"]))

    gs = pd.read_csv(GOALSCORERS_CSV)
    gs["date"] = pd.to_datetime(gs["date"])
    et_goals = gs[(gs["minute"] > 90) & (gs["minute"] <= 120)]

    et_goal_counts = {}
    for row in et_goals.itertuples(index=False):
        key = (row.date, row.home_team, row.away_team)
        home_g, away_g = et_goal_counts.get(key, (0, 0))
        if row.team == row.home_team:
            home_g += 1
        else:
            away_g += 1
        et_goal_counts[key] = (home_g, away_g)

    reached_et = shootout_keys | et_goal_counts.keys()
    return {key: et_goal_counts.get(key, (0, 0)) for key in reached_et}


def et_nll(mu_home: np.ndarray, mu_away: np.ndarray, home_g: np.ndarray, away_g: np.ndarray,
           fraction: float, max_goals: int) -> np.ndarray:
    nll = np.empty(len(mu_home))
    for i in range(len(mu_home)):
        m = score_matrix(mu_home[i] * fraction, mu_away[i] * fraction, rho=0.0, max_goals=max_goals)
        nll[i] = -np.log(max(m[int(home_g[i]), int(away_g[i])], 1e-12))
    return nll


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
    reached_et = load_reached_et_matches()
    print(f"Matches confirmed to have reached extra time (shootouts + genuine ET goals): {len(reached_et):,}\n")

    elo_config, form_config, ad_config = EloConfig(), FormConfig(), AttackDefenseConfig()
    played, _future = load_clean_matches()

    rows = []
    for fold_num, (year, _train_result, test_result) in enumerate(
        walk_forward_folds(played, elo_config, form_config, ad_config)
    ):
        t = test_result.match_table.copy()
        t["fold_id"] = fold_num
        rows.append(t)
    all_test = pd.concat(rows, ignore_index=True)

    keys = list(zip(all_test["date"], all_test["home_team"], all_test["away_team"]))
    mask = [k in reached_et for k in keys]
    matched = all_test[mask].reset_index(drop=True)
    et_counts = [reached_et[k] for k, m in zip(keys, mask) if m]

    mu_home = matched["mu_home"].to_numpy()
    mu_away = matched["mu_away"].to_numpy()
    home_et_goals = np.array([h for h, a in et_counts])
    away_et_goals = np.array([a for h, a in et_counts])
    fold_ids = matched["fold_id"].to_numpy()

    years = sorted(matched["date"].dt.year.unique())
    print(f"Reached-ET matches covered by walk-forward test folds: {len(matched):,} "
          f"(years: {years[0]}-{years[-1]}, {len(years)} distinct years)\n")

    max_goals = max(8, int(home_et_goals.max()), int(away_et_goals.max()))

    print("Scoring baseline (current knockout.py fraction = "
          f"{BASELINE_FRACTION:.4f})...")
    base_nll = et_nll(mu_home, mu_away, home_et_goals, away_et_goals, BASELINE_FRACTION, max_goals)
    print(f"Baseline pooled log loss: {base_nll.mean():.4f}\n")

    results = []
    for name, fraction in CANDIDATES.items():
        print(f"Scoring {name}: fraction={fraction}")
        cand_nll = et_nll(mu_home, mu_away, home_et_goals, away_et_goals, fraction, max_goals)
        diff = cand_nll - base_nll  # negative = candidate better
        mean_diff, lo, hi = block_bootstrap_ci(fold_ids, diff, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)

        if hi < 0:
            verdict = "BETTER (significant)"
        elif lo > 0:
            verdict = "WORSE (significant)"
        else:
            verdict = "not distinguishable"
        results.append((name, cand_nll.mean(), mean_diff, lo, hi, verdict))
        print(f"  log_loss={cand_nll.mean():.4f}  diff={mean_diff:+.5f}  "
              f"95% CI=[{lo:+.5f}, {hi:+.5f}]  -> {verdict}\n")

    print("=" * 70)
    print(f"{'variant':<24}{'log_loss':>10}{'vs baseline':>14}{'95% CI':>24}   verdict")
    print(f"{'(baseline)':<24}{base_nll.mean():>10.4f}")
    for name, ll, diff, lo, hi, verdict in results:
        print(f"{name:<24}{ll:>10.4f}{diff:>+14.5f}   [{lo:+.5f}, {hi:+.5f}]  {verdict}")

    print("\nFor context only (not the basis for any verdict above): a raw, "
          "non-bootstrapped audit of\nall 846 reached-ET matches found ET rate "
          "1.14x regulation rate (binomial p=0.077).")


if __name__ == "__main__":
    main()
