"""
Joint tuning of the three Elo update weights -- per-tier K, the goal-margin
multiplier, and the Elo era weight -- plus home_advantage, with a held-out
recent period to check the winner on.

    delta = K[tier] * margin_multiplier(|goal_diff|) * era_weight(year) * (actual - expected)

Parameterization (few parameters per weight set, the 2026-07 config included as
an exact special case):

- K: `k_qualifiers` (the K of the largest tier, which carries the overall
  learning-rate scale) times a ratio per other tier (`r_wc`, `r_cont`,
  `r_minor`). 2026-07: 38.356 x (1.5, 1.25, 0.75). The friendly tier is
  unused (friendlies are excluded) and pinned at 0.5 x k_qualifiers.
- Margin: 1 for a margin <= 1, `1 + a` for a 2-goal margin, and
  `1 + a * (1 + s * (n - 1))` for n >= 3. The World-Football-Elo formula it used
  (1 / 1.5 / (11 + n) / 8) is exactly a = 0.5, s = 0.25.
- Era (Elo only -- the attack/defense engine keeps the global
  ERA_WEIGHT_SCHEDULE): the step schedule, flat (no weighting), or a smooth curve
  `floor + (1 - floor) * 2 ** (-(2020 - year) / half_life)` for years
  before 2020 and 1.0 from 2020 on.

Scale anchors: margin = 1.0 for a 1-goal margin and era = 1.0 for 2020+, so
K alone carries the overall scale.

Objective: pooled walk-forward log loss of the multinomial logit model over
the fold years <= TUNING_LAST_YEAR only. Not Dixon-Coles: that model only
reads mu_home / mu_away from the attack/defense engine, so no Elo
parameter can change its predictions. Years after TUNING_LAST_YEAR are a
holdout, scored once on the winner by the `confirm` step.

Speed trick for the search: an expanding-window fold (train on everything
before year Y, then continue the engines through Y) produces exactly the
same pre-match features as one chronological pass over all matches. So the
form and attack/defense features are computed once, and each trial only
re-runs a vectorised-input Elo pass, then refits the logit per fold.

Outcome (2026-12): adopted -- see the tuning note on config.EloConfig. The
search compared against PREVIOUS (the 2026-07 config); the adopted values
are ADOPTED. `confirm-adopted` re-scores ADOPTED vs PREVIOUS on the real
pipeline.

Run as:
    python -m predictor_cs.tune_elo_weights search [n_random] [n_local]
    python -m predictor_cs.tune_elo_weights extend <stage1_csv> [n_random] [n_local]
    python -m predictor_cs.tune_elo_weights confirm-adopted
    python -m predictor_cs.tune_elo_weights confirm <search_csv>
"""

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import predictor_cs.elo as elo_module
from predictor_cs.config import (
    EloConfig,
    margin_multiplier,
    FormConfig,
    AttackDefenseConfig,
    tournament_tier,
    era_weight as schedule_era_weight,
    home_advantage_scale,
)
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.form_features import run_form_features
from predictor_cs.attack_defense import run_attack_defense
from predictor_cs.models.base import build_features
from predictor_cs.validation import get_fold_years, walk_forward_folds
from predictor_cs.metrics import LABELS, evaluate_all

TUNING_LAST_YEAR = 2019  # folds after this are the untouched holdout
ERA_FULL_WEIGHT_YEAR = 2020
TUNING_RESULTS_DIR = Path(__file__).resolve().parent.parent / "tuning_results"

K_TIERS = ["world_cup_finals", "continental_finals", "qualifiers", "minor_regional", "friendly"]


# --- Parameterization --------------------------------------------------------


@dataclass(frozen=True)
class EloWeightParams:
    home_advantage: float
    k_qualifiers: float
    r_wc: float
    r_cont: float
    r_minor: float
    margin_a: float
    margin_s: float
    era_mode: str  # "steps" (ERA_WEIGHT_SCHEDULE), "smooth", or "flat" (no era weighting)
    era_floor: float = 0.0  # smooth mode only
    era_half_life: float = 28.0  # smooth mode only, in years


_BASE = EloConfig()

# The config before this tuning (2026-07 values): the baseline every trial
# and the confirm step compare against. Kept explicit, since EloConfig's
# defaults are now the adopted values (ADOPTED below).
PREVIOUS = EloWeightParams(
    home_advantage=128.07,
    k_qualifiers=38.356,
    r_wc=1.5,
    r_cont=1.25,
    r_minor=0.75,
    margin_a=0.5,
    margin_s=0.25,
    era_mode="steps",
)
CURRENT = PREVIOUS  # name used in the search CSVs' "current" stage

# Adopted 2026-12: the search winner, rounded, with Elo era weighting off.
ADOPTED = EloWeightParams(
    home_advantage=84.28,
    k_qualifiers=54.83,
    r_wc=70.83 / 54.83,
    r_cont=39.61 / 54.83,
    r_minor=51.75 / 54.83,
    margin_a=0.35,
    margin_s=1.48,
    era_mode="flat",
)


def smooth_era_weight(year: int, floor: float, half_life: float,
                      full_weight_year: int = ERA_FULL_WEIGHT_YEAR) -> float:
    """Rises from `floor` (distant past) to 1.0 at `full_weight_year`, closing
    half the remaining gap every `half_life` years. 1.0 from full_weight_year on."""
    if year >= full_weight_year:
        return 1.0
    return floor + (1.0 - floor) * 2.0 ** (-(full_weight_year - year) / half_life)


def era_weight_fn(params: EloWeightParams):
    if params.era_mode == "steps":
        return schedule_era_weight
    if params.era_mode == "flat":
        return lambda year: 1.0
    return lambda year: smooth_era_weight(year, params.era_floor, params.era_half_life)


def k_factors_from(params: EloWeightParams) -> dict:
    k = params.k_qualifiers
    return {
        "world_cup_finals": k * params.r_wc,
        "continental_finals": k * params.r_cont,
        "qualifiers": k,
        "minor_regional": k * params.r_minor,
        "friendly": k * 0.5,  # unused: friendlies are excluded from the data
    }


def elo_config_from(params: EloWeightParams) -> EloConfig:
    """EloConfig for these params. Era weighting stays switched on in the
    config and is routed through elo_era() (which returns 1.0 for "flat")."""
    return EloConfig(
        home_advantage=params.home_advantage,
        k_factors=k_factors_from(params),
        margin_a=params.margin_a,
        margin_s=params.margin_s,
        use_era_weight=True,
    )


@contextmanager
def elo_era(params: EloWeightParams):
    """Point the Elo engine (only) at this trial's era weighting. The
    attack/defense engine imported its own reference to the global schedule
    and is unaffected."""
    original = elo_module.era_weight
    elo_module.era_weight = era_weight_fn(params)
    try:
        yield
    finally:
        elo_module.era_weight = original


# --- Fast single-pass Elo for the search -------------------------------------


@dataclass
class Prepared:
    played: pd.DataFrame
    X: pd.DataFrame  # build_features output; elo_diff column swapped per trial
    y: np.ndarray
    years: np.ndarray
    home_idx: np.ndarray
    away_idx: np.ndarray
    n_teams: int
    tier_idx: np.ndarray
    abs_margin: np.ndarray
    neutral: np.ndarray
    ha_scale: np.ndarray
    actual: np.ndarray
    overrides: list  # (first match position at/after cutoff, successor idx, predecessor idx)


def prepare(played: pd.DataFrame) -> Prepared:
    """Everything that doesn't depend on Elo parameters, computed once."""
    form = run_form_features(played, FormConfig()).match_table
    ad = run_attack_defense(played, AttackDefenseConfig()).match_table
    table = pd.concat(
        [
            played.reset_index(drop=True),
            form.drop(columns=["date", "home_team", "away_team"]).reset_index(drop=True),
            ad.drop(columns=["date", "home_team", "away_team"]).reset_index(drop=True),
        ],
        axis=1,
    )
    table["elo_diff"] = 0.0
    X = build_features(table)

    teams = pd.Index(pd.unique(pd.concat([played["home_team"], played["away_team"]])))
    extra = [t for s, (p, _) in _BASE.succession_overrides.items() for t in (s, p) if t not in teams]
    teams = teams.append(pd.Index(extra))

    overrides = []
    dates = played["date"].to_numpy()
    for succ, (pred, cutoff) in _BASE.succession_overrides.items():
        pos = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(cutoff)), side="left"))
        overrides.append((pos, teams.get_loc(succ), teams.get_loc(pred)))
    overrides.sort()

    hs, aws = played["home_score"].to_numpy(), played["away_score"].to_numpy()
    return Prepared(
        played=played,
        X=X,
        y=played["result"].to_numpy() if "result" in played else np.where(hs > aws, "H", np.where(hs < aws, "A", "D")),
        years=played["date"].dt.year.to_numpy(),
        home_idx=teams.get_indexer(played["home_team"]),
        away_idx=teams.get_indexer(played["away_team"]),
        n_teams=len(teams),
        tier_idx=played["tournament"].apply(lambda t: K_TIERS.index(tournament_tier(t))).to_numpy(),
        abs_margin=np.abs(hs - aws).astype(int),
        neutral=played["neutral"].astype(bool).to_numpy(),
        ha_scale=np.array([home_advantage_scale(d) for d in played["date"]]),
        actual=np.where(hs > aws, 1.0, np.where(hs < aws, 0.0, 0.5)),
        overrides=overrides,
    )


def fast_elo(prep: Prepared, params: EloWeightParams) -> tuple[np.ndarray, np.ndarray]:
    """Same update as elo.run_elo over all matches in one pass. Returns
    (elo_diff, expected_home) pre-match arrays."""
    k_vec = np.array([k_factors_from(params)[t] for t in K_TIERS])
    margin_lut = np.array([margin_multiplier(n, params.margin_a, params.margin_s)
                           for n in range(prep.abs_margin.max() + 1)])
    era = era_weight_fn(params)
    year_lut = {y: era(int(y)) for y in np.unique(prep.years)}
    step = (k_vec[prep.tier_idx] * margin_lut[prep.abs_margin]
            * np.array([year_lut[y] for y in prep.years])).tolist()
    home_adv = np.where(prep.neutral, 0.0, params.home_advantage * prep.ha_scale).tolist()

    ratings = [1500.0] * prep.n_teams
    seen = [False] * prep.n_teams
    hi_l, ai_l, act_l = prep.home_idx.tolist(), prep.away_idx.tolist(), prep.actual.tolist()
    n = len(hi_l)
    diff = [0.0] * n
    exp_home = [0.0] * n
    ov = list(prep.overrides)
    ov_i = 0
    for i in range(n):
        while ov_i < len(ov) and ov[ov_i][0] <= i:
            _, succ, pred = ov[ov_i]
            if seen[pred]:
                ratings[succ] = ratings[pred]
                seen[succ] = True
            ov_i += 1
        h, a = hi_l[i], ai_l[i]
        rh, ra = ratings[h], ratings[a]
        e = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv[i]) - ra) / 400.0))
        d = step[i] * (act_l[i] - e)
        ratings[h] = rh + d
        ratings[a] = ra - d
        seen[h] = seen[a] = True
        diff[i] = rh - ra
        exp_home[i] = e
    return np.array(diff), np.array(exp_home)


def _nll(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(LABELS, y)  # LABELS is sorted: A, D, H
    return -np.log(np.clip(probs[np.arange(len(y)), idx], 1e-12, None))


def proxy_score(prep: Prepared, params: EloWeightParams, fold_years: list[int]) -> dict:
    """Pooled walk-forward log loss over `fold_years`: multinomial logit
    (primary) and the naive Elo model (pure-Elo diagnostic)."""
    elo_diff, exp_home = fast_elo(prep, params)
    X = prep.X.to_numpy(copy=True)
    # elo_diff / 100 only so lbfgs converges in ~150 instead of ~700+
    # iterations; pooled log loss is unchanged to ~5e-5 (the unscaled fit
    # is the less converged one). The real-pipeline confirm step is unscaled.
    X[:, list(prep.X.columns).index("elo_diff")] = elo_diff / 100.0
    logit_nll, naive_nll = [], []
    for year in fold_years:
        train = prep.years < year
        test = prep.years == year
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X[train], prep.y[train])
        cols = [list(clf.classes_).index(l) for l in LABELS]
        logit_nll.append(_nll(prep.y[test], clf.predict_proba(X[test])[:, cols]))

        draw = float(np.mean(prep.y[train] == "D"))
        p_home = np.clip(exp_home[test] - 0.5 * draw, 0.0, 1.0 - draw)
        naive = np.column_stack([1.0 - draw - p_home, np.full(test.sum(), draw), p_home])
        naive_nll.append(_nll(prep.y[test], naive))
    return {
        "logit_log_loss": float(np.concatenate(logit_nll).mean()),
        "naive_log_loss": float(np.concatenate(naive_nll).mean()),
    }


# --- Search ------------------------------------------------------------------

RANGES = {
    "home_advantage": (50.0, 200.0),
    "k_qualifiers": (15.0, 80.0),
    "r_wc": (0.75, 2.5),
    "r_cont": (0.75, 2.0),
    "r_minor": (0.4, 1.25),
    "margin_a": (0.0, 1.5),
    "margin_s": (0.0, 0.6),
    "era_floor": (0.0, 0.6),
    "era_half_life": (5.0, 80.0),
}
# Stage-2 box: the stage-1 winner sat on the upper bound of margin_s,
# era_floor and era_half_life and the lower bound of r_cont, so the search
# was re-run (seeded with the stage-1 trials) with those ranges widened --
# era up to completely flat weighting (floor 1.0).
WIDE_RANGES = {
    **RANGES,
    "k_qualifiers": (15.0, 120.0),
    "r_cont": (0.3, 2.0),
    "r_minor": (0.3, 1.5),
    "margin_a": (0.0, 2.5),
    "margin_s": (0.0, 1.5),
    "era_floor": (0.0, 1.0),
    "era_half_life": (5.0, 300.0),
}
P_STEPS = 0.25  # share of random trials that keep the current step era schedule


def sample_params(rng: np.random.Generator, ranges: dict = RANGES) -> EloWeightParams:
    u = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in ranges.items()}
    era_mode = "steps" if rng.random() < P_STEPS else "smooth"
    return EloWeightParams(era_mode=era_mode, **u)


def perturb(params: EloWeightParams, rng: np.random.Generator, scale: float,
            ranges: dict = RANGES) -> EloWeightParams:
    """Local move: Gaussian step of `scale` x range width per parameter, clipped."""
    d = asdict(params)
    for k, (lo, hi) in ranges.items():
        d[k] = float(np.clip(d[k] + rng.normal(0, scale * (hi - lo)), lo, hi))
    if rng.random() < 0.1:
        d["era_mode"] = "smooth" if d["era_mode"] == "steps" else "steps"
    return EloWeightParams(**d)


_PREP = None
_FOLDS = None


def _init_worker():
    global _PREP, _FOLDS
    played, _ = load_clean_matches()
    _PREP = prepare(played)
    _FOLDS = [y for y in get_fold_years() if y <= TUNING_LAST_YEAR]


def _score_worker(params: EloWeightParams) -> dict:
    t0 = time.time()
    score = proxy_score(_PREP, params, _FOLDS)
    return {**asdict(params), **score, "seconds": round(time.time() - t0, 2)}


def search(n_random: int, n_local: int, seed: int = 2026, workers: int = 10, batch: int = 10,
           ranges: dict = RANGES, seed_csv: str | None = None) -> Path:
    """Random search, then batched local refinement around the incumbent.
    Every trial is appended to the CSV as soon as its batch finishes. With
    `seed_csv`, an earlier run's trials are carried into this CSV first
    (stage column kept) so the local stage starts from its best."""
    from multiprocessing import Pool

    folds = [y for y in get_fold_years() if y <= TUNING_LAST_YEAR]
    TUNING_RESULTS_DIR.mkdir(exist_ok=True)
    out = TUNING_RESULTS_DIR / f"elo_weights_{datetime.now():%Y%m%d_%H%M%S}.csv"
    print(f"Tuning folds ({len(folds)}): {folds}\nWriting trials to {out}\n", flush=True)

    rng = np.random.default_rng(seed)
    rows: list = []
    if seed_csv:
        rows = pd.read_csv(seed_csv).to_dict("records")

    def record(stage, results):
        for r in results:
            rows.append({"trial": len(rows), "stage": stage, **r})
        pd.DataFrame(rows).to_csv(out, index=False)

    t_start = time.time()
    with Pool(workers, initializer=_init_worker) as pool:
        if not rows:
            record("current", pool.map(_score_worker, [CURRENT]))
        print(f"[current] logit_log_loss={rows[0]['logit_log_loss']:.5f}", flush=True)

        randoms = [sample_params(rng, ranges) for _ in range(n_random)]
        for i in range(0, n_random, batch * workers):
            record("random" if not seed_csv else "random_wide", pool.map(_score_worker, randoms[i:i + batch * workers]))
            best = min(rows, key=lambda r: r["logit_log_loss"])
            print(f"[random {min(i + batch * workers, n_random)}/{n_random}] "
                  f"best={best['logit_log_loss']:.5f}  ({time.time() - t_start:.0f}s)", flush=True)

        # Local refinement: each round perturbs the current best `workers`
        # times, with the step size shrinking from 12% to 2% of each range.
        n_rounds = max(1, n_local // workers)
        for j in range(n_rounds):
            best_row = min(rows, key=lambda r: r["logit_log_loss"])
            incumbent = EloWeightParams(**{k: best_row[k] for k in EloWeightParams.__dataclass_fields__})
            scale = 0.10 * (1 - j / n_rounds) + 0.02
            record("local" if not seed_csv else "local_wide",
                   pool.map(_score_worker, [perturb(incumbent, rng, scale, ranges) for _ in range(workers)]))
            print(f"[local round {j + 1}/{n_rounds}] best="
                  f"{min(r['logit_log_loss'] for r in rows):.5f}  ({time.time() - t_start:.0f}s)", flush=True)

    best = min(rows, key=lambda r: r["logit_log_loss"])
    print(f"\nBest: {best}\ncurrent logit_log_loss={rows[0]['logit_log_loss']:.5f}")
    print(f"Saved {len(rows)} trials to {out}")
    return out


# --- Confirmation on the real pipeline ---------------------------------------


def fold_predictions(played, params: EloWeightParams) -> list:
    """Run compare_models' full model set through the real walk-forward
    folds with this Elo parameterization. Returns [(year, {model: probs}, y)]."""
    from predictor_cs.compare_models import build_models, AVERAGE_ENSEMBLE_NAME

    ad_config, form_config = AttackDefenseConfig(), FormConfig()
    out = []
    with elo_era(params):
        for year, train_result, test_result in walk_forward_folds(
            played, elo_config_from(params), form_config, ad_config
        ):
            models = build_models(ad_config)
            probs = {}
            for name, model in models.items():
                model.fit(train_result.match_table)
                probs[name] = model.predict_proba(test_result.match_table)
            probs[AVERAGE_ENSEMBLE_NAME] = np.mean([probs[n] for n in models], axis=0)
            out.append((year, probs, test_result.match_table["result"].to_numpy()))
    return out


WEIGHT_SETS = {
    "K (scale + tier ratios)": ["k_qualifiers", "r_wc", "r_cont", "r_minor"],
    "margin": ["margin_a", "margin_s"],
    "era": ["era_mode", "era_floor", "era_half_life"],
    "home_advantage": ["home_advantage"],
}


def params_from_row(row) -> EloWeightParams:
    return EloWeightParams(**{k: row[k] for k in EloWeightParams.__dataclass_fields__})


def _with(base: EloWeightParams, donor: EloWeightParams, keys: list) -> EloWeightParams:
    return replace(base, **{k: getattr(donor, k) for k in keys})


def ablation(winner: EloWeightParams) -> list:
    """Tuning-fold proxy score of: the winner with each weight set reverted
    to current ("drop"), and current with only that set taken from the
    winner ("add")."""
    variants = [("current", CURRENT), ("winner", winner)]
    for name, keys in WEIGHT_SETS.items():
        variants.append((f"winner, {name} reverted to current", _with(winner, CURRENT, keys)))
        variants.append((f"current + winner's {name} only", _with(CURRENT, winner, keys)))
    from multiprocessing import Pool
    with Pool(min(10, len(variants)), initializer=_init_worker) as pool:
        scores = pool.map(_score_worker, [p for _, p in variants])
    return [(name, s["logit_log_loss"]) for (name, _), s in zip(variants, scores)]


def _fold_predictions_worker(params: EloWeightParams) -> list:
    played, _ = load_clean_matches()
    return fold_predictions(played, params)


def _block_ci(fold_ids, diff, n_rep=2000, seed=7):
    from predictor_cs.validate_config import block_bootstrap_ci
    return block_bootstrap_ci(fold_ids, diff, n_rep, seed)


def confirm(search_csv: str) -> None:
    import pickle
    from multiprocessing import Pool
    from predictor_cs.compare_models import AVERAGE_ENSEMBLE_NAME

    trials = pd.read_csv(search_csv)
    trials = trials.sort_values("logit_log_loss").reset_index(drop=True)
    current_ll = float(trials.loc[trials["stage"] == "current", "logit_log_loss"].iloc[0])
    winner = params_from_row(trials.iloc[0])

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"{len(trials)} trials from {search_csv}")
    print(f"current (tuning-fold proxy): {current_ll:.5f}")
    print("\nTop 10 trials (tuning-fold multinomial-logit log loss):")
    cols = list(EloWeightParams.__dataclass_fields__) + ["logit_log_loss"]
    print(trials[cols].head(10).round(4).to_string())
    top = trials.head(max(10, len(trials) // 100))  # top 1% (at least 10)
    print(f"\nTop-10 spread: {trials['logit_log_loss'].iloc[9] - trials['logit_log_loss'].iloc[0]:.5f}; "
          f"top-{len(top)} spread: {top['logit_log_loss'].iloc[-1] - top['logit_log_loss'].iloc[0]:.5f}")
    print(f"Top-{len(top)} parameter ranges (min / median / max):")
    for k in RANGES:
        print(f"  {k:<15} {top[k].min():8.3f} {top[k].median():8.3f} {top[k].max():8.3f}   "
              f"(stage 1 {RANGES[k][0]}-{RANGES[k][1]}, stage 2 {WIDE_RANGES[k][0]}-{WIDE_RANGES[k][1]})")
    print(f"  era_mode        {top['era_mode'].value_counts().to_dict()}")

    print("\nAblation on tuning folds (proxy):")
    for name, ll in ablation(winner):
        print(f"  {name:<50} {ll:.5f}  ({ll - current_ll:+.5f} vs current)")

    print("\nReal pipeline (all models, all folds) for current and winner...", flush=True)
    t0 = time.time()
    with Pool(2) as pool:
        base_folds, win_folds = pool.map(_fold_predictions_worker, [CURRENT, winner])
    print(f"  done in {time.time() - t0:.0f}s")
    cache = Path(search_csv).with_suffix(".confirm.pkl")
    cache.write_bytes(pickle.dumps({"winner": winner, "current": base_folds, "candidate": win_folds}))

    report_real_pipeline(base_folds, win_folds)


def report_real_pipeline(base_folds: list, win_folds: list) -> None:
    from predictor_cs.compare_models import AVERAGE_ENSEMBLE_NAME

    years = np.concatenate([[y] * len(yt) for y, _, yt in base_folds])
    y_all = np.concatenate([yt for _, _, yt in base_folds])
    assert np.array_equal(y_all, np.concatenate([yt for _, _, yt in win_folds]))
    models = list(base_folds[0][1].keys())

    for split, mask in [("TUNING folds (<= %d)" % TUNING_LAST_YEAR, years <= TUNING_LAST_YEAR),
                        ("HOLDOUT folds (> %d)" % TUNING_LAST_YEAR, years > TUNING_LAST_YEAR)]:
        print(f"\n=== {split}: n={mask.sum()} matches, {len(np.unique(years[mask]))} folds ===")
        rows = []
        for m in models:
            pb = np.concatenate([fp[m] for _, fp, _ in base_folds])
            pw = np.concatenate([fp[m] for _, fp, _ in win_folds])
            mb, mw = evaluate_all(y_all[mask], pb[mask]), evaluate_all(y_all[mask], pw[mask])
            diff = _nll(y_all[mask], pw[mask]) - _nll(y_all[mask], pb[mask])
            mean, lo, hi = _block_ci(years[mask], diff)
            rows.append({"model": m,
                         **{f"{k}_cur": mb[k] for k in ["log_loss", "rps", "ece", "accuracy"]},
                         **{f"{k}_new": mw[k] for k in ["log_loss", "rps", "ece", "accuracy"]},
                         "dLL": mean, "ci_lo": lo, "ci_hi": hi})
        print(pd.DataFrame(rows).set_index("model").round(5).to_string())

    # 7 year-blocks is a coarse bootstrap on the holdout; a match-level
    # bootstrap (ignores within-year correlation) as a sensitivity check.
    hold = years > TUNING_LAST_YEAR
    print("\nHoldout sensitivity (multinomial_logit, average_ensemble), match-level bootstrap:")
    for m in ["multinomial_logit", AVERAGE_ENSEMBLE_NAME]:
        pb = np.concatenate([fp[m] for _, fp, _ in base_folds])[hold]
        pw = np.concatenate([fp[m] for _, fp, _ in win_folds])[hold]
        diff = _nll(y_all[hold], pw) - _nll(y_all[hold], pb)
        mean, lo, hi = _block_ci(np.arange(hold.sum()), diff)
        print(f"  {m:<20} dLL={mean:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "search"
    if cmd == "search":
        n_random = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
        n_local = int(sys.argv[3]) if len(sys.argv) > 3 else 300
        search(n_random, n_local)
    elif cmd == "extend":  # extend <stage1_csv> [n_random] [n_local]
        search(int(sys.argv[3]) if len(sys.argv) > 3 else 500,
               int(sys.argv[4]) if len(sys.argv) > 4 else 300,
               seed=2027, ranges=WIDE_RANGES, seed_csv=sys.argv[2])
    elif cmd == "confirm":
        confirm(sys.argv[2])
    elif cmd == "confirm-adopted":
        from multiprocessing import Pool
        with Pool(2) as pool:
            prev_folds, new_folds = pool.map(_fold_predictions_worker, [PREVIOUS, ADOPTED])
        report_real_pipeline(prev_folds, new_folds)
    else:
        raise SystemExit(f"unknown command {cmd!r}")
