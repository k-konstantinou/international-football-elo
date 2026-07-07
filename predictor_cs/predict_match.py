"""
Predict any hypothetical matchup, not just the fixtures baked into the
CSV -- e.g. "what if Brazil played Argentina tomorrow." Reuses the exact
same engines/state as everything else: no separate prediction logic to
keep in sync.

Each matchup is run through `run_features` independently (one at a time,
not batched together), even though that means paying the fitting cost N
times -- if they were batched, a hypothetical result for one matchup would
leak into another's pre-match state within the same batch (e.g. Brazil's
rating after a fictional "Brazil vs Argentina" game would then affect a
later "Brazil vs Germany" prediction in the same list). Isolating each
call sidesteps that.

Run as: python -m predictor_cs.predict_match
"""

from dataclasses import dataclass

import pandas as pd

from predictor_cs.config import EloConfig, FormConfig, AttackDefenseConfig, tournament_tier
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.features import run_features, FeatureResult
from predictor_cs.models.dixon_coles import DixonColesModel
from predictor_cs.scoreline import score_matrix, score_grid


@dataclass
class History:
    """Fitted state as of the end of the loaded dataset -- build once,
    reuse across many predict_match calls."""

    feature_result: FeatureResult
    model: DixonColesModel
    elo_config: EloConfig
    form_config: FormConfig
    attack_defense_config: AttackDefenseConfig


def load_history(
    elo_config: EloConfig | None = None,
    form_config: FormConfig | None = None,
    attack_defense_config: AttackDefenseConfig | None = None,
) -> History:
    elo_config = elo_config or EloConfig()
    form_config = form_config or FormConfig()
    attack_defense_config = attack_defense_config or AttackDefenseConfig()

    played, _future = load_clean_matches()
    feature_result = run_features(played, elo_config, form_config, attack_defense_config)

    model = DixonColesModel(attack_defense_config)
    model.fit(feature_result.match_table)

    return History(feature_result, model, elo_config, form_config, attack_defense_config)


def predict_match(
    history: History,
    home_team: str,
    away_team: str,
    date: str,
    neutral: bool = False,
    tournament: str = "Friendly",
    country: str | None = None,
    top_k: int = 3,
) -> dict:
    """Predict a single hypothetical matchup as of `history`'s state.

    `tournament` affects Elo's K-factor tier and (if a tier-specific rho was
    fit) Dixon-Coles' scoreline correlation -- it doesn't change
    mu_home/mu_away. Default "Friendly" is the lowest-stakes tier, a
    reasonable default for a hypothetical query; friendlies are excluded
    from training data, so this gracefully falls back to whichever
    tier-agnostic behavior each engine has for an unseen tier.

    `country` (the host country, for the confederation feature) defaults to
    `home_team` -- a reasonable assumption for a hypothetical non-neutral
    fixture; pass it explicitly for e.g. a tournament hosted elsewhere.
    """
    hypothetical = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date),
                "home_team": home_team,
                "away_team": away_team,
                "tournament": tournament,
                "neutral": neutral,
                "home_score": float("nan"),
                "away_score": float("nan"),
                "country": country if country is not None else home_team,
            }
        ]
    )

    result = run_features(
        hypothetical,
        history.elo_config,
        history.form_config,
        history.attack_defense_config,
        elo_state=history.feature_result.elo_state,
        form_state=history.feature_result.form_state,
        attack_defense_state=history.feature_result.attack_defense_state,
    )

    row = result.match_table.iloc[0]
    p_away, p_draw, p_home = history.model.predict_proba(result.match_table)[0]
    scorelines = history.model.predict_scorelines(result.match_table, top_k=top_k).iloc[0]

    # Full scoreline grid for the heatmap, using the same tier-specific rho
    # the model's own predictions use.
    rho = history.model.rho_for_tier(tournament_tier(tournament))
    matrix = score_matrix(
        row["mu_home"], row["mu_away"], rho, history.attack_defense_config.max_goals
    )

    return {
        "home_team": home_team,
        "away_team": away_team,
        "date": date,
        "home_elo": row["home_elo_pre"],
        "away_elo": row["away_elo_pre"],
        "home_form_winrate": row["home_form_winrate"],
        "away_form_winrate": row["away_form_winrate"],
        "h2h_home_winrate": row["h2h_home_winrate"],
        "expected_home_goals": row["mu_home"],
        "expected_away_goals": row["mu_away"],
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "top_scorelines": scorelines["top_scorelines"],
        "score_grid": score_grid(matrix),
    }


def _print_prediction(pred: dict) -> None:
    top = ", ".join(f"{h}-{a} ({p*100:.0f}%)" for (h, a), p in pred["top_scorelines"])
    print(f"{pred['date']}  {pred['home_team']} vs {pred['away_team']}")
    print(f"  Elo: {pred['home_elo']:.0f} vs {pred['away_elo']:.0f}")
    print(
        f"  xG: {pred['expected_home_goals']:.2f} - {pred['expected_away_goals']:.2f}   "
        f"W/D/L: {pred['p_home_win']*100:.0f}/{pred['p_draw']*100:.0f}/{pred['p_away_win']*100:.0f}"
    )
    print(f"  Top scorelines: {top}")
    print()


if __name__ == "__main__":
    history = load_history()

    example_matchups = [
        dict(home_team="Brazil", away_team="Argentina", date="2026-08-15", neutral=False),
        dict(home_team="Germany", away_team="Italy", date="2026-09-10", neutral=True, tournament="UEFA Nations League"),
        dict(home_team="Nepal", away_team="Bhutan", date="2026-08-01", neutral=False),
    ]
    for matchup in example_matchups:
        _print_prediction(predict_match(history, **matchup))
