"""
Flask API + server-rendered shell for running a single hypothetical
matchup through the fitted predictor_cs pipeline and viewing the result.

History (Elo/form/attack-defense state fit on all played history) is built
once at process startup and reused for every request -- rebuilding it per
request would mean re-running Elo/form/attack-defense over ~31k matches on
every single prediction, which is both slow and pointless since the
underlying history doesn't change between requests.

Run as: python -m webapp.app
"""

import os

from flask import Flask, jsonify, render_template, request

from predictor_cs.config import AttackDefenseConfig
from predictor_cs.data_loading import load_clean_matches
from predictor_cs.predict_match import History, load_history, predict_match
from predictor_cs.bootstrap import run_bootstrap, predict_with_uncertainty
from predictor_cs.in_play import predict_in_play
from predictor_cs.knockout import predict_knockout_match, predict_live_knockout_match

# How many parametric-bootstrap replicates back the uncertainty bands. Each
# one refits the attack/defense engine over all history, so this is the main
# cost of the (opt-in, lazily built, then cached) uncertainty path -- 300 is
# a balance between a stable band and a tolerable one-time build.
N_BOOTSTRAP_REPLICATES = 300

# Representative raw tournament strings for each tier, chosen so
# config.tournament_tier() classifies them as intended -- the frontend only
# exposes the tier concept, not the messy raw tournament-name space.
TIER_CHOICES = {
    "friendly": "Friendly",
    "minor_regional": "Baltic Cup",
    "qualifiers": "FIFA World Cup qualification",
    "continental_finals": "UEFA Euro",
    "world_cup_finals": "FIFA World Cup",
}

app = Flask(__name__)

_history: History | None = None
_teams: list[str] = []
_replicates: list | None = None
_ad_config = AttackDefenseConfig()


def get_history() -> History:
    global _history
    if _history is None:
        _history = load_history()
    return _history


def get_teams() -> list[str]:
    global _teams
    if not _teams:
        played, _future = load_clean_matches()
        _teams = sorted(set(played["home_team"]) | set(played["away_team"]))
    return _teams


def get_replicates() -> list:
    """Bootstrap replicates for uncertainty bands, built once on first
    request and cached (the build refits attack/defense N times over all
    history, so it's slow -- kept off the default prediction path)."""
    global _replicates
    if _replicates is None:
        played, _future = load_clean_matches()
        _replicates = run_bootstrap(played, _ad_config, n_replicates=N_BOOTSTRAP_REPLICATES)
    return _replicates


@app.route("/")
def index():
    return render_template("index.html", teams=get_teams(), tiers=list(TIER_CHOICES.keys()))


@app.route("/api/teams")
def api_teams():
    return jsonify(get_teams())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(force=True)

    home_team = body.get("home_team")
    away_team = body.get("away_team")
    date = body.get("date")
    neutral = bool(body.get("neutral", False))
    tier = body.get("tier", "friendly")
    include_uncertainty = bool(body.get("uncertainty", False))
    live = body.get("live")  # {"current_home", "current_away", "minute"} or None
    knockout = bool(body.get("knockout", False))

    if not home_team or not away_team or not date:
        return jsonify({"error": "home_team, away_team, and date are required"}), 400
    if home_team == away_team:
        return jsonify({"error": "home_team and away_team must be different"}), 400
    known_teams = get_teams()
    unknown = [t for t in (home_team, away_team) if t not in known_teams]
    if unknown:
        return jsonify({"error": f"unknown team(s): {', '.join(unknown)}"}), 400

    tournament = TIER_CHOICES.get(tier, "Friendly")

    if live and knockout:
        return _live_knockout_response(home_team, away_team, date, neutral, tournament, live)

    if live:
        return _live_response(home_team, away_team, date, neutral, tournament, live)

    if knockout:
        return _knockout_response(home_team, away_team, date, neutral, tournament)

    result = predict_match(
        get_history(),
        home_team=home_team,
        away_team=away_team,
        date=date,
        neutral=neutral,
        tournament=tournament,
        top_k=5,
    )

    # top_scorelines is a list of ((home_goals, away_goals), probability)
    # tuples -- not JSON-serializable as-is.
    result["top_scorelines"] = [
        {"home_goals": h, "away_goals": a, "probability": p}
        for (h, a), p in result["top_scorelines"]
    ]

    if include_uncertainty:
        result["uncertainty"] = _uncertainty_bands(
            home_team, away_team, date, neutral, tournament
        )

    return jsonify(result)


def _live_response(home_team, away_team, date, neutral, tournament, live):
    """Handle a live/in-play request: validate the score+minute inputs, run
    the in-play forecast, and return it with the top scorelines serialized."""
    try:
        current_home = int(live.get("current_home"))
        current_away = int(live.get("current_away"))
        minute = float(live.get("minute"))
    except (TypeError, ValueError):
        return jsonify({"error": "live requires numeric current_home, current_away, and minute"}), 400
    if current_home < 0 or current_away < 0:
        return jsonify({"error": "scores cannot be negative"}), 400
    if not (0 <= minute <= 90):
        return jsonify({
            "error": "minute must be between 0 and 90 -- extra time isn't modeled yet, "
                     "so minutes past 90 would silently report a false 'match over' result"
        }), 400

    result = predict_in_play(
        get_history(),
        home_team=home_team, away_team=away_team, date=date,
        current_home=current_home, current_away=current_away, minutes_played=minute,
        neutral=neutral, tournament=tournament, top_k=5,
    )
    result["top_scorelines"] = [
        {"home_goals": h, "away_goals": a, "probability": p}
        for (h, a), p in result["top_scorelines"]
    ]
    return jsonify(result)


def _live_knockout_response(home_team, away_team, date, neutral, tournament, live):
    """Handle a combined live + knockout request: validate the score+minute
    inputs (extra time allowed, up to 120'), run the live knockout-
    advancement forecast, and return it with the top scorelines
    serialized."""
    try:
        current_home = int(live.get("current_home"))
        current_away = int(live.get("current_away"))
        minute = float(live.get("minute"))
    except (TypeError, ValueError):
        return jsonify({"error": "live requires numeric current_home, current_away, and minute"}), 400
    if current_home < 0 or current_away < 0:
        return jsonify({"error": "scores cannot be negative"}), 400
    if not (0 <= minute <= 120):
        return jsonify({
            "error": "minute must be between 0 and 120 for a knockout match "
                     "(90 regulation + 30 extra time)"
        }), 400

    result = predict_live_knockout_match(
        get_history(),
        home_team=home_team, away_team=away_team, date=date,
        current_home=current_home, current_away=current_away, minutes_played=minute,
        neutral=neutral, tournament=tournament,
    )
    result["top_scorelines"] = [
        {"home_goals": h, "away_goals": a, "probability": p}
        for (h, a), p in result["top_scorelines"]
    ]
    return jsonify(result)


def _knockout_response(home_team, away_team, date, neutral, tournament):
    """Handle a knockout-stage request: no draws possible, so return
    P(each team advances) broken down by regulation/extra-time/penalties
    instead of the normal 90-minute W/D/L."""
    result = predict_knockout_match(
        get_history(),
        home_team=home_team, away_team=away_team, date=date,
        neutral=neutral, tournament=tournament,
    )
    result["top_scorelines"] = [
        {"home_goals": h, "away_goals": a, "probability": p}
        for (h, a), p in result["top_scorelines"]
    ]
    return jsonify(result)


def _uncertainty_bands(home_team, away_team, date, neutral, tournament) -> dict:
    """5th/50th/95th-percentile bands for each outcome probability and each
    expected-goals value, across the bootstrap replicates. Presented as an
    honest uncertainty range around the point prediction -- the median here
    is close to, but not identical to, predict_match's point estimate (that
    uses tier-specific rho; the bootstrap uses a global rho per replicate)."""
    df = predict_with_uncertainty(
        get_replicates(), _ad_config, home_team, away_team, date,
        neutral=neutral, tournament=tournament,
    )
    cols = ["p_home_win", "p_draw", "p_away_win", "mu_home", "mu_away"]
    q = df[cols].quantile([0.05, 0.5, 0.95])
    return {
        col: {"lo": float(q.loc[0.05, col]), "mid": float(q.loc[0.5, col]), "hi": float(q.loc[0.95, col])}
        for col in cols
    }


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5050)
