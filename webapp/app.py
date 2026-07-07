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

from flask import Flask, jsonify, render_template, request

from predictor_cs.data_loading import load_clean_matches
from predictor_cs.predict_match import History, load_history, predict_match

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

    if not home_team or not away_team or not date:
        return jsonify({"error": "home_team, away_team, and date are required"}), 400
    if home_team == away_team:
        return jsonify({"error": "home_team and away_team must be different"}), 400

    tournament = TIER_CHOICES.get(tier, "Friendly")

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

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5050)
