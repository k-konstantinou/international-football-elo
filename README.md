# International Football Elo

A statistical model that predicts **international football matches**: win/draw/loss probabilities, expected goals and most-likely scorelines. It's built on Elo ratings and a Dixon–Coles attack/defence model, trained on international results since 1950 and evaluated with a walk-forward backtest.

<p align="center"><img src="docs/webapp.png" width="520" alt="Match predictor web app: Brazil vs Argentina"></p>

## What it does

- **Elo ratings** for every national team, with era weighting, tournament-tier weighting, goal-difference multipliers and home advantage
- **Form** and **attack/defence strength** features
- **Dixon–Coles scoreline model**: expected goals for each side → full scoreline probability matrix → W/D/L and most-likely scores
- **Knockout mode**: converts a 90-minute prediction into P(team advances), via extra time and penalties
- **In-play mode**: updates the forecast from the current score and minute
- **Uncertainty bands** from a parametric bootstrap
- **Web app** (Flask) to run any hypothetical matchup

## How it's evaluated

Models are compared on identical **walk-forward folds**: each fold trains on every match before the test year and predicts only that year, so nothing from the future leaks into training. There are 27 test years from 1970 to 2026, sparse in the distant past and every year from 2015.

Pooled results over **14,627 test matches** (lower is better except ROC-AUC and accuracy):

| Model | Log loss | RPS | Brier | ECE | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|
| **Average ensemble** | **0.865** | **0.171** | **0.507** | **0.007** | **0.740** | 0.608 |
| Multinomial logit | 0.867 | 0.171 | 0.508 | 0.012 | 0.739 | 0.606 |
| Stacked ensemble | 0.868 | 0.171 | 0.508 | 0.015 | 0.738 | **0.609** |
| Ordinal logit | 0.869 | 0.172 | 0.509 | 0.014 | 0.735 | 0.606 |
| Gradient boosting | 0.870 | 0.172 | 0.511 | 0.012 | 0.735 | 0.604 |
| Dixon–Coles | 0.870 | 0.173 | 0.511 | 0.014 | 0.737 | 0.604 |
| Naive Elo baseline | 1.083 | 0.177 | 0.525 | 0.031 | 0.685 | 0.603 |

Every feature-based model clearly beats the naive Elo baseline (fixed draw rate plus Elo expected score), and the models sit close together, which suggests most of the gain comes from the features rather than the choice of model. The simple average ensemble is the best calibrated. The web app uses the Dixon–Coles model because it also produces expected goals and scorelines.

## Getting started

```bash
pip install -r requirements.txt

python -m predictor_cs.compare_models   # walk-forward comparison of all models
python -m predictor_cs.run_backtest     # naive Elo baseline backtest
python -m webapp.app                    # web app on http://localhost:5050
pytest                                  # test suite
```

`python -m predictor_cs.refresh_data` pulls the latest results from the source dataset.

## Repository layout

```
data/            international results, goalscorers, shootouts, former team names
predictor_cs/    Elo engine, features, models, validation and prediction scripts
  models/        naive Elo, multinomial/ordinal logit, gradient boosting, Dixon–Coles
webapp/          Flask app (API + front end)
tests/           pytest suite
```

## Data

[International football results from 1872](https://github.com/martj42/international_results) by Mart Jürisoo: men's full internationals with results, goalscorers and penalty shootouts. Details in [`data/README.md`](data/README.md).

## Built with

Python · pandas · NumPy · SciPy · scikit-learn · statsmodels · Flask
