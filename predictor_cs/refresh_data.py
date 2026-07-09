"""
Refresh the raw dataset CSVs from their upstream source
(github.com/martj42/international_results), which is updated daily -- often
several times a day during an active tournament. Run this any time you want
current results (e.g. a World Cup that's progressed past what's in the
local files).

This does a full REPLACE, not a merge: upstream doesn't just append new
matches, it also fills in real scores for fixtures that were previously
NaN placeholders (e.g. a Round of 16 match that's since been played) --
a row-by-row merge would miss those updates, so the simplest correct
approach is to just take upstream's file wholesale.

Safe to run any time: this repo is git-tracked, so `git diff` shows exactly
what changed and `git checkout -- <file>` reverts it if anything looks off.

Run as: python -m predictor_cs.refresh_data
"""

from urllib.request import urlretrieve

import pandas as pd

from predictor_cs.config import DATA_DIR

BASE_URL = "https://raw.githubusercontent.com/martj42/international_results/master"

# upstream filename -> local filename (this project's existing names, kept
# for backward compatibility with config.py/validate_in_play.py).
FILES = {
    "results.csv": "International Results.csv",
    "goalscorers.csv": "Goalscorers.csv",
    "shootouts.csv": "International Shootouts.csv",
    "former_names.csv": "Former Names.csv",
}


def _summarize_results(path: str) -> str:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    played = df["home_score"].notna().sum()
    future = df["home_score"].isna().sum()
    return f"{len(df):,} rows ({played:,} played, {future:,} future fixtures), latest date {df['date'].max().date()}"


def main():
    local_results_path = f"{DATA_DIR}/International Results.csv"
    before = _summarize_results(local_results_path)

    for upstream_name, local_name in FILES.items():
        url = f"{BASE_URL}/{upstream_name}"
        dest = f"{DATA_DIR}/{local_name}"
        print(f"Downloading {upstream_name} -> {local_name} ...")
        urlretrieve(url, dest)

    after = _summarize_results(local_results_path)
    print(f"\nInternational Results.csv:")
    print(f"  before: {before}")
    print(f"  after:  {after}")
    print("\nRun `git diff --stat` to see the full change, or `git diff -- 'International Results.csv'`")
    print("for the exact rows. `git checkout -- <file>` reverts if anything looks wrong.")


if __name__ == "__main__":
    main()
