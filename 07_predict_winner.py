"""
STEP 7: Predict who is most likely to WIN the upcoming race.

    python 07_predict_winner.py grid_abudhabi.csv race_abudhabi.json

  - the grid file is the same one the DNF predictor uses
  - the race file is optional (defaults to race.json)
Output: <prefix>_win_predictions.csv, e.g. abudhabi_win_predictions.csv
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from win_features import FEATURES_WIN, add_win_features, load_entries, normalize_by_race

if len(sys.argv) < 2:
    sys.exit("Usage: python 07_predict_winner.py grid_file.csv [race_file.json]")
GRID_FILE = sys.argv[1]
RACE_FILE = sys.argv[2] if len(sys.argv) > 2 else "race.json"

with open(RACE_FILE) as f:
    cfg = json.load(f)
SEASON, RACE_NAME, RACE_DATE = cfg["season"], cfg["race_name"], cfg["race_date"]
CIRCUIT_ID, PREFIX = cfg["circuit_id"], cfg["prefix"]
EXPECTED_LAST_ROUND = cfg.get("expected_last_round")
OUT_FILE = f"{PREFIX}_win_predictions.csv"

raw = pd.read_csv("f1_races_dataset.csv")
last = raw.sort_values(["season", "round"]).iloc[-1]
last_season, last_round = int(last["season"]), int(last["round"])
print(f"Latest race in your data: {last['race_name']} ({last_season}, round {last_round})")
if EXPECTED_LAST_ROUND is not None and (last_season, last_round) != (SEASON, EXPECTED_LAST_ROUND):
    print(f"WARNING: the previous race should be round {EXPECTED_LAST_ROUND} of {SEASON}. "
          f"Run 01_fetch_data.py again.")
if CIRCUIT_ID not in set(raw["circuit_id"]):
    print(f"WARNING: circuit '{CIRCUIT_ID}' not found in the data; the circuit feature will be empty.")

# ---------------------------------------------- the upcoming race as "future" rows
entries = load_entries(raw, GRID_FILE)
print(f"Using starting grid from {GRID_FILE} ({len(entries)} drivers)")
future = entries.copy()
future["season"] = SEASON
future["round"] = last_round + 1 if last_season == SEASON else 1
future["race_name"] = RACE_NAME
future["circuit_id"] = CIRCUIT_ID
future["date"] = RACE_DATE
future["position"] = np.nan             # unknown: that's what we're predicting
future["is_future"] = True

history = raw.copy()
history["is_future"] = False
feat = add_win_features(pd.concat([history, future], ignore_index=True))
train = feat[(~feat["is_future"]) & feat["position"].notna()]
upcoming = feat[feat["is_future"]].copy()

# ------------------------------------------------- train on ALL past races
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=1000, C=0.5))
model.fit(train[FEATURES_WIN], train["win"].astype(int))
upcoming["p_raw"] = model.predict_proba(upcoming[FEATURES_WIN])[:, 1]
upcoming["p_win"] = normalize_by_race(upcoming, "p_raw")      # adds up to 100%

# Simple comparison: what would "grid position only" say?
rate_by_grid = train.groupby("grid_pos")["win"].mean()
upcoming["p_grid_only"] = (upcoming["grid_pos"].map(rate_by_grid)
                           .fillna(rate_by_grid.min()).clip(lower=0.003))
upcoming["p_grid_only"] = normalize_by_race(upcoming, "p_grid_only")

cols = ["driver_code", "constructor_id", "grid", "p_win", "p_grid_only",
        "driver_win_rate_last10", "driver_avg_finish_last5", "team_avg_finish_season"]
out = upcoming.sort_values("p_win", ascending=False)[cols]
show = out.copy()
show["p_win"] = (show["p_win"] * 100).round(1).astype(str) + "%"
show["p_grid_only"] = (show["p_grid_only"] * 100).round(1).astype(str) + "%"
pd.options.display.float_format = "{:.2f}".format
print(f"\n=== Win probability: {RACE_NAME} ({RACE_DATE}) ===")
print(show.head(10).to_string(index=False))
print(f"\n(Top 10 of {len(out)} shown. All probabilities add up to "
      f"{upcoming['p_win'].sum():.0%}. Full table saved.)")
out.to_csv(OUT_FILE, index=False)
print(f"Saved to '{OUT_FILE}'.")
