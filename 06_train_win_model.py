"""
STEP 6: Train and test the RACE WINNER model.

    python 06_train_win_model.py

Same honest approach as the DNF model:
  - train on older seasons, test on newer ones (never the other way round)
  - compare against simple baselines, so we know whether the model adds anything
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from win_features import FEATURES_WIN, add_win_features, normalize_by_race, race_scores

raw = pd.read_csv("f1_races_dataset.csv")
df = add_win_features(raw)
df = df[df["position"].notna()]            # only races that have actually happened

TRAIN_THROUGH = 2022                       # train on 2014-2022, test on 2023 onwards
train = df[df["season"] <= TRAIN_THROUGH].copy()
test = df[df["season"] > TRAIN_THROUGH].copy()
print(f"Train: {train['race_idx'].nunique()} races | Test: {test['race_idx'].nunique()} races\n")

# ----------------------------------------------------------------- baselines
# Baseline 1: everyone in the race is equally likely to win
test["p_uniform"] = 1.0
test["p_uniform"] = normalize_by_race(test, "p_uniform")

# Baseline 2: only the starting position matters (historical win rate per grid slot)
rate_by_grid = train.groupby("grid_pos")["win"].mean()
test["p_grid_only"] = test["grid_pos"].map(rate_by_grid).fillna(rate_by_grid.min()).clip(lower=0.003)
test["p_grid_only"] = normalize_by_race(test, "p_grid_only")

# ------------------------------------------------------------------- model
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=1000, C=0.5))
model.fit(train[FEATURES_WIN], train["win"].astype(int))
test["p_raw"] = model.predict_proba(test[FEATURES_WIN])[:, 1]
test["p_model"] = normalize_by_race(test, "p_raw")

# ----------------------------------------------------------------- results
rows = []
for name, col in [("Baseline: everyone equal", "p_uniform"),
                  ("Baseline: grid position only", "p_grid_only"),
                  ("Logistic regression", "p_model")]:
    s = race_scores(test, col)
    rows.append({"model": name, "races": s["races"], "log_loss": s["log_loss"],
                 "favourite_won": s["top1"], "winner_in_top3": s["top3"]})
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
print("\nHow to read this: lower log_loss = better. 'favourite_won' is how often the "
      "model's number-one pick actually won.")

# ------------------------------------------------ what did the model learn?
coefs = pd.Series(model[-1].coef_[0], index=FEATURES_WIN).sort_values()
print("\nFeature weights (standardised; negative = lowers win chance as the value rises):")
print(coefs.round(2).to_string())

# ---------------------------- the last few test races: pick vs reality
print("\nThe last 8 races in the test period:")
print(f"{'race':<28}{'model favourite':<22}{'actual winner':<22}")
for _, race in list(test.groupby("race_idx"))[-8:]:
    fav = race.loc[race["p_model"].idxmax()]
    win = race.loc[race["win"].idxmax()]
    label = f"{int(race['season'].iloc[0])} {race['race_name'].iloc[0]}"[:27]
    print(f"{label:<28}{fav['driver_code']} ({fav['p_model']:.0%}){'':<10}"
          f"{win['driver_code']} ({win['p_model']:.0%})")
