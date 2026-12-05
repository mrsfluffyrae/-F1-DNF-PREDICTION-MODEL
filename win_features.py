"""
Shared helpers for the RACE WINNER model (steps 06 and 07).

The idea: for every driver in every race, estimate "how likely is this driver to
win?", then rescale the numbers inside each race so they add up to 100%
(exactly one driver wins each race).

Like the DNF model, every feature only uses information from BEFORE the race.
"""
import numpy as np
import pandas as pd

FEATURES_WIN = [
    "grid_pos",                  # starting position (pit lane start counts as 20th)
    "log_grid",                  # log of grid position: pole matters far more than P10 vs P11
    "driver_win_rate_last10",    # share of the driver's last 10 races that they won
    "driver_podium_rate_last10", # share of the driver's last 10 races on the podium
    "driver_avg_finish_last5",   # driver's average finishing position, last 5 races
    "team_avg_finish_last5",     # team's average finishing position, last 5 races
    "team_avg_finish_season",    # team's average finishing position so far this season
    "pole_power",                # log_grid x how often pole converted to a win at this circuit
]


def add_win_features(df):
    """
    Add the winner label and history-based features. Rows for a future race can
    have position = NaN; they get features from the past only (.shift(1)).
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "round", "driver_id"]).reset_index(drop=True)
    df["race_idx"] = df.groupby(["season", "round"], sort=False).ngroup()

    known = df["position"].notna()
    df["win"] = np.where(known, (df["position"] == 1).astype(float), np.nan)
    df["podium"] = np.where(known, (df["position"] <= 3).astype(float), np.nan)

    df["grid_pos"] = df["grid"].replace(0, 20)
    df["log_grid"] = np.log(df["grid_pos"])

    # Driver form
    g = df.groupby("driver_id")
    df["driver_win_rate_last10"] = g["win"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    df["driver_podium_rate_last10"] = g["podium"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    df["driver_avg_finish_last5"] = g["position"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).mean())

    # Team strength: average both cars per race FIRST, then look back
    team = (df.groupby(["constructor_id", "season", "race_idx"], as_index=False)["position"].mean()
              .sort_values(["constructor_id", "race_idx"]))
    team["team_avg_finish_last5"] = (team.groupby("constructor_id")["position"]
                                     .transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean()))
    team["team_avg_finish_season"] = (team.groupby(["constructor_id", "season"])["position"]
                                      .transform(lambda s: s.shift(1).expanding(min_periods=2).mean()))
    df = df.merge(team[["constructor_id", "race_idx", "team_avg_finish_last5", "team_avg_finish_season"]],
                  on=["constructor_id", "race_idx"], how="left")

    # Circuit: how often did the pole-sitter win here in past editions?
    poles = (df[df["grid"] == 1][["circuit_id", "race_idx", "win"]]
             .rename(columns={"win": "pole_won"})
             .sort_values(["circuit_id", "race_idx"]))
    poles["circuit_pole_win_prior"] = (poles.groupby("circuit_id")["pole_won"]
                                       .transform(lambda s: s.shift(1).expanding().mean()))
    df = df.merge(poles[["circuit_id", "race_idx", "circuit_pole_win_prior"]]
                  .drop_duplicates(["circuit_id", "race_idx"]),
                  on=["circuit_id", "race_idx"], how="left")
    df["pole_power"] = df["log_grid"] * df["circuit_pole_win_prior"]

    return df.sort_values("race_idx").reset_index(drop=True)


def normalize_by_race(df, col):
    """Rescale a probability column so each race adds up to 1 (exactly one winner)."""
    return df[col] / df.groupby("race_idx")[col].transform("sum")


def race_scores(df, col):
    """
    Score a probability column race by race.
      log_loss  : how surprised the model was by the real winner (lower is better)
      top1      : how often the model's favourite actually won
      top3      : how often the winner was among the model's 3 favourites
    """
    probs, top1, top3 = [], [], []
    for _, race in df.groupby("race_idx"):
        if race["win"].sum() != 1:
            continue
        p = race[col].to_numpy()
        w = int(np.argmax(race["win"].to_numpy()))
        n_above = int((p > p[w]).sum())      # drivers rated strictly higher than the winner
        n_tied = int((p == p[w]).sum())      # winner plus anyone with exactly the same number
        probs.append(p[w])
        # Ties share the credit, so "everyone equal" scores about 1/22, not 100%
        top1.append(1.0 / n_tied if n_above == 0 else 0.0)
        top3.append(max(0, min(3 - n_above, n_tied)) / n_tied)
    probs = np.array(probs)
    return {
        "races": len(probs),
        "log_loss": float(-np.log(np.clip(probs, 1e-4, 1)).mean()),
        "top1": float(np.mean(top1)),
        "top3": float(np.mean(top3)),
    }


def load_entries(raw, grid_file):
    """
    Read the grid file and work out who is racing. Drivers already in the data are
    looked up; a driver with no history inherits a teammate's team via same_team_as.
    """
    grid = pd.read_csv(grid_file)
    grid["driver_code"] = grid["driver_code"].astype(str).str.strip().str.upper()
    latest = (raw.sort_values(["season", "round"])
                 .drop_duplicates("driver_code", keep="last")
                 [["driver_code", "driver_id", "constructor_id"]])
    roster = grid.merge(latest, on="driver_code", how="left")
    if "same_team_as" not in roster.columns:
        roster["same_team_as"] = np.nan
    team_of = dict(zip(roster["driver_code"], roster["constructor_id"]))
    for i in roster[roster["driver_id"].isna()].index:
        code = roster.at[i, "driver_code"]
        mate = roster.at[i, "same_team_as"]
        team = team_of.get(str(mate).strip().upper()) if pd.notna(mate) else None
        if team is None or pd.isna(team):
            raise SystemExit(f"ERROR: '{code}' has no race history. Put a teammate's driver code "
                             f"in the same_team_as column for that row of the grid file.")
        roster.at[i, "driver_id"] = "new_" + code.lower()
        roster.at[i, "constructor_id"] = team
        print(f"NOTE: {code} has no race history; treated as a new driver in the same team as {mate}.")
    roster["grid"] = roster["grid"].astype(int)
    return roster[["driver_id", "driver_code", "constructor_id", "grid"]]
