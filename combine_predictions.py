import pandas as pd

# 1. Load both CSV files
dnf_df = pd.read_csv("abudhabi_dnf_predictions.csv")
win_df = pd.read_csv("abudhabi_win_predictions.csv")

# 2. Merge on driver_code, constructor_id, and grid (so we don't duplicate shared columns)
combined = pd.merge(
    win_df[["driver_code", "constructor_id", "grid", "p_win"]],
    dnf_df[["driver_code", "p_dnf"]],
    on="driver_code"
)

# 3. Calculate Realistic Win Chance = P(Win) * (1 - P(DNF))
combined["adjusted_win_prob"] = combined["p_win"] * (1 - combined["p_dnf"])

# 4. Sort from highest to lowest and save
combined = combined.sort_values(by="adjusted_win_prob", ascending=False)
print(combined.to_string(index=False))
combined.to_csv("abudhabi_combined_predictions.csv", index=False)
