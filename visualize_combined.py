import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load your combined predictions CSV
df = pd.read_csv("abudhabi_combined_predictions.csv")

# 2. Take the top 10 drivers by Adjusted Win Probability and sort for plotting
top = df.sort_values(by="adjusted_win_prob", ascending=False).head(10).iloc[::-1]

# 3. Convert probabilities (0-1) to percentages (0-100%)
drivers = top["driver_code"]
raw_win = top["p_win"] * 100
dnf_risk = top["p_dnf"] * 100
adj_win = top["adjusted_win_prob"] * 100

y = np.arange(len(drivers))
height = 0.26

# 4. Build the grouped horizontal bar chart
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(y + height, raw_win, height, label="Raw Win %", color="#4C72B0")
ax.barh(y, adj_win, height, label="Adjusted Win % (Realistic)", color="#55A868")
ax.barh(y - height, dnf_risk, height, label="DNF Risk %", color="#C44E52")

ax.set_yticks(y)
ax.set_yticklabels(drivers, fontweight="bold")
ax.set_xlabel("Probability (%)")
ax.set_title("Abu Dhabi GP 2026: Raw Win vs. DNF Risk vs. Adjusted Win Probability")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("abudhabi_combined_chart.png", dpi=300)
print("Saved chart to abudhabi_combined_chart.png")
plt.show()
