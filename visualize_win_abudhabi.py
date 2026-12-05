import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 # loading rachel's predictions of the win
df = pd.read_csv("abudhabi_win_predictions.csv")

 # keep the only most 10 best likely to win
top = df.sort_values("p_win", ascending=False).head(10)
top = top.iloc[::-1]

#draw 2 bars per driver
y = np.arange(len(top))
h = 0.4
fig, ax = plt.subplots(figsize=(8,5))
ax.barh(y-h / 2, top["p_grid_only"]*100, height=h, label="Grid only")
ax.barh(y+h/ 2, top["p_win"]* 100, height=h, label="Full model")

# 4. Labels
ax.set_yticks(y)
ax.set_yticklabels(top["driver_code"])
ax.set_xlabel("Win probability (%)")
ax.set_title("Abu Dhabi GP 2026: full model vs grid only")
ax.legend()

# 5. Save and show
plt.tight_layout()
plt.savefig("abudhabi_win_chart.png", dpi=150)
plt.show()