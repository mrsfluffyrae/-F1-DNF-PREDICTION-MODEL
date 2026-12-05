# 🏎️ F1 DNF Predictor

Which drivers are most likely to not finish Sunday's race?

This machine learning project estimates every driver's chance of a DNF (did not finish) using historical race results, team reliability trends, and starting grid positions. It doesn't try to guess exact incidents; it estimates baseline likelihoods (e.g., *"drivers in a scenario like this retire roughly X% of the time"*), operating more like a weather forecast than a crystal ball.

Built around the modern turbo-hybrid and current regulation eras, it can generate pre-race risk forecasts for any Grand Prix once supplied with a starting grid.

---

## 🏁 Track Record & Race Forecasts

| Grand Prix | Pre-Race Prediction | Post-Race Verification | Status |
| :--- | :--- | :--- | :--- |
| **Mexico City GP** | [`mexico_dnf_predictions.csv`](mexico_dnf_predictions.csv) | [`mexico_comparison.csv`](mexico_comparison.csv) | Completed |
| **São Paulo GP** | [`brazil_dnf_predictions.csv`](brazil_dnf_predictions.csv) | [`brazil_comparison.csv`](brazil_comparison.csv) | Completed (forecast tagged pre-race) |
| **Las Vegas GP** | None | None | Not predicted (missed the window) |
| **Qatar GP** | [`qatar_dnf_predictions.csv`](qatar_dnf_predictions.csv) | [`qatar_comparison.csv`](qatar_comparison.csv) | Completed |
| **Abu Dhabi GP** | [`abudhabi_dnf_predictions.csv`](abudhabi_dnf_predictions.csv) | *Pending* | Forecast made, race pending (final race of 2026) |

> **About Las Vegas:** I didn't make a forecast for the Las Vegas GP. I'm leaving the gap visible instead of back-filling it, because a prediction made after the result isn't a prediction.

### Scorecard (three predicted races)

| Race | Expected DNFs | Actual | Model's 3 riskiest drivers that failed to finish |
| :--- | :---: | :---: | :--- |
| Mexico City | 3.2 | 5 | 2 of 3 (Stroll, Bottas) |
| São Paulo | 3.3 | 2 | 2 of 3 (Bottas did not start, Stroll retired) |
| Qatar | 3.65 | 3 | 2 of 3 (Stroll, Alonso) |
| **Total** | **~10.2** | **10** | **6 of 9 (67%)** |

Across the three races, 6 of the model's 9 top-three picks failed to finish (67%), against 10 of 66 entries (15%) for the whole field. The total number of failures it expected (about 10.2) landed almost exactly on the 10 that happened. Two caveats: nine picks is a tiny sample, and Stroll and Bottas appear in all three top-three lists, so a lot of the skill is simply "Aston Martin and Cadillac have been unreliable this season". The model is better at spotting unreliable cars than at predicting individual crashes.

---

## 📊 Pipeline Overview

```text
[ Jolpica-F1 API ]
        │
        ▼
01_fetch_data.py        ──► Downloads race results (2014 to 2026)
        │
        ▼
02_build_features.py    ──► Builds the DNF label and rolling reliability features (via features.py)
        │
        ▼
03_train_model.py       ──► Trains Logistic Regression and Gradient Boosting, tests on later seasons
        │
        ▼
04_predict_race.py      ──► Scores the next race using a grid file and race.json
        │
        ▼
05_compare_results.py   ──► After the race: prediction vs what actually happened
```

---

## 🗃️ The Data

All data comes from **Jolpica-F1**, the community-run successor to the Ergast API (free, open-access, no authentication required).

- **Coverage:** Every race from 2014 to the latest completed 2026 round. Older eras are excluded because pre-hybrid cars exhibited substantially higher mechanical attrition rates that distort modern baseline probabilities.
- **Size:** Over 5,100 driver-race rows spanning 2014–2025, plus current 2026 rounds.
- **DNF Definition:** A driver finished (`0`) if classified with status `Finished`, `Lapped`, `+1 Lap`, `+2 Laps`, etc. Non-finishes (`1`) encompass mechanical dropouts (`Engine`, `Gearbox`, `Brakes`, `Retired`) and track incidents (`Collision`, `Accident`). Disqualified, excluded, and withdrawn entries are omitted.

---

## 🛠️ Feature Engineering

Every rolling metric incorporates a strict `.shift(1)` offset to exclude the target race, ensuring zero data leakage before lights out.

| Feature | Description |
| :--- | :--- |
| `grid_pos` | Starting grid position (pit lane starts count as 20th / back of grid) |
| `pit_lane_start` | Binary flag (`1` if starting from the pit lane, `0` otherwise) |
| `driver_dnf_last10` | Driver's DNF frequency across their previous 10 starts |
| `driver_dnf_career` | Driver's career-long historical DNF rate |
| `driver_prior_races` | Total career race starts (experience proxy / rookie adjustment) |
| `team_dnf_last10` | Constructor's collective DNF frequency across the previous 10 events |
| `team_dnf_season_prior`| Constructor's DNF frequency within the current season to date |
| `circuit_dnf_prior` | Historical circuit attrition rate at this venue in prior editions |

---

## 🤖 Training and Validation

- **Temporal Validation Split:** Trained on 2014–2022 and evaluated out-of-sample on 2023–2026. Random K-fold splitting is deliberately avoided to prevent lookahead bias.
- **Model Architectures:**
  - **Logistic Regression:** Transparent baseline for continuous risk estimation. Its probabilities line up well with observed rates (see calibration below).
  - **Gradient Boosting (`HistGradientBoostingClassifier`):** Constrained shallow boosting suited for tabular datasets with limited row volume.
  - Final race forecasts blend both models using an unweighted ensemble average.
- **Evaluation Criteria:** Prioritizes **Log Loss** and **Brier Score** (probability calibration) alongside **PR-AUC** and **ROC-AUC** (relative risk discrimination). Raw classification accuracy is avoided due to severe class imbalance (~14–18% DNF base rate).

### Benchmark Comparison
*Train: 3,689 rows (18.0% DNF) | Test: 1,782 rows (14.0% DNF)*

| Model | Log Loss ↓ | Brier ↓ | PR-AUC ↑ | ROC-AUC ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: same for all** | 0.4103 | 0.1218 | 0.1397 | 0.5000 |
| **Baseline: driver last 10** | 0.4644 | 0.1275 | 0.1716 | 0.5430 |
| **Gradient Boosting** | 0.4107 | 0.1221 | 0.1576 | 0.5394 |
| **Logistic Regression** | **0.3951** | **0.1178** | **0.2057** | **0.6200** |

*Takeaway:* Logistic regression delivers the strongest out-of-sample calibration and ranking power. Gradient boosting struggles to surpass simple naive baseline rates on log loss due to sample size constraints.

### Probability Calibration
Empirical evaluation of predicted probabilities vs. actual observed retirement frequencies:

| Metric | Bin 1 | Bin 2 | Bin 3 | Bin 4 | Bin 5 | Bin 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Predicted Risk** | 10.0% | 12.0% | 14.0% | 15.8% | 17.7% | 21.6% |
| **Observed Rate** | 6.7% | 10.1% | 13.1% | 16.2% | 14.8% | 22.9% |

### Highest-Risk Out-of-Sample Predictions
Top 15 riskiest predictions flagged by logistic regression in test evaluation (5 of 15 retired = 33.3%, vs. 29.0% expected):

| Season | Round | Grand Prix | Driver | Grid | Status | DNF | Predicted Risk |
| :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| 2023 | 5 | Miami Grand Prix | SAR | 20 | Lapped | 0 | 31.1% |
| 2023 | 4 | Azerbaijan Grand Prix | GAS | 17 | Finished | 0 | 30.0% |
| 2026 | 15 | Azerbaijan Grand Prix | ALO | 21 | Retired | 1 | 29.7% |
| 2026 | 9 | British Grand Prix | ALO | 21 | Lapped | 0 | 29.6% |
| 2023 | 4 | Azerbaijan Grand Prix | OCO | 19 | Finished | 0 | 29.3% |
| 2023 | 4 | Azerbaijan Grand Prix | SAR | 14 | Finished | 0 | 29.2% |
| 2026 | 8 | Austrian Grand Prix | ALO | 21 | Lapped | 0 | 29.1% |
| 2026 | 17 | Singapore Grand Prix | ALO | 20 | Lapped | 0 | 28.4% |
| 2026 | 9 | British Grand Prix | STR | 22 | Lapped | 0 | 28.4% |
| 2026 | 3 | Japanese Grand Prix | STR | 22 | Retired | 1 | 27.8% |
| 2026 | 8 | Austrian Grand Prix | STR | 22 | Retired | 1 | 27.8% |
| 2026 | 3 | Japanese Grand Prix | ALO | 21 | Lapped | 0 | 27.4% |
| 2026 | 10 | Belgian Grand Prix | ALO | 22 | Lapped | 0 | 27.0% |
| 2026 | 15 | Azerbaijan Grand Prix | STR | 22 | Retired | 1 | 26.9% |
| 2026 | 6 | Monaco Grand Prix | STR | 22 | Retired | 1 | 26.8% |

---

## 🇦🇪 Forecast: 2026 Abu Dhabi Grand Prix (2026-12-06)

Pre-race predictions for the season finale at Yas Marina, using the starting grid as published after qualifying (no penalties had been confirmed at the time):

| Driver | Constructor | Grid | P(DNF) | P(Logistic) | P(Boosting) | Driver DNF (Last 10) | Team DNF (Last 10) | Team DNF (Season Prior) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STR** | Aston Martin | 20 | **0.38** | 0.34 | 0.42 | 0.70 | 0.60 | 0.52 |
| **ALO** | Aston Martin | 19 | **0.34** | 0.34 | 0.35 | 0.50 | 0.60 | 0.52 |
| **ALB** | Williams | 17 | **0.18** | 0.20 | 0.17 | 0.40 | 0.25 | 0.25 |
| **PER** | Cadillac | 22 | **0.18** | 0.28 | 0.08 | 0.20 | 0.35 | 0.39 |
| **BOT** | Cadillac | 21 | **0.17** | 0.26 | 0.08 | 0.50 | 0.35 | 0.39 |
| **BOR** | Audi | 16 | **0.17** | 0.16 | 0.17 | 0.10 | 0.05 | 0.14 |
| **COL** | Alpine | 13 | **0.16** | 0.16 | 0.16 | 0.30 | 0.20 | 0.11 |
| **LAW** | RB | 10 | **0.16** | 0.14 | 0.18 | 0.00 | 0.15 | 0.11 |
| **CAM** | Haas | 18 | **0.16** | 0.19 | 0.13 | 0.00 | 0.10 | 0.16 |
| **BEA** | Haas | 14 | **0.16** | 0.16 | 0.16 | 0.20 | 0.10 | 0.16 |
| **GAS** | Alpine | 11 | **0.14** | 0.14 | 0.14 | 0.10 | 0.20 | 0.11 |
| **LIN** | RB | 9 | **0.13** | 0.13 | 0.13 | 0.30 | 0.15 | 0.11 |
| **HUL** | Audi | 12 | **0.13** | 0.13 | 0.13 | 0.00 | 0.05 | 0.14 |
| **LEC** | Ferrari | 8 | **0.12** | 0.11 | 0.13 | 0.10 | 0.10 | 0.09 |
| **SAI** | Williams | 15 | **0.12** | 0.18 | 0.05 | 0.10 | 0.25 | 0.25 |
| **PIA** | McLaren | 5 | **0.10** | 0.10 | 0.11 | 0.00 | 0.05 | 0.16 |
| **NOR** | McLaren | 7 | **0.09** | 0.10 | 0.08 | 0.10 | 0.05 | 0.16 |
| **RUS** | Mercedes | 3 | **0.08** | 0.08 | 0.08 | 0.10 | 0.05 | 0.09 |
| **ANT** | Mercedes | 2 | **0.08** | 0.09 | 0.07 | 0.00 | 0.05 | 0.09 |
| **HAD** | Red Bull | 1 | **0.08** | 0.08 | 0.07 | 0.00 | 0.00 | 0.14 |
| **VER** | Red Bull | 4 | **0.07** | 0.08 | 0.05 | 0.00 | 0.00 | 0.14 |
| **HAM** | Ferrari | 6 | **0.06** | 0.10 | 0.03 | 0.10 | 0.10 | 0.09 |

- **Expected number of DNFs this race (sum of probabilities):** `3.3`
- **Historical field baseline:** `3.7`
- **Highest risk:** Stroll (38%) and Alonso (34%), well clear of everyone else. Aston Martin's team DNF rate over its last 10 events (0.60) is the highest on the grid.
- **Cadillac drops down the list.** Pérez and Bottas were in the top four in the last two races, but fall to 18% and 17% here because the models disagree sharply: logistic says 28% and 26%, boosting says 8% for both. Treat those blends as a wide range, not a point estimate.
- **Other big disagreements:** Sainz (18% vs 5%) and Hamilton (10% vs 3%).
- **The middle of the field is flat.** Fourteen drivers sit between 10% and 18%, so the ranking below the top two is weak evidence.
- **Result:** *pending.* This section will be updated with the comparison after the race.

---

## 🇶🇦 Forecast: 2026 Qatar Grand Prix (2026-11-29)

Pre-race predictions for the race at Lusail, using the FIA-confirmed starting grid (including Câmara's three-place and Pérez's five-place penalties, which left Pérez last either way):

| Driver | Constructor | Grid | P(DNF) | P(Logistic) | P(Boosting) | Driver DNF (Last 10) | Team DNF (Last 10) | Team DNF (Season Prior) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STR** | Aston Martin | 20 | **0.41** | 0.33 | 0.49 | 0.70 | 0.55 | 0.50 |
| **BOT** | Cadillac | 21 | **0.37** | 0.28 | 0.47 | 0.60 | 0.40 | 0.40 |
| **ALO** | Aston Martin | 19 | **0.35** | 0.33 | 0.36 | 0.40 | 0.55 | 0.50 |
| **PER** | Cadillac | 22 | **0.27** | 0.31 | 0.22 | 0.20 | 0.40 | 0.40 |
| **ALB** | Williams | 17 | **0.18** | 0.22 | 0.14 | 0.50 | 0.30 | 0.26 |
| **COL** | Alpine | 14 | **0.17** | 0.18 | 0.17 | 0.30 | 0.20 | 0.12 |
| **BEA** | Haas | 11 | **0.17** | 0.16 | 0.17 | 0.30 | 0.20 | 0.17 |
| **SAI** | Williams | 16 | **0.16** | 0.22 | 0.11 | 0.10 | 0.30 | 0.26 |
| **CAM** | Haas | 18 | **0.16** | 0.23 | 0.10 | NaN | 0.20 | 0.17 |
| **BOR** | Audi | 13 | **0.16** | 0.15 | 0.17 | 0.10 | 0.05 | 0.14 |
| **GAS** | Alpine | 12 | **0.16** | 0.16 | 0.16 | 0.10 | 0.20 | 0.12 |
| **HUL** | Audi | 15 | **0.14** | 0.15 | 0.13 | 0.00 | 0.05 | 0.14 |
| **LAW** | RB | 10 | **0.14** | 0.14 | 0.13 | 0.00 | 0.10 | 0.10 |
| **LIN** | RB | 8 | **0.12** | 0.13 | 0.12 | 0.20 | 0.10 | 0.10 |
| **LEC** | Ferrari | 7 | **0.11** | 0.11 | 0.11 | 0.10 | 0.10 | 0.10 |
| **HAD** | Red Bull | 5 | **0.10** | 0.11 | 0.10 | 0.00 | 0.05 | 0.14 |
| **PIA** | McLaren | 4 | **0.10** | 0.11 | 0.10 | 0.00 | 0.05 | 0.17 |
| **NOR** | McLaren | 3 | **0.08** | 0.09 | 0.07 | 0.10 | 0.05 | 0.17 |
| **ANT** | Mercedes | 2 | **0.08** | 0.10 | 0.06 | 0.00 | 0.05 | 0.10 |
| **HAM** | Ferrari | 9 | **0.08** | 0.12 | 0.04 | 0.10 | 0.10 | 0.10 |
| **VER** | Red Bull | 6 | **0.07** | 0.10 | 0.03 | 0.10 | 0.05 | 0.14 |
| **RUS** | Mercedes | 1 | **0.06** | 0.08 | 0.05 | 0.10 | 0.05 | 0.10 |

- **Expected number of DNFs this race (sum of probabilities):** `3.65`
- **Highest risk:** Stroll (41%), Bottas (37%), Alonso (35%) and Pérez (27%), the same two struggling teams as in previous races, with Aston Martin's team DNF rate (0.55 over the last 10 events) the highest on the grid.
- **Biggest model disagreements:** Hamilton (12% logistic vs 4% boosting) and Verstappen (10% vs 3%). When the two models disagree this much, treat the blend as a hedge rather than a precise number.
### Actual Race Outcome

Antonelli won, Russell was second despite debris damage to his floor, and Piastri completed the podium. **Three drivers retired**: Stroll and Alonso (an Aston Martin double retirement, Alonso with a battery issue) and Lindblad (damage after an opening-lap off, out on lap 12).

| Risk Rank (of 22) | Driver | Predicted Risk | Actual Outcome |
| :---: | :--- | :---: | :--- |
| **1** | STR | 41% | **DNF** (retired mid-race) |
| **2** | BOT | 37% | Finished (P19, three laps down) |
| **3** | ALO | 35% | **DNF** (battery issue) |
| **4** | PER | 27% | Finished (P18) |
| **14** | LIN | 12% | **DNF** (damage after opening-lap off) |
| **18 to 22** | NOR, ANT, HAM, VER, RUS | 6% to 8% | All finished (P5, P1, P6, P4, P2) |

- **Two of the model's top three retired** (Stroll and Alonso). Bottas finished, but three laps down. The label counts lapped cars as finishers, so that's a miss, not a hit.
- The model expected 3.65 retirements against 3 actual, the closest of the three races.
- **All five of the lowest-risk drivers finished**, including Russell, whose damaged car still came home second.
- Lindblad's retirement (rank 14) came from an opening-lap incident, which is the kind of event no pre-race data can predict.
- Full per-driver breakdown is in [`qatar_comparison.csv`](qatar_comparison.csv).

![Qatar GP: predicted risk vs what happened](qatar_dnf_chart.png)

---

## 🇧🇷 Forecast: 2026 São Paulo Grand Prix (2026-11-08)

Pre-race predictions generated prior to the start of the race at Interlagos:

| Driver | Constructor | Grid | P(DNF) | P(Logistic) | P(Boosting) | Driver DNF (Last 10) | Team DNF (Last 10) | Team DNF (Season Prior) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PER** | Cadillac | 22 | **0.31** | 0.31 | 0.31 | 0.30 | 0.45 | 0.39 |
| **BOT** | Cadillac | 18 | **0.29** | 0.25 | 0.33 | 0.60 | 0.45 | 0.39 |
| **STR** | Aston Martin | 17 | **0.25** | 0.27 | 0.24 | 0.70 | 0.50 | 0.50 |
| **ALO** | Aston Martin | 8 | **0.20** | 0.21 | 0.18 | 0.30 | 0.50 | 0.50 |
| **SAI** | Williams | 13 | **0.18** | 0.18 | 0.18 | 0.10 | 0.25 | 0.26 |
| **BOR** | Audi | 19 | **0.17** | 0.19 | 0.15 | 0.10 | 0.05 | 0.16 |
| **GAS** | Alpine | 16 | **0.16** | 0.18 | 0.15 | 0.10 | 0.20 | 0.13 |
| **COL** | Alpine | 15 | **0.16** | 0.18 | 0.14 | 0.30 | 0.20 | 0.13 |
| **VER** | Red Bull | 21 | **0.16** | 0.18 | 0.13 | 0.10 | 0.05 | 0.16 |
| **LEC** | Ferrari | 14 | **0.15** | 0.15 | 0.16 | 0.10 | 0.10 | 0.11 |
| **HAM** | Ferrari | 20 | **0.15** | 0.18 | 0.12 | 0.10 | 0.10 | 0.11 |
| **LIN** | RB | 12 | **0.14** | 0.14 | 0.15 | 0.10 | 0.05 | 0.08 |
| **ALB** | Williams | 9 | **0.13** | 0.15 | 0.12 | 0.40 | 0.25 | 0.26 |
| **PIA** | McLaren | 10 | **0.13** | 0.14 | 0.13 | 0.10 | 0.10 | 0.18 |
| **CAM** | Haas | 11 | **0.12** | 0.17 | 0.07 | NaN | 0.20 | 0.18 |
| **BEA** | Haas | 6 | **0.10** | 0.13 | 0.07 | 0.30 | 0.20 | 0.18 |
| **HAD** | Red Bull | 5 | **0.10** | 0.11 | 0.09 | 0.00 | 0.05 | 0.16 |
| **RUS** | Mercedes | 7 | **0.09** | 0.11 | 0.08 | 0.20 | 0.10 | 0.11 |
| **LAW** | RB | 3 | **0.09** | 0.10 | 0.08 | 0.00 | 0.05 | 0.08 |
| **HUL** | Audi | 4 | **0.09** | 0.10 | 0.07 | 0.00 | 0.10 | 0.16 |
| **ANT** | Mercedes | 2 | **0.08** | 0.10 | 0.07 | 0.00 | 0.10 | 0.11 |
| **NOR** | McLaren | 1 | **0.07** | 0.09 | 0.04 | 0.10 | 0.10 | 0.18 |

- **Expected number of DNFs this race (sum of probabilities):** `3.3`
- **Historical field baseline:** `3.7`

### Actual Race Outcome

Norris won from pole in a wet-dry-wet race, ahead of Verstappen (who recovered from 21st) and Hadjar. Only **two drivers failed to take the flag**: Stroll retired mid-race with a battery issue, and Bottas never started after his Cadillac was wheeled off the grid with a problem.

| Risk Rank (of 22) | Driver | Predicted Risk | Actual Outcome |
| :---: | :--- | :---: | :--- |
| **1** | PER | 31% | Finished |
| **2** | BOT | 29% | **Did not start** (car issue before the race) |
| **3** | STR | 25% | **DNF** (battery issue) |
| **4** | ALO | 20% | Finished (P12) |
| **9** | VER | 16% | Finished (P2, from 21st on the grid) |
| **11** | HAM | 15% | Finished (P9, from 20th on the grid) |

- **Two of the model's top three riskiest drivers did not finish** (Bottas and Stroll), while Pérez at number one did.
- The model expected 3.3 failures to finish against 2 actual (1 retirement and 1 non-start). That's the opposite miss from Mexico, where it expected 3.2 and saw 5. Single races swing both ways, which is why one race proves little either way.
- **Verstappen and Hamilton were probably overrated.** Both start at the back because of engine penalties, not slow or fragile cars, and the model only sees the grid slot. They finished 2nd and 9th.
- The model can't see weather, so the wet conditions weren't part of the forecast, and the race turned out calmer than the number suggested.

> **Grid note:** The grid fed to the model was the *provisional* one. The FIA's final grid also added ten-place penalties for Lindblad and Bortoleto, so several starting slots were off by a few places (Stroll, for example, started 16th, not the 17th used). The forecast was left unrevised.

---

## 🇲🇽 Case Study: 2026 Mexico City Grand Prix

The forecast was generated prior to lights out from the entered starting grid:

| Driver | Team | Grid Used | Ensemble Blend | Logistic | Boosting |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stroll** | Aston Martin | 20 | **37.8%** | 26.2% | 49.4% |
| **Pérez** | Cadillac | 21 | **36.9%** | 27.6% | 46.3% |
| **Bottas** | Cadillac | 22 | **32.2%** | 27.1% | 37.2% |
| **Alonso** | Aston Martin | 18 | **26.0%** | 27.1% | 24.9% |
| **Sainz** | Williams | 16 | **19.9%** | 21.0% | 18.7% |

- **Expected retirements:** ~3.2 cars (historical average: 3.7).
- **Lowest predicted risk:** Russell (6.3%), Norris (8.2%), Leclerc (8.4%).

### Actual Race Outcome

Verstappen won, Hamilton placed second, and Antonelli finished third. Five drivers retired: Stroll (technical), Alonso (technical), Bottas (crash), Bearman (damage after restart contact), and Lindblad (collision).

| Risk Rank (of 22) | Driver | Predicted Risk | Actual Outcome |
| :---: | :--- | :---: | :--- |
| **1** | Stroll | 37.8% | **DNF (technical)** |
| **2** | Pérez | 36.9% | Finished (P17) |
| **3** | Bottas | 32.2% | **DNF (crash)** |
| **4** | Alonso | 26.0% | **DNF (technical)** |
| **5** | Sainz | 19.9% | Finished (P15) |
| **6** | Bearman | ~16.0% | **DNF (damage)** |
| **16** | Lindblad | ~10.0% | **DNF (collision)** |

- **3 of the model's top 4 riskiest drivers retired**, as did **4 of its top 6**.
- The model projected 3.2 retirements vs. 5 actual DNFs, underestimating late-race incident density.
- Full per-driver breakdown is preserved in [`mexico_comparison.csv`](mexico_comparison.csv).

> **A mistake worth owning:** The grid fed into the model included a manual entry error: Liam Lawson started from the pit lane due to a qualifying disqualification but was input as 9th, shifting grid spots down by one for cars behind him. The pre-race forecast was preserved without revision to maintain integrity.

---

## 🧩 Debugging & Pipeline Challenges

| Problem | Root Cause | Fix Applied |
| :--- | :--- | :--- |
| **FastF1 authentication requirement** | FastF1 began requiring an F1 TV subscription for most of its data | Switched ingest pipeline to the open **Jolpica-F1** API. |
| **Jolpica `HTTP 429: Too Many Requests`** | Pipeline sent sequential single-race calls too rapidly | Switched to full-season batch queries, added pauses and retries with longer waits, and saved finished seasons to disk. |
| **Missing dataset rows (~1,679 rows initially)** | Silent failures on rate-limited endpoints caused missing rounds | Seasons are now saved only when fully downloaded, and the script prints races per season (about 16–24) as a completeness check. |
| **Lapped cars categorized as DNFs** | Rule logic only recognised `+1 Lap` style statuses, so `Lapped` counted as a non-finish | Refined parser: `Lapped`, `+1 Lap`, `+2 Laps`, etc., evaluate strictly as finished (`0`). |
| **Data leakage (lookahead bias) risk** | Features built from results could include the race being predicted | Enforced `.shift(1)` across all rolling metrics and averaged constructor stats per race before assigning to drivers. |
| **Driver substitute edge cases** | The line-up was taken from the previous race, so stand-ins (e.g. Hirakawa for Ocon) were missed | The grid file now decides who races, and a driver with no history inherits a teammate's team via `same_team_as`. |
| **Overwritten local predictions** | Output filename was hard-coded to one race | Race settings moved to `race.json`, and every race writes its own `<prefix>_dnf_predictions.csv`. |
| **Provisional grids** | Grids published after qualifying can change when the FIA confirms penalties | Check the final grid on formula1.com before running, and disclose any mismatch (see the Mexico and São Paulo notes). |

---

## 🚀 Run It Yourself

```bash
# Clone the repository
git clone https://github.com/mrsfluffyrae/-F1-DNF-PREDICTION-MODEL.git
cd ./-F1-DNF-PREDICTION-MODEL      # the ./ is needed because the folder name starts with a dash

# Setup virtual environment
python3 -m venv f1env
source f1env/bin/activate
pip install pandas scikit-learn requests matplotlib

# Build the dataset and test the models
python 01_fetch_data.py              # Download historical results via Jolpica
python 02_build_features.py          # Compile features and DNF target labels
python 03_train_model.py             # Train models & evaluate baseline metrics
```

### Predict a race

1. Edit `race.json` (race name, date, `circuit_id`, output `prefix`, and `expected_last_round`), or copy one of the `race_*.json` files over it.
2. Create a grid file with the **final, FIA-confirmed** grid (format below).
3. Run the prediction, then compare it with the result after the race:

```bash
python 04_predict_race.py grid_qatar.csv        # writes qatar_dnf_predictions.csv
python 01_fetch_data.py                         # after the race: pull in the result
python 05_compare_results.py                    # prediction vs reality
python 05_compare_results.py race_brazil.json   # or compare an earlier race
```

### Grid file format

```csv
driver_code,grid,same_team_as
HAM,1,
RUS,2,
...
CAM,18,BEA
```
*Enter each driver's official starting position and use `0` for a pit lane start. `same_team_as` is only needed for a driver with no race history, and gives them a teammate's team stats.*

---

## 📁 Repository Structure

```text
├── .gitignore                    # Local environment, cache, and virtualenv ignores
├── README.md                     # This file
├── 01_fetch_data.py              # Ingests race data from Jolpica-F1 API
├── features.py                   # Feature engineering logic shared across modules
├── 02_build_features.py          # Compiles modeling dataset
├── 03_train_model.py             # Trains models and generates benchmark metrics
├── 04_predict_race.py            # Generates pre-race DNF probabilities for an upcoming GP
├── 05_compare_results.py         # Evaluates predictions against official race classifications
├── race.json                     # Settings for the race being predicted (current race)
├── race_brazil.json              # Settings used for the São Paulo GP
├── race_qatar.json               # Settings used for the Qatar GP
├── race_abudhabi.json            # Settings used for the Abu Dhabi GP
├── grid_template.csv             # Template for entering race grid positions
├── grid.csv                      # Grid file used for the Mexico City GP
├── grid_brazil.csv               # Grid file used for the São Paulo GP
├── grid_qatar.csv                # Grid file used for the Qatar GP
├── grid_abudhabi.csv             # Grid file used for the Abu Dhabi GP
├── mexico_dnf_predictions.csv    # Model forecast for Mexico City
├── mexico_comparison.csv         # Post-race verification for Mexico City
├── brazil_dnf_predictions.csv    # Model forecast for São Paulo
├── brazil_comparison.csv         # Post-race verification for São Paulo
├── qatar_dnf_predictions.csv     # Model forecast for Qatar
├── qatar_comparison.csv          # Post-race verification for Qatar
├── qatar_dnf_chart.png           # Chart of predicted risk vs outcome for Qatar
└── abudhabi_dnf_predictions.csv  # Model forecast for Abu Dhabi
```

---

## ⚠️ Limitations & Next Steps

- **Inherent Stochasticity:** First-lap contacts, unpredictable weather swings, and puncture-causing debris have weak statistical correlation with historical rolling reliability. The model has no weather input, which matters most in wet races.
- **New Regulation Cycles:** Multi-year baseline metrics face structural degradation during major engine or aero regulation shifts.
- **Grid Quality:** Forecasts are only as good as the starting grid entered. Provisional grids can differ from the final FIA grid, which affected both the Mexico and São Paulo forecasts.
- **Same Names at the Top:** Stroll, Bottas and Alonso fill most of the top-risk slots, so the model largely reflects team reliability. It has little to say about one-off incidents like Lindblad's.
- **Small Samples:** A single race has only a handful of retirements, so per-race results are a sanity check, not proof. The model overshot in São Paulo and undershot in Mexico.
- **Model Blending:** The pipeline currently uses an unweighted average of Logistic Regression and HistGradientBoosting, but only the two models were tested separately. Evaluating the blend, or tuning weights on out-of-sample log loss, is the next step.
- **Failure Mode Separation:** Splitting mechanical dropouts from driver accidents into separate multi-class or distinct survival models.

---

## 📜 Acknowledgments

- Race classifications and historical results provided by the **Jolpica-F1** project.
- Built using **pandas**, **scikit-learn**, and Python.
