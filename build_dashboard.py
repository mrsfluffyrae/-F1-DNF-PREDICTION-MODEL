import pandas as pd
import json

# 1. Load your combined predictions CSV
df = pd.read_csv("abudhabi_combined_predictions.csv")
df["win_pct"] = (df["p_win"] * 100).round(2)
df["dnf_pct"] = (df["p_dnf"] * 100).round(2)
df["adj_pct"] = (df["adjusted_win_prob"] * 100).round(2)
df = df.sort_values(by="adj_pct", ascending=False).reset_index(drop=True)

# Prepare JSON data for JavaScript
drivers_data = df[["driver_code", "constructor_id", "grid", "win_pct", "dnf_pct", "adj_pct"]].to_dict(orient="records")
json_payload = json.dumps(drivers_data)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Abu Dhabi GP 2026 • Win vs. DNF Predictor</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #fdf8fb;
      --card: #ffffff;
      --pink: #f4a8c8;
      --purple: #b8a4e8;
      --matcha: #9fd3b6;
      --coral: #f79c8b;
      --text: #2d2638;
      --muted: #7a7089;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Plus Jakarta Sans', sans-serif;
      background: linear-gradient(135deg, #fdf6fa 0%, #f4f1fc 50%, #f1f9f4 100%);
      color: var(--text);
      padding: 28px;
      min-height: 100vh;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      background: var(--card);
      border-radius: 24px;
      padding: 24px 30px;
      margin-bottom: 22px;
      box-shadow: 0 10px 30px rgba(184, 164, 232, 0.14);
      border: 1px solid rgba(244, 168, 200, 0.35);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }}
    h1 {{ font-size: 1.5rem; font-weight: 700; }}
    .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .pill {{
      background: linear-gradient(135deg, var(--pink), var(--purple));
      color: #fff;
      padding: 8px 16px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
    }}
    .bento {{
      display: grid;
      grid-template-columns: 1.6fr 1fr;
      gap: 22px;
    }}
    @media (max-width: 860px) {{ .bento {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--card);
      border-radius: 24px;
      padding: 24px;
      box-shadow: 0 10px 30px rgba(45, 38, 56, 0.05);
      border: 1px solid rgba(184, 164, 232, 0.25);
    }}
    .card h2 {{ font-size: 1.05rem; margin-bottom: 6px; }}
    .card p {{ font-size: 0.84rem; color: var(--muted); margin-bottom: 16px; }}
    .chart-box {{ position: relative; height: 390px; width: 100%; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th {{
      text-align: left;
      color: var(--muted);
      font-weight: 600;
      padding: 8px 6px;
      border-bottom: 1px solid #f0eaf5;
    }}
    td {{ padding: 10px 6px; border-bottom: 1px solid #f7f3fa; }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.78rem;
      background: rgba(159, 211, 182, 0.3);
      color: #276646;
    }}
    .dnf-tag {{ color: #d65a47; font-weight: 600; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Abu Dhabi GP 2026 • Pace vs. DNF Risk</h1>
        <div class="subtitle">Adjusted Win % = Raw Win % × (1 − DNF Risk %)</div>
      </div>
      <span class="pill">Interactive Model Fusion</span>
    </header>

    <div class="bento">
      <div class="card">
        <h2>Win Pace vs. DNF Risk Bubble Map</h2>
        <p>Hover over any bubble to inspect driver stats. Bigger bubbles = higher realistic win chance.</p>
        <div class="chart-box">
          <canvas id="raceChart"></canvas>
        </div>
      </div>

      <div class="card">
        <h2>Top Contenders Leaderboard</h2>
        <p>Ranked by realistic survival-adjusted win probability</p>
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Driver</th>
              <th>Raw Win</th>
              <th>DNF Risk</th>
              <th>Adjusted</th>
            </tr>
          </thead>
          <tbody id="leaderboard"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const drivers = {json_payload};
    const palette = ['#f4a8c8', '#b8a4e8', '#9fd3b6', '#f79c8b', '#8ecae6', '#cdb4db'];

    // Populate Leaderboard (Top 8)
    const tbody = document.getElementById('leaderboard');
    drivers.slice(0, 8).forEach((d, idx) => {{
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${{idx + 1}}</strong></td>
        <td><strong>${{d.driver_code}}</strong> <span style="color:#8b8199;font-size:0.75rem;">(P${{d.grid}})</span></td>
        <td>${{d.win_pct}}%</td>
        <td class="dnf-tag">${{d.dnf_pct}}%</td>
        <td><span class="badge">${{d.adj_pct}}%</span></td>
      `;
      tbody.appendChild(tr);
    }});

    // Build Interactive Bubble Chart
    const ctx = document.getElementById('raceChart').getContext('2d');
    new Chart(ctx, {{
      type: 'bubble',
      data: {{
        datasets: drivers.map((d, i) => ({{
          label: d.driver_code,
          data: [{{
            x: d.win_pct,
            y: d.dnf_pct,
            r: Math.max(7, d.adj_pct * 0.95 + 6),
            driver: d
          }}],
          backgroundColor: palette[i % palette.length] + 'CC',
          borderColor: '#2d2638',
          borderWidth: 1.2
        }}))
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{
          legend: {{ display: false }},
          tooltip: {{
            backgroundColor: '#2d2638',
            padding: 12,
            cornerRadius: 12,
            callbacks: {{
              label: (context) => {{
                const d = context.raw.driver;
                return [
                  ` Driver: ${{d.driver_code}} (Grid P${{d.grid}})`,
                  ` Raw Win %: ${{d.win_pct}}%`,
                  ` DNF Risk %: ${{d.dnf_pct}}%`,
                  ` Realistic Win %: ${{d.adj_pct}}%`
                ];
              }}
            }}
          }}
        }},
        scales: {{
          x: {{
            title: {{ display: true, text: 'Raw Win Probability (%) → Faster', font: {{ weight: 'bold' }} }},
            grid: {{ color: 'rgba(184, 164, 232, 0.18)' }}
          }},
          y: {{
            title: {{ display: true, text: 'DNF Risk (%) → Higher Retirement Risk', font: {{ weight: 'bold' }} }},
            grid: {{ color: 'rgba(184, 164, 232, 0.18)' }}
          }}
        }}
      }}
    }});
  </script>
</body>
</html>
"""

with open("index.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("Created interactive dashboard: index.html")
