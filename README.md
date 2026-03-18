# 🏎️ F1 2026 Japan Grand Prix Winner Predictor

Predicts the 2026 Japanese Grand Prix result using real 2026 season data, historical Suzuka results, and a machine learning ensemble model.

## What's Inside

```
f1-japan-2026-predictor/
├── predict.py                    ← Main model — run this
├── requirements.txt              ← Python dependencies
├── data/
│   ├── drivers_2026.csv          ← Real 2026 driver/team data (after 2 races)
│   ├── japan_gp_history.csv      ← Historical Suzuka results (2019-2025)
│   └── suzuka_factors.csv        ← Circuit-specific feature weights
└── README.md
```

## Model Features

The model uses these factors (weighted for Suzuka specifically):

| Factor | Weight | Why |
|---|---|---|
| Qualifying position | 35% | Suzuka is very hard to overtake |
| 2026 Power Unit | 20% | New 50/50 hybrid regs — Mercedes dominant |
| Historical Suzuka form | 20% | Track-specific performance matters |
| 2026 Car competitiveness | 20% | Early season pace data |
| Current season form | 10% | Momentum from Australia + China |
| Track experience | 10% | Complex circuit — knowledge helps |
| Reliability | 5% | 53 laps of mechanical stress |

## 2026 Season Context (fed into model)

- **George Russell** leads championship with 51pts (Mercedes)
- **Kimi Antonelli** 2nd with 47pts (Mercedes) — won China GP
- **Charles Leclerc** 3rd with 34pts (Ferrari)
- **Lewis Hamilton** 4th with 33pts (Ferrari)
- **Max Verstappen** struggling — only 8pts (Red Bull/Ford PU issues)
- **McLaren** (Norris/Piastri) had reliability failures in China
- New 2026 regulations: 50/50 ICE-electric split, MGU-H removed, active aero

## How to Run

### Step 1 — Open in VS Code

```bash
cd ~/f1-japan-2026-predictor
code .
```

### Step 2 — Open Terminal in VS Code
Press `` Ctrl + ` `` (backtick) to open the terminal

### Step 3 — Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Run the predictor

```bash
python predict.py
```

### Expected Output

```
=======================================================
  F1 2026 JAPAN GP PREDICTOR — Training Models
=======================================================

✅ Gradient Boosting MAE: X.XX positions
✅ Random Forest MAE:     X.XX positions

=================================================================
  🏁  2026 JAPANESE GRAND PRIX — PREDICTED RESULTS  🏁
  📍  Suzuka Circuit | March 29, 2026 | 53 Laps
=================================================================

🥇   George Russell        Mercedes           +25    XX.X%
🥈   Kimi Antonelli        Mercedes           +18    XX.X%
🥉   Charles Leclerc       Ferrari            +15    XX.X%
...
```

## Algorithm

1. **Data loading** — reads real 2026 standings + historical Suzuka results
2. **Feature engineering** — builds composite scores (Suzuka score, PU score, experience)
3. **Training** — fits Gradient Boosting + Random Forest on historical Japan GP data
4. **Prediction** — ensemble (60% GB + 40% RF) blended with weighted scoring
5. **Output** — predicted race order + championship standings update

## Data Sources

- 2026 standings: [RacingNews365](https://racingnews365.com/2026-f1-championship-standings-after-chinese-grand-prix)
- Historical results: Suzuka 2019, 2022, 2023, 2024, 2025
- 2026 regulations: [Formula1.com](https://www.formula1.com/en/latest/article/explained-2026-power-unit-regulations-fia.68izKQ2tn1voQPWvgLVMXN)
