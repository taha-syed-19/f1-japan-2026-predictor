"""
F1 2026 Japan Grand Prix Winner Predictor
==========================================
Uses real 2026 season data + historical Suzuka results
Model: Gradient Boosting + Random Forest Ensemble
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# ── Load Data ──────────────────────────────────────────────────────────────────

drivers_df = pd.read_csv('data/drivers_2026.csv', comment='#')
history_df = pd.read_csv('data/japan_gp_history.csv', comment='#')

# ── Feature Engineering ────────────────────────────────────────────────────────

def build_features(df):
    features = df.copy()

    # Normalize suzuka_avg_finish: rookies (99) get penalized
    features['suzuka_avg_finish'] = features['suzuka_avg_finish'].replace(99, 15.0)
    features['suzuka_best_finish'] = features['suzuka_best_finish'].replace(99, 18.0)

    # Suzuka experience score (more races = better track knowledge)
    features['experience_score'] = np.log1p(features['experience_suzuka_races'])

    # Power unit advantage in 2026 (Mercedes >> Ford > Ferrari > Renault > Audi > GM)
    pu_scores = {
        'Mercedes': 10.0,
        'Ferrari':  8.5,
        'Ford':     7.0,
        'Renault':  6.5,
        'Audi':     5.5,
        'GM':       5.0
    }
    features['pu_score'] = features['team_power_unit'].map(pu_scores)

    # Composite Suzuka performance score
    features['suzuka_score'] = (
        (20 - features['suzuka_avg_finish']) * 0.6 +
        (20 - features['suzuka_best_finish']) * 0.4
    )

    # Inverse form (lower finish = better form)
    features['form_inv'] = 23 - features['form_score']

    # Qualifying pace (lower grid = better)
    features['quali_inv'] = 23 - features['quali_avg']

    return features

features_df = build_features(drivers_df)

# ── Feature Matrix ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    'championship_points',
    'form_inv',
    'suzuka_score',
    'pu_score',
    'quali_inv',
    'reliability_score',
    'car_competitiveness_2026',
    'experience_score',
]

X = features_df[FEATURE_COLS].values

# ── Suzuka-specific weights (from suzuka_factors.csv) ─────────────────────────
# qualifying=0.35, car=0.20, pu=0.20, experience=0.10, form=0.10, reliability=0.05
SUZUKA_WEIGHTS = np.array([
    0.10,  # championship_points (momentum)
    0.10,  # form_inv
    0.20,  # suzuka_score (historical performance)
    0.20,  # pu_score (2026 new PU regs)
    0.35,  # quali_inv (qualifying crucial at Suzuka)
    0.05,  # reliability_score
    0.20,  # car_competitiveness_2026
    0.10,  # experience_score
])

# Normalize weights to sum to 1
SUZUKA_WEIGHTS = SUZUKA_WEIGHTS / SUZUKA_WEIGHTS.sum()

# ── Scale Features ─────────────────────────────────────────────────────────────

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Apply Suzuka-specific weights
X_weighted = X_scaled * SUZUKA_WEIGHTS

# ── Build Training Data from Historical Results ────────────────────────────────

def build_training_data():
    """Build training set from historical Japan GP results"""
    rows = []
    for _, race_row in history_df.iterrows():
        driver = race_row['driver']
        finish = race_row['finish']

        # Match driver to current features (approximate for historical)
        match = features_df[features_df['driver'] == driver]
        if match.empty:
            continue

        row = match[FEATURE_COLS].values[0].copy()
        rows.append((row, finish))

    if not rows:
        return None, None

    X_train = np.array([r[0] for r in rows])
    y_train = np.array([r[1] for r in rows])
    return X_train, y_train

X_train_raw, y_train = build_training_data()

# ── Train Models ───────────────────────────────────────────────────────────────

print("=" * 55)
print("  F1 2026 JAPAN GP PREDICTOR — Training Models")
print("=" * 55)

# Model 1: Gradient Boosting
gb_model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

# Model 2: Random Forest
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=4,
    random_state=42
)

if X_train_raw is not None and len(X_train_raw) >= 5:
    X_train_scaled = scaler.transform(X_train_raw)
    X_train_weighted = X_train_scaled * SUZUKA_WEIGHTS

    gb_model.fit(X_train_weighted, y_train)
    rf_model.fit(X_train_weighted, y_train)

    gb_cv = cross_val_score(gb_model, X_train_weighted, y_train, cv=3, scoring='neg_mean_absolute_error')
    rf_cv = cross_val_score(rf_model, X_train_weighted, y_train, cv=3, scoring='neg_mean_absolute_error')

    print(f"\n✅ Gradient Boosting MAE: {-gb_cv.mean():.2f} positions")
    print(f"✅ Random Forest MAE:     {-rf_cv.mean():.2f} positions")

    gb_preds = gb_model.predict(X_weighted)
    rf_preds = rf_model.predict(X_weighted)
    # Ensemble: 60% GB + 40% RF
    ensemble_preds = 0.6 * gb_preds + 0.4 * rf_preds
else:
    print("\n⚠️  Limited training data — using weighted scoring model")
    ensemble_preds = None

# ── Weighted Scoring Model (always runs as baseline) ──────────────────────────

def weighted_score(row):
    """Pure weighted score — higher = better predicted finish"""
    return (
        row['championship_points'] * 0.10 +
        row['form_inv']            * 0.10 +
        row['suzuka_score']        * 0.20 +
        row['pu_score']            * 0.20 +
        row['quali_inv']           * 0.35 +
        row['reliability_score']   * 0.05 +
        row['car_competitiveness_2026'] * 0.20 +
        row['experience_score']    * 0.10
    )

features_df['weighted_score'] = features_df.apply(weighted_score, axis=1)

# ── Final Prediction ───────────────────────────────────────────────────────────

if ensemble_preds is not None:
    # Blend ML ensemble with weighted score
    score_scaled = MinMaxScaler().fit_transform(features_df[['weighted_score']]).flatten()
    ml_scaled = 1 - MinMaxScaler().fit_transform(ensemble_preds.reshape(-1, 1)).flatten()
    final_score = 0.5 * score_scaled + 0.5 * ml_scaled
    features_df['final_score'] = final_score
else:
    features_df['final_score'] = features_df['weighted_score']

# Sort by score descending
results = features_df[['driver', 'team', 'championship_points', 'final_score']].copy()
results = results.sort_values('final_score', ascending=False).reset_index(drop=True)
results['predicted_position'] = results.index + 1

# Points system: 25,18,15,12,10,8,6,4,2,1
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
results['predicted_points'] = results['predicted_position'].apply(
    lambda p: POINTS[p - 1] if p <= 10 else 0
)

# Win probability (softmax on final_score)
scores = results['final_score'].values
exp_scores = np.exp(scores - scores.max())
results['win_probability_%'] = (exp_scores / exp_scores.sum() * 100).round(1)

# ── Print Results ──────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  🏁  2026 JAPANESE GRAND PRIX — PREDICTED RESULTS  🏁")
print("  📍  Suzuka Circuit | March 29, 2026 | 53 Laps")
print("=" * 65)
print(f"\n{'Pos':<4} {'Driver':<22} {'Team':<18} {'Pts':<6} {'Win%':<8}")
print("-" * 65)

for _, row in results.iterrows():
    pos = int(row['predicted_position'])
    medal = "🥇" if pos == 1 else "🥈" if pos == 2 else "🥉" if pos == 3 else f"P{pos}"
    pts = int(row['predicted_points'])
    win_pct = row['win_probability_%']
    pts_str = f"+{pts}" if pts > 0 else "-"
    print(f"{medal:<5} {row['driver']:<22} {row['team']:<18} {pts_str:<6} {win_pct}%")

print("\n" + "=" * 65)
print("  📊  CHAMPIONSHIP STANDINGS AFTER JAPAN GP (PREDICTED)")
print("=" * 65)

# Update championship standings
standings = features_df[['driver', 'team', 'championship_points']].copy()
standings = standings.merge(
    results[['driver', 'predicted_points']],
    on='driver'
)
standings['new_total'] = standings['championship_points'] + standings['predicted_points']
standings = standings.sort_values('new_total', ascending=False).reset_index(drop=True)

print(f"\n{'Pos':<4} {'Driver':<22} {'Team':<18} {'Before':<8} {'After':<8}")
print("-" * 65)
for i, row in standings.head(10).iterrows():
    print(f"P{i+1:<3} {row['driver']:<22} {row['team']:<18} {int(row['championship_points']):<8} {int(row['new_total']):<8}")

print("\n" + "=" * 65)
print("  🔍  KEY FACTORS FOR THIS PREDICTION")
print("=" * 65)
print("""
  • Qualifying position = 35% weight (Suzuka is hard to overtake)
  • 2026 Power Unit performance = 20% (Mercedes dominant in new regs)
  • Historical Suzuka performance = 20%
  • 2026 Car competitiveness = 20%
  • Current season form = 10%
  • Suzuka track experience = 10%
  • Reliability = 5%

  2026 Context:
  • Mercedes (Russell + Antonelli) leading championship
  • New 50/50 hybrid power units — Mercedes has clear advantage
  • Ferrari (Hamilton + Leclerc) strong but behind Mercedes
  • Red Bull (Verstappen) struggling with new Ford PU
  • McLaren (Norris) reliability issues in first 2 races
""")
print("=" * 65)
