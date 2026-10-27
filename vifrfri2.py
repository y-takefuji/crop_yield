import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
df = pd.read_csv("Crop_recommendationV2.csv")

target_col = "label"
X = df.drop(columns=[target_col])   # all numeric features
y = df[target_col]                  # multi-class target (strings)

# ------------------------------------------------------------------
# 2. Shape and target distribution
# ------------------------------------------------------------------
print("Dataset shape:", df.shape)
print("Number of features:", X.shape[1])
print("Number of classes:", y.nunique())
print("\nTarget distribution (counts):")
print(y.value_counts())
print("\nTarget distribution (percent):")
print((y.value_counts(normalize=True) * 100).round(2))

# ------------------------------------------------------------------
# 3. VIF and RFRI
#    VIF  (linear)    = 1 / (1 - R2_OLS)   <- OLS regression R2
#    RFRI (nonlinear) = 1 / (1 - R2_RF)    <- Random Forest OOB R2
#    For each feature j: regress feature j on all other features.
# ------------------------------------------------------------------
EPS = 1e-12
rows = []

for col in X.columns:
    others = X.drop(columns=[col])
    feat = X[col]

    # OLS regression -> VIF = 1 / (1 - R2_OLS)
    ols = LinearRegression().fit(others, feat)
    r2_ols = r2_score(feat, ols.predict(others))
    r2_ols = min(max(r2_ols, 0.0), 1 - EPS)
    vif = 1.0 / (1.0 - r2_ols)

    # Random Forest regression (default settings, 100 trees, OOB R2)
    # -> RFRI = 1 / (1 - R2_RF)
    rf = RandomForestRegressor(n_estimators=100, oob_score=True)
    rf.fit(others, feat)
    r2_rf = rf.oob_score_                      # OOB R-squared
    r2_rf = min(max(r2_rf, 0.0), 1 - EPS)      # clip to [0, 1)
    rfri = 1.0 / (1.0 - r2_rf)

    rows.append({
        "method": col,
        "R2_OLS": round(r2_ols, 4),
        "R2_RF_OOB": round(r2_rf, 4),
        "VIF": round(vif, 4),
        "RFRI": round(rfri, 4),
    })

# ------------------------------------------------------------------
# 4. Result table -> result.csv
# ------------------------------------------------------------------
result = pd.DataFrame(rows)

print("\nResult table:")
print(result.to_string(index=False))

result.to_csv("result.csv", index=False)
print("\nSaved to result.csv")