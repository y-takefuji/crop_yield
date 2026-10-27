import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("Crop_recommendationV2.csv")

target_col = "label"
X = df.drop(columns=[target_col])
y = df[target_col]

print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(y.value_counts())

EPS = 1e-12
rows = []

for col in X.columns:
    others = X.drop(columns=[col])
    feat = X[col]

    # OLS regression -> VIF = 1 / (1 - R2_OLS)
    ols = LinearRegression().fit(others, feat)
    r2_ols = min(r2_score(feat, ols.predict(others)), 1 - EPS)
    vif = 1.0 / (1.0 - r2_ols)

    # Random Forest regression (default, 100 trees) -> RFRI = 1 / (1 - R2_RF)
    rf = RandomForestRegressor(n_estimators=100).fit(others, feat)
    r2_rf = min(r2_score(feat, rf.predict(others)), 1 - EPS)
    rfri = 1.0 / (1.0 - r2_rf)

    rows.append({"method": col, "VIF": round(vif, 4), "RFRI": round(rfri, 4)})

result = pd.DataFrame(rows)
print("\nResult table:")
print(result.to_string(index=False))

result.to_csv("result.csv", index=False)
print("\nSaved to result.csv")