import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import FeatureAgglomeration
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from scipy.stats import spearmanr, t
import xgboost as xgb
import shap

RANDOM_STATE = 42
N_SPLITS = 8

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv("Crop_recommendationV2.csv")

X_full = df.drop(columns=["label"])

y_categories = df["label"].astype("category")
y = pd.Series(y_categories.cat.codes.values, index=df.index)
label_mapping = dict(enumerate(y_categories.cat.categories))

print("Dataset shape:", df.shape)
print("\nTarget distribution:")
print(df["label"].value_counts())
print("\nLabel mapping (code -> original label):")
print(label_mapping)

feature_names_full = X_full.columns.tolist()

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_top_n_features(importance_series, n):
    return importance_series.sort_values(ascending=False).head(n).index.tolist()

def ci95(values):
    """Mean and t-based 95% CI over fold-level values."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = v.mean()
    if n < 2:
        return mean, mean, mean
    se = v.std(ddof=1) / np.sqrt(n)
    h = t.ppf(0.975, n - 1) * se
    return mean, mean - h, mean + h

def fmt_ci(values, digits=3):
    m, lo, hi = ci95(values)
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

def exact_position_rate(list_a, list_b):
    """Fraction of rank positions where both lists hold the same feature."""
    n = min(len(list_a), len(list_b))
    if n == 0:
        return np.nan
    return sum(a == b for a, b in zip(list_a[:n], list_b[:n])) / n

def make_rf():
    return RandomForestClassifier(random_state=RANDOM_STATE)

def make_xgb():
    return xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")

# ============================================================
# 3. FEATURE SELECTION METHODS (no scaling anywhere)
#    Every function takes ONLY the data it is allowed to see.
# ============================================================

def _shap_importance(model, X):
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(X.shape[0], size=min(100, X.shape[0]), replace=False)
    X_sample = X.iloc[sample_idx]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        abs_vals = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        abs_vals = np.abs(shap_values)
        if abs_vals.ndim == 3:
            abs_vals = abs_vals.mean(axis=2)
    return pd.Series(abs_vals.mean(axis=0), index=X.columns)

def run_rf(X, y):
    model = make_rf()
    model.fit(X, y)
    return pd.Series(model.feature_importances_, index=X.columns)

def run_xgb(X, y):
    model = make_xgb()
    model.fit(X, y)
    return pd.Series(model.feature_importances_, index=X.columns)

def run_rf_shap(X, y):
    model = make_rf()
    model.fit(X, y)
    return _shap_importance(model, X)

def run_xgb_shap(X, y):
    model = make_xgb()
    model.fit(X, y)
    return _shap_importance(model, X)

def run_fa(X, y=None, n_clusters=None):
    """Unsupervised FA scoring on raw features (y unused)."""
    n_features = X.shape[1]
    if n_clusters is None:
        n_clusters = max(2, n_features // 2)
    n_clusters = min(n_clusters, n_features)

    fa = FeatureAgglomeration(n_clusters=n_clusters)
    fa.fit(X)
    labels = fa.labels_

    variances = X.var()
    scores = pd.Series(index=X.columns, dtype=float)
    for cluster_id in np.unique(labels):
        cluster_features = X.columns[labels == cluster_id]
        cluster_center = X[cluster_features].mean(axis=1)
        for feat in cluster_features:
            dist = np.abs(X[feat] - cluster_center).mean()
            dist_score = 1 / (1 + dist)
            scores[feat] = 0.1 * dist_score + 0.9 * variances[feat]
    return scores

def run_hvgs(X, y=None):
    return X.var()

def run_spearman(X, y):
    correlations = {}
    for col in X.columns:
        corr, _ = spearmanr(X[col], y)
        correlations[col] = abs(corr) if not np.isnan(corr) else 0.0
    return pd.Series(correlations)

def run_pca(X, y=None, n_components=None):
    """
    Unsupervised PCA on RAW (unscaled) features.
    PCA itself only mean-centers internally; no standardization applied.
    Importance = sum over components of |loading| * explained_variance_ratio.
    """
    n_features = X.shape[1]
    if n_components is None:
        n_components = min(n_features, X.shape[0])
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X)
    loadings = np.abs(pca.components_)
    explained_var = pca.explained_variance_ratio_
    scores = (loadings * explained_var[:, None]).sum(axis=0)
    return pd.Series(scores, index=X.columns)

# method name -> (selector function, model factory used for scoring)
METHODS = {
    "RF":       (run_rf,       make_rf),
    "XGB":      (run_xgb,      make_xgb),
    "RF-SHAP":  (run_rf_shap,  make_rf),
    "XGB-SHAP": (run_xgb_shap, make_xgb),
    "FA":       (run_fa,       make_rf),
    "HVGS":     (run_hvgs,     make_rf),
    "Spearman": (run_spearman, make_rf),
    "PCA":      (run_pca,      make_rf),
}

# ============================================================
# 4. SELECTION PIPELINE (used on training data only)
# ============================================================

def select_top8_and_top7(selector, X_tr, y_tr):
    """
    On the given (training) data:
      1. score all features, take top 8
      2. drop the single highest feature, refit selector, take top 7
    Returns (top8, bottom7_of_top8, top7_after_refit).
    """
    imp_full = selector(X_tr, y_tr)
    top8 = get_top_n_features(imp_full, 8)
    highest = top8[0]
    bottom7_of_top8 = top8[1:]

    reduced_cols = [c for c in X_tr.columns if c != highest]
    imp_red = selector(X_tr[reduced_cols], y_tr)
    top7 = get_top_n_features(imp_red, 7)
    return top8, bottom7_of_top8, top7

# ============================================================
# 5. NESTED, LEAKAGE-FREE CROSS-VALIDATION
#    Feature selection happens INSIDE each training fold.
# ============================================================

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
splits = list(skf.split(X_full, y))  # identical folds for every method

fold_acc_top8 = {}

for method, (selector, model_factory) in METHODS.items():
    acc_top8 = []

    for tr_idx, te_idx in splits:
        X_tr, X_te = X_full.iloc[tr_idx], X_full.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        # selection uses the training fold only
        top8, _, _ = select_top8_and_top7(selector, X_tr, y_tr)

        # train on training fold, score on held-out fold
        m8 = model_factory()
        m8.fit(X_tr[top8], y_tr)
        acc_top8.append((m8.predict(X_te[top8]) == y_te.values).mean())

    fold_acc_top8[method] = acc_top8
    print(f"Finished {method}")

# ============================================================
# 6. FINAL FEATURE LISTS (full data, for REPORTING ONLY)
#    These are never used to compute any accuracy above.
# ============================================================

final_lists = {}
for method, (selector, _) in METHODS.items():
    top8, bottom7, top7 = select_top8_and_top7(selector, X_full, y)
    final_lists[method] = {
        "top8": top8,
        "top7": top7,
        "epr_full": exact_position_rate(bottom7, top7),
    }

# ============================================================
# 7. SUMMARY TABLE
#    method | 95% CI mean [lower, upper] | exact position rate
#    | top 8 features | top 7 features
# ============================================================

summary_data = []
for method in METHODS:
    fl = final_lists[method]
    summary_data.append({
        "method": method,
        "95% CI mean [lower, upper]": fmt_ci(fold_acc_top8[method]),
        "exact position rate": f"{fl['epr_full']:.3f}",
        "top 8 features": fl["top8"],
        "top 7 features": fl["top7"],
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv("result.csv", index=False)

print("\nSummary Table:")
print(summary_df.to_string(index=False))