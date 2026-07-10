import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import FeatureAgglomeration
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
import xgboost as xgb
import shap

RANDOM_STATE = 42

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv("Crop_recommendationV2.csv")

X_full = df.drop(columns=["label"])

# Convert label strings to numeric codes ONCE, shared across all algorithms
y_categories = df["label"].astype("category")
y = y_categories.cat.codes  # numeric labels used everywhere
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

def cv_accuracy_with_model(model, X, y, cv=8):
    """Cross-validate using the model's own algorithm."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return scores.mean()

def cv_accuracy_with_rf(X, y, cv=8):
    """Cross-validate using RF (for methods without built-in prediction)."""
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    scores = cross_val_score(rf, X, y, cv=cv, scoring="accuracy")
    return scores.mean()

def get_top_n_features(importance_series, n):
    return importance_series.sort_values(ascending=False).head(n).index.tolist()

# ============================================================
# 3. FEATURE SELECTION METHODS (all use shared numeric y)
# ============================================================

# ---------- 3.1 Random Forest (RF) ----------
def run_rf(X, y):
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=X.columns)
    return importances, model

# ---------- 3.2 XGBoost (XGB) ----------
def run_xgb(X, y):
    model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=X.columns)
    return importances, model

# ---------- 3.3 RF-SHAP ----------
def run_rf_shap(X, y):
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X, y)

    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(X.shape[0], size=min(100, X.shape[0]), replace=False)
    X_sample = X.iloc[sample_idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # shap_values: list per class (multi-class) -> combine abs mean across classes
    if isinstance(shap_values, list):
        abs_vals = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        abs_vals = np.abs(shap_values)
        if abs_vals.ndim == 3:
            abs_vals = abs_vals.mean(axis=2)

    mean_abs_shap = abs_vals.mean(axis=0)
    importances = pd.Series(mean_abs_shap, index=X.columns)
    return importances, model

# ---------- 3.4 XGB-SHAP ----------
def run_xgb_shap(X, y):
    model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
    model.fit(X, y)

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

    mean_abs_shap = abs_vals.mean(axis=0)
    importances = pd.Series(mean_abs_shap, index=X.columns)
    return importances, model

# ---------- 3.5 Feature Agglomeration (FA) ----------
def run_fa(X, y, n_clusters=None):
    """
    Pure FA: cluster features, then rank features by combined score of
    (closeness to cluster center: weight 0.1) and (variance: weight 0.9).
    Select top features across all clusters (not per-cluster).
    """
    n_features = X.shape[1]
    if n_clusters is None:
        n_clusters = max(2, n_features // 2)  # default heuristic

    fa = FeatureAgglomeration(n_clusters=n_clusters)
    fa.fit(X)
    labels = fa.labels_  # cluster assignment per original feature

    variances = X.var()
    scores = pd.Series(index=X.columns, dtype=float)

    for cluster_id in np.unique(labels):
        cluster_features = X.columns[labels == cluster_id]
        cluster_data = X[cluster_features]
        cluster_center = cluster_data.mean(axis=1)  # mean signal representing cluster center

        for feat in cluster_features:
            dist = np.abs(X[feat] - cluster_center).mean()
            dist_score = 1 / (1 + dist)  # smaller distance -> higher score
            var_score = variances[feat]
            scores[feat] = 0.1 * dist_score + 0.9 * var_score

    return scores

# ---------- 3.6 Highly Variable Gene Selection (HVGS) ----------
def run_hvgs(X):
    variances = X.var()
    return variances

# ---------- 3.7 Spearman ----------
def run_spearman(X, y):
    correlations = {}
    for col in X.columns:
        corr, _ = spearmanr(X[col], y)
        correlations[col] = abs(corr)
    return pd.Series(correlations)

# ---------- 3.8 Principal Component Analysis (PCA) ----------
def run_pca(X, n_components=None):
    """
    Pure (unsupervised) PCA: standardize features, run PCA,
    then score each original feature by summing
    |loading| * explained_variance_ratio across all components.
    Target variable y is NOT used anywhere in this method.
    """
    n_features = X.shape[1]
    if n_components is None:
        n_components = min(n_features, X.shape[0])

    # Step 1: standardize features (PCA is scale-sensitive)
    X_std = (X - X.mean()) / X.std()

    # Step 2: run PCA
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_std)

    # Step 3: importance = sum over components of |loading| * explained_variance_ratio
    loadings = np.abs(pca.components_)             # shape (n_components, n_features)
    explained_var = pca.explained_variance_ratio_  # shape (n_components,)

    importance_scores = (loadings * explained_var[:, None]).sum(axis=0)
    importances = pd.Series(importance_scores, index=X.columns)
    return importances

# ============================================================
# 4. RUN ALL METHODS - TOP 8 FEATURES ON FULL SET
# ============================================================

results = []

# ---- RF ----
rf_imp, rf_model = run_rf(X_full, y)
rf_top8 = get_top_n_features(rf_imp, 8)
rf_cv8 = cv_accuracy_with_model(RandomForestClassifier(random_state=RANDOM_STATE), X_full[rf_top8], y, cv=8)

# ---- XGB ----
xgb_imp, xgb_model = run_xgb(X_full, y)
xgb_top8 = get_top_n_features(xgb_imp, 8)
xgb_model_cv = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
xgb_cv8 = cv_accuracy_with_model(xgb_model_cv, X_full[xgb_top8], y, cv=8)

# ---- RF-SHAP ----
rf_shap_imp, rf_shap_model = run_rf_shap(X_full, y)
rf_shap_top8 = get_top_n_features(rf_shap_imp, 8)
rf_shap_cv8 = cv_accuracy_with_model(RandomForestClassifier(random_state=RANDOM_STATE), X_full[rf_shap_top8], y, cv=8)

# ---- XGB-SHAP ----
xgb_shap_imp, xgb_shap_model = run_xgb_shap(X_full, y)
xgb_shap_top8 = get_top_n_features(xgb_shap_imp, 8)
xgb_shap_model_cv = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
xgb_shap_cv8 = cv_accuracy_with_model(xgb_shap_model_cv, X_full[xgb_shap_top8], y, cv=8)

# ---- FA ----
fa_scores = run_fa(X_full, y)
fa_top8 = get_top_n_features(fa_scores, 8)
fa_cv8 = cv_accuracy_with_rf(X_full[fa_top8], y, cv=8)

# ---- HVGS ----
hvgs_scores = run_hvgs(X_full)
hvgs_top8 = get_top_n_features(hvgs_scores, 8)
hvgs_cv8 = cv_accuracy_with_rf(X_full[hvgs_top8], y, cv=8)

# ---- Spearman ----
spearman_scores = run_spearman(X_full, y)
spearman_top8 = get_top_n_features(spearman_scores, 8)
spearman_cv8 = cv_accuracy_with_rf(X_full[spearman_top8], y, cv=8)

# ---- PCA ----
pca_scores = run_pca(X_full)
pca_top8 = get_top_n_features(pca_scores, 8)
pca_cv8 = cv_accuracy_with_rf(X_full[pca_top8], y, cv=8)

# ============================================================
# 5. REMOVE TOP FEATURE, REFIT ON REDUCED SET, SELECT TOP 7
# ============================================================

# ---- RF reduced ----
rf_highest = rf_top8[0]
rf_reduced_features = [f for f in feature_names_full if f != rf_highest]
X_reduced_rf = X_full[rf_reduced_features]
rf_reduced_imp, _ = run_rf(X_reduced_rf, y)
rf_top7 = get_top_n_features(rf_reduced_imp, 7)

# ---- XGB reduced ----
xgb_highest = xgb_top8[0]
xgb_reduced_features = [f for f in feature_names_full if f != xgb_highest]
X_reduced_xgb = X_full[xgb_reduced_features]
xgb_reduced_imp, _ = run_xgb(X_reduced_xgb, y)
xgb_top7 = get_top_n_features(xgb_reduced_imp, 7)

# ---- RF-SHAP reduced ----
rf_shap_highest = rf_shap_top8[0]
rf_shap_reduced_features = [f for f in feature_names_full if f != rf_shap_highest]
X_reduced_rf_shap = X_full[rf_shap_reduced_features]
rf_shap_reduced_imp, _ = run_rf_shap(X_reduced_rf_shap, y)
rf_shap_top7 = get_top_n_features(rf_shap_reduced_imp, 7)

# ---- XGB-SHAP reduced ----
xgb_shap_highest = xgb_shap_top8[0]
xgb_shap_reduced_features = [f for f in feature_names_full if f != xgb_shap_highest]
X_reduced_xgb_shap = X_full[xgb_shap_reduced_features]
xgb_shap_reduced_imp, _ = run_xgb_shap(X_reduced_xgb_shap, y)
xgb_shap_top7 = get_top_n_features(xgb_shap_reduced_imp, 7)

# ---- FA reduced ----
fa_highest = fa_top8[0]
fa_reduced_features = [f for f in feature_names_full if f != fa_highest]
X_reduced_fa = X_full[fa_reduced_features]
fa_reduced_scores = run_fa(X_reduced_fa, y)
fa_top7 = get_top_n_features(fa_reduced_scores, 7)

# ---- HVGS reduced ----
hvgs_highest = hvgs_top8[0]
hvgs_reduced_features = [f for f in feature_names_full if f != hvgs_highest]
X_reduced_hvgs = X_full[hvgs_reduced_features]
hvgs_reduced_scores = run_hvgs(X_reduced_hvgs)
hvgs_top7 = get_top_n_features(hvgs_reduced_scores, 7)

# ---- Spearman reduced ----
spearman_highest = spearman_top8[0]
spearman_reduced_features = [f for f in feature_names_full if f != spearman_highest]
X_reduced_spearman = X_full[spearman_reduced_features]
spearman_reduced_scores = run_spearman(X_reduced_spearman, y)
spearman_top7 = get_top_n_features(spearman_reduced_scores, 7)

# ---- PCA reduced ----
pca_highest = pca_top8[0]
pca_reduced_features = [f for f in feature_names_full if f != pca_highest]
X_reduced_pca = X_full[pca_reduced_features]
pca_reduced_scores = run_pca(X_reduced_pca)
pca_top7 = get_top_n_features(pca_reduced_scores, 7)

# ============================================================
# 6. SUMMARY TABLE
# ============================================================

summary_data = [
    {"method": "RF", "CV8_accuracy": round(rf_cv8, 4), "top_8_features": rf_top8, "top_7_features": rf_top7},
    {"method": "XGB", "CV8_accuracy": round(xgb_cv8, 4), "top_8_features": xgb_top8, "top_7_features": xgb_top7},
    {"method": "RF-SHAP", "CV8_accuracy": round(rf_shap_cv8, 4), "top_8_features": rf_shap_top8, "top_7_features": rf_shap_top7},
    {"method": "XGB-SHAP", "CV8_accuracy": round(xgb_shap_cv8, 4), "top_8_features": xgb_shap_top8, "top_7_features": xgb_shap_top7},
    {"method": "FA", "CV8_accuracy": round(fa_cv8, 4), "top_8_features": fa_top8, "top_7_features": fa_top7},
    {"method": "HVGS", "CV8_accuracy": round(hvgs_cv8, 4), "top_8_features": hvgs_top8, "top_7_features": hvgs_top7},
    {"method": "Spearman", "CV8_accuracy": round(spearman_cv8, 4), "top_8_features": spearman_top8, "top_7_features": spearman_top7},
    {"method": "PCA", "CV8_accuracy": round(pca_cv8, 4), "top_8_features": pca_top8, "top_7_features": pca_top7},
]

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv("result.csv", index=False)

print("\nSummary Table:")
print(summary_df.to_string(index=False))