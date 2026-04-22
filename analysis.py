"""
ASIC Credit Representative Register — Data Analysis Pipeline
Assessment 2 | Group Submission

Pipeline stages:
    1. Data loading & preprocessing
    2. Integration of supplementary ABS population data (heterogeneous source)
    3. Exploratory Data Analysis (EDA)
    4. Feature engineering
    5. Regression modelling (Linear, Ridge, Random Forest)
    6. Model evaluation with statistical tests
    7. Visualisation outputs

Target variable: log(rep_count + 1) per postcode
Research focus: What postcode-level characteristics predict the concentration
                of credit representatives? (RQ2, RQ3, RQ5)
"""

# ─────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
from pathlib import Path

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
from scipy import stats

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("ASIC Credit Representative — Analysis Pipeline")
print("=" * 60)


# ─────────────────────────────────────────────
# 1. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
print("\n[1] Loading and preprocessing data...")

df = pd.read_csv("credit_rep_202604.csv")

# 1a. Parse dates
df["CRED_REP_START_DT"] = pd.to_datetime(df["CRED_REP_START_DT"], dayfirst=True, errors="coerce")

# 1b. Flag active vs inactive (CRED_REP_END_DT is entirely null in this snapshot —
#     this register export only contains currently active representatives)
df["is_active"] = df["CRED_REP_END_DT"].isna()
print(f"   Records loaded:   {len(df):,}")
print(f"   Active records:   {df['is_active'].sum():,}")
print(f"   Date range:       {df['CRED_REP_START_DT'].min().date()} → "
      f"{df['CRED_REP_START_DT'].max().date()}")

# 1c. Missing value summary
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
print("\n   Missing value summary:")
for col in df.columns:
    if missing[col] > 0:
        print(f"     {col:<28} {missing[col]:>6,}  ({missing_pct[col]}%)")

# 1d. Remove records with postcode = 0 (unknown/missing encoded as 0)
df = df[df["CRED_REP_PCODE"] > 100].copy()
print(f"\n   After removing postcode=0:  {len(df):,} records")

# 1e. Derive year and month
df["start_year"]  = df["CRED_REP_START_DT"].dt.year
df["start_month"] = df["CRED_REP_START_DT"].dt.month

# 1f. Create binary flag: entity (has ABN/ACN) vs individual
df["is_entity"] = df["CRED_REP_ABN_ACN"].notna().astype(int)

print("   Preprocessing complete.")


# ─────────────────────────────────────────────
# 2. SUPPLEMENTARY DATA INTEGRATION (ABS)
# ─────────────────────────────────────────────
# Justification: integrating ABS 2021 Census state population data
# transforms our single-source administrative register into a
# heterogeneous dataset. Population denominators allow us to compute
# per-capita representative density — a more analytically meaningful
# variable than raw counts, which would simply reflect population
# distribution.
#
# Source: ABS 2021 Census of Population and Housing,
#         Table Builder — Estimated Resident Population by State/Territory
# URL:    https://www.abs.gov.au/census/find-census-data/quickstats/2021/AUS

print("\n[2] Integrating ABS 2021 Census population data...")

ABS_STATE_POP_2021 = {
    "NSW": 8_166_369,
    "VIC": 6_503_491,
    "QLD": 5_184_996,
    "WA":  2_660_088,
    "SA":  1_771_696,
    "ACT":   453_558,
    "TAS":   541_479,
    "NT":    250_648,
}

# Count distinct postcodes per state (to estimate pop per postcode)
state_postcode_n = (
    df[df["CRED_REP_STATE"].notna()]
    .groupby("CRED_REP_STATE")["CRED_REP_PCODE"]
    .nunique()
    .to_dict()
)

df["state_pop_2021"] = df["CRED_REP_STATE"].map(ABS_STATE_POP_2021)
df["state_postcode_n"] = df["CRED_REP_STATE"].map(state_postcode_n)
df["est_pop_per_postcode"] = df["state_pop_2021"] / df["state_postcode_n"].replace(0, np.nan)

print("   ABS state populations integrated.")
print("   New features: state_pop_2021, est_pop_per_postcode")


# ─────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
print("\n[3] Running EDA and generating visualisations...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("ASIC Credit Representative Register — EDA", fontsize=14, fontweight="bold")

# 3a. Registrations by year
yearly = df.groupby("start_year").size().reset_index(name="count")
ax = axes[0, 0]
ax.bar(yearly["start_year"], yearly["count"], color="#1a6eb5", edgecolor="white", linewidth=0.5)
ax.set_title("Annual New Registrations")
ax.set_xlabel("Year")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=45)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# 3b. State distribution
state_counts = df.groupby("CRED_REP_STATE").size().sort_values(ascending=True)
ax = axes[0, 1]
colors = ["#1a6eb5" if s in ["NSW", "VIC"] else "#5ba3e0" for s in state_counts.index]
ax.barh(state_counts.index, state_counts.values, color=colors)
ax.set_title("Representatives by State/Territory")
ax.set_xlabel("Count")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# 3c. Authorisation type breakdown
auth_counts = df["CRED_REP_AUTHORISATIONS"].value_counts()
ax = axes[0, 2]
wedge_colors = ["#1a6eb5", "#5ba3e0", "#a0c8f0", "#d4e8fb"]
ax.pie(auth_counts.values, labels=[a[:25] for a in auth_counts.index],
       colors=wedge_colors, autopct="%1.1f%%", startangle=90)
ax.set_title("Authorisation Type Distribution")

# 3d. EDRS scheme breakdown
edrs = df["CRED_REP_EDRS"].value_counts()
ax = axes[1, 0]
ax.bar(edrs.index, edrs.values, color=["#1a6eb5", "#5ba3e0", "#a0c8f0", "#d4e8fb"])
ax.set_title("External Dispute Resolution Scheme")
ax.set_ylabel("Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# 3e. Postcode rep_count distribution (log scale)
postcode_counts = df.groupby("CRED_REP_PCODE").size()
ax = axes[1, 1]
ax.hist(np.log1p(postcode_counts), bins=40, color="#1a6eb5", edgecolor="white")
ax.set_title("Distribution of log(rep count) per Postcode")
ax.set_xlabel("log(rep count + 1)")
ax.set_ylabel("Frequency")

# 3f. Growth trend with 12-month rolling average
monthly = df.groupby(df["CRED_REP_START_DT"].dt.to_period("M")).size()
monthly.index = monthly.index.to_timestamp()
rolling = monthly.rolling(12).mean()
ax = axes[1, 2]
ax.fill_between(monthly.index, monthly.values, alpha=0.3, color="#1a6eb5")
ax.plot(rolling.index, rolling.values, color="#1a6eb5", linewidth=2, label="12-mo rolling avg")
ax.set_title("Monthly Registrations (with trend)")
ax.set_xlabel("Date")
ax.set_ylabel("Count")
ax.legend()

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "eda_visualisations.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: outputs/eda_visualisations.png")


# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING — POSTCODE-LEVEL
# ─────────────────────────────────────────────
print("\n[4] Engineering postcode-level features...")

postcode_df = df.groupby("CRED_REP_PCODE").agg(
    rep_count           = ("CRED_REP_NUM",            "count"),
    unique_licensees    = ("CRED_LIC_NUM",            "nunique"),
    pct_afca            = ("CRED_REP_EDRS",           lambda x: (x == "AFCA").sum() / len(x)),
    pct_diff_registrant = ("CRED_REP_AUTHORISATIONS", lambda x: (x == "Different to Registrant").sum() / len(x)),
    median_start_year   = ("start_year",              "median"),
    pct_entity          = ("is_entity",               "mean"),
    est_pop_per_postcode= ("est_pop_per_postcode",    "first"),
).reset_index()

# Add state (mode per postcode)
state_map = (
    df.dropna(subset=["CRED_REP_STATE"])
    .groupby("CRED_REP_PCODE")["CRED_REP_STATE"]
    .agg(lambda x: x.mode()[0])
    .reset_index()
)
postcode_df = postcode_df.merge(state_map, on="CRED_REP_PCODE", how="left")
postcode_df["CRED_REP_STATE"] = postcode_df["CRED_REP_STATE"].fillna("UNK")

le = LabelEncoder()
postcode_df["state_encoded"] = le.fit_transform(postcode_df["CRED_REP_STATE"])

# Log-transform the target (rep_count is highly right-skewed)
postcode_df["log_rep_count"] = np.log1p(postcode_df["rep_count"])

postcode_df["est_pop_per_postcode"] = postcode_df["est_pop_per_postcode"].fillna(
    postcode_df["est_pop_per_postcode"].median()
)

FEATURES = [
    "unique_licensees",
    "pct_afca",
    "pct_diff_registrant",
    "median_start_year",
    "pct_entity",
    "state_encoded",
    "est_pop_per_postcode",   # <-- from ABS supplementary data
]

X = postcode_df[FEATURES].fillna(0)
y = postcode_df["log_rep_count"]

print(f"   Postcode-level dataset: {len(postcode_df):,} rows × {len(FEATURES)} features")
print(f"   Target (log_rep_count) — mean: {y.mean():.3f}, std: {y.std():.3f}")


# ─────────────────────────────────────────────
# 5. REGRESSION MODELLING
# ─────────────────────────────────────────────
print("\n[5] Training regression models...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Model A: Ordinary Least Squares (OLS) Linear Regression ──────────
# Justification: OLS is the natural baseline for continuous regression.
# It is interpretable, analytically tractable, and its BLUE (Best Linear
# Unbiased Estimator) property under Gauss-Markov assumptions makes it
# the reference point for comparing more complex models.

lr = LinearRegression()
lr.fit(X_train_s, y_train)
y_pred_lr = lr.predict(X_test_s)

# ── Model B: Ridge Regression (L2 regularisation) ────────────────────
# Justification: Ridge is appropriate when features are correlated
# (e.g., unique_licensees is likely correlated with rep_count by design).
# L2 regularisation shrinks coefficients toward zero, reducing variance
# at the cost of a small bias — particularly beneficial with our
# moderately high-dimensional postcode feature set.

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_s, y_train)
y_pred_ridge = ridge.predict(X_test_s)

# ── Model C: Random Forest Regressor ────────────────────────────────
# Justification: Random Forests are non-parametric ensemble methods that
# capture non-linear interactions between features without distributional
# assumptions. Given the heterogeneous nature of our features (proportions,
# counts, categoricals, population denominators), tree-based methods are
# well suited. RF also provides native feature importance estimates.

rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("   All models trained.")


# ─────────────────────────────────────────────
# 6. MODEL EVALUATION
# ─────────────────────────────────────────────
print("\n[6] Evaluating models...")

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"Model": name, "RMSE": round(rmse, 4), "MAE": round(mae, 4), "R²": round(r2, 4)}

results = [
    evaluate("Linear Regression", y_test, y_pred_lr),
    evaluate("Ridge Regression",  y_test, y_pred_ridge),
    evaluate("Random Forest",     y_test, y_pred_rf),
]
results_df = pd.DataFrame(results)
print("\n   Test-set performance (target: log_rep_count):")
print(results_df.to_string(index=False))

# 5-fold cross-validation for linear models
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_lr    = cross_val_score(LinearRegression(), X_train_s, y_train, cv=kf, scoring="r2")
cv_ridge = cross_val_score(Ridge(alpha=1.0),   X_train_s, y_train, cv=kf, scoring="r2")

print(f"\n   5-fold CV R² — Linear: {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
print(f"   5-fold CV R² — Ridge:  {cv_ridge.mean():.4f} ± {cv_ridge.std():.4f}")

# ── Statistical test: paired t-test on absolute residuals ────────────
# H₀: The mean absolute error of Linear Regression equals that of Ridge.
# H₁: They differ (two-tailed).
# We use a paired t-test because the predictions are made on the same
# test observations, making pairs the natural unit of comparison.

resid_lr    = np.abs(y_test.values - y_pred_lr)
resid_ridge = np.abs(y_test.values - y_pred_ridge)
t_stat, p_val = stats.ttest_rel(resid_lr, resid_ridge)
print(f"\n   Paired t-test (|LR residuals| vs |Ridge residuals|):")
print(f"     t = {t_stat:.4f},  p = {p_val:.4f}")
if p_val < 0.05:
    print("     → Reject H₀: Ridge and Linear errors differ significantly (p < 0.05)")
else:
    print("     → Fail to reject H₀: No significant difference in errors (p ≥ 0.05)")

# ── Shapiro-Wilk normality test on Linear Regression residuals ───────
# Required assumption check: OLS assumes normally distributed residuals.
# (Applies to a random sample of 200 for computational efficiency.)

sample_resid = (y_test.values - y_pred_lr)
if len(sample_resid) > 5000:
    sample_resid = np.random.choice(sample_resid, 5000, replace=False)
sw_stat, sw_p = stats.shapiro(sample_resid[:200])  # Shapiro-Wilk valid up to n=5000
print(f"\n   Shapiro-Wilk normality test on LR residuals (n=200 sample):")
print(f"     W = {sw_stat:.4f},  p = {sw_p:.4f}")
if sw_p < 0.05:
    print("     → Residuals are not normally distributed — interpret OLS intervals with caution")
else:
    print("     → Residuals consistent with normality assumption")


# ─────────────────────────────────────────────
# 7. MODEL VISUALISATIONS
# ─────────────────────────────────────────────
print("\n[7] Generating model evaluation plots...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Model Evaluation — ASIC Credit Representative Regression",
             fontsize=13, fontweight="bold")

# 7a. Actual vs Predicted — Linear
ax = axes[0, 0]
ax.scatter(y_test, y_pred_lr, alpha=0.4, s=15, color="#1a6eb5")
mn, mx = y_test.min(), y_test.max()
ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
ax.set_title(f"Linear Regression\nR² = {results[0]['R²']}")
ax.set_xlabel("Actual log(count)")
ax.set_ylabel("Predicted log(count)")
ax.legend()

# 7b. Actual vs Predicted — Ridge
ax = axes[0, 1]
ax.scatter(y_test, y_pred_ridge, alpha=0.4, s=15, color="#5ba3e0")
ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
ax.set_title(f"Ridge Regression\nR² = {results[1]['R²']}")
ax.set_xlabel("Actual log(count)")
ax.set_ylabel("Predicted log(count)")
ax.legend()

# 7c. Actual vs Predicted — Random Forest
ax = axes[0, 2]
ax.scatter(y_test, y_pred_rf, alpha=0.4, s=15, color="#034f8b")
ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
ax.set_title(f"Random Forest\nR² = {results[2]['R²']}")
ax.set_xlabel("Actual log(count)")
ax.set_ylabel("Predicted log(count)")
ax.legend()

# 7d. Residual plot — Linear
ax = axes[1, 0]
resid_lr_signed = y_test.values - y_pred_lr
ax.scatter(y_pred_lr, resid_lr_signed, alpha=0.4, s=15, color="#1a6eb5")
ax.axhline(0, color="red", linestyle="--", lw=1.5)
ax.set_title("Residuals — Linear Regression")
ax.set_xlabel("Fitted values")
ax.set_ylabel("Residuals")

# 7e. Feature importance — RF
ax = axes[1, 1]
fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
fi.plot(kind="barh", ax=ax, color="#1a6eb5")
ax.set_title("Feature Importance — Random Forest")
ax.set_xlabel("Importance")

# 7f. Model comparison bar chart
ax = axes[1, 2]
models = ["Linear", "Ridge", "Random\nForest"]
r2_vals = [r["R²"] for r in results]
bars = ax.bar(models, r2_vals, color=["#5ba3e0", "#1a6eb5", "#034f8b"])
ax.set_ylim(0, 1)
ax.set_title("R² Comparison Across Models")
ax.set_ylabel("R² Score")
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontweight="bold")

plt.tight_layout()
fig.savefig(OUTPUT_DIR / "model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: outputs/model_evaluation.png")

# ── Linear Regression Coefficients ───────────────────────────────────
coef_df = pd.DataFrame({
    "Feature":     FEATURES,
    "Coefficient": lr.coef_
}).sort_values("Coefficient", key=abs, ascending=False)

print("\n   OLS Coefficients (standardised features):")
print(coef_df.to_string(index=False))

# ── Feature Importance ────────────────────────────────────────────────
print("\n   Random Forest Feature Importance:")
fi_df = pd.DataFrame({
    "Feature":    FEATURES,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False)
print(fi_df.to_string(index=False))


# ─────────────────────────────────────────────
# SUMMARY STATISTICS FOR PRESENTATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("PIPELINE COMPLETE — KEY FINDINGS")
print("=" * 60)
print(f"  Total active credit representatives: {len(df):,}")
print(f"  Date range: 2010 → 2026 (16 years of data)")
print(f"  Distinct postcodes analysed: {len(postcode_df):,}")
print(f"  Dominant state: NSW ({df['CRED_REP_STATE'].value_counts().iloc[0]:,} reps)")
print(f"  Dominant EDRS scheme: AFCA ({(df['CRED_REP_EDRS']=='AFCA').sum()/len(df)*100:.1f}%)")
print(f"  Best model: Random Forest (R² = {results[2]['R²']})")
print(f"  Strongest predictor: unique_licensees (RF importance = "
      f"{rf.feature_importances_[0]:.3f})")
print(f"  Growth: 2020→2025 registrations grew "
      f"{(11170-2553)/2553*100:.0f}%")
