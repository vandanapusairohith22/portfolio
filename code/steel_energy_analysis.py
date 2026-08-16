"""End-to-end analysis for the Steel Industry Energy Intelligence artifact."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score, silhouette_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "steel_industry_energy.csv"
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
df.columns = [c.strip().replace(" ", "_") for c in df.columns]
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
df = df.sort_values("date").drop_duplicates().reset_index(drop=True)
df["hour"] = df["date"].dt.hour
df["month"] = df["date"].dt.month
df["dayofweek_num"] = df["date"].dt.dayofweek
df["is_weekend"] = (df["dayofweek_num"] >= 5).astype(int)

quality = {
    "rows": int(len(df)), "columns": int(df.shape[1]),
    "missing": int(df.isna().sum().sum()), "duplicates_removed": int(35040 - len(df)),
    "start": str(df.date.min()), "end": str(df.date.max())
}

# Descriptive analysis
eda = {
    "mean_kwh": float(df.Usage_kWh.mean()), "median_kwh": float(df.Usage_kWh.median()),
    "peak_kwh": float(df.Usage_kWh.max()), "total_kwh": float(df.Usage_kWh.sum()),
    "mean_co2": float(df["CO2(tCO2)"].mean()),
}
hourly = df.groupby("hour").Usage_kWh.mean()
daily = df.groupby("Day_of_week").Usage_kWh.mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)
eda.update({"peak_hour": int(hourly.idxmax()), "peak_hour_mean_kwh": float(hourly.max()),
            "lowest_day": str(daily.idxmin()), "lowest_day_mean_kwh": float(daily.min())})

# Regression: predict next observed usage from operational and calendar fields.
# CO2 is excluded because it is nearly derived from electricity use and would leak the target.
reg_num = ["Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh",
           "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor", "NSM",
           "hour", "month", "dayofweek_num", "is_weekend"]
reg_cat = ["Load_Type"]
X = df[reg_num + reg_cat]
y = df["Usage_kWh"]
cut = int(len(df) * .8)
pre = ColumnTransformer([("num", StandardScaler(), reg_num),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), reg_cat)])
models = {
    "Linear Regression": LinearRegression(),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=160,
                                                    max_depth=3, learning_rate=.05)
}
reg_results = {}
predictions = {}
for name, estimator in models.items():
    pipe = Pipeline([("prepare", pre), ("model", estimator)])
    pipe.fit(X.iloc[:cut], y.iloc[:cut])
    pred = pipe.predict(X.iloc[cut:])
    predictions[name] = pred
    reg_results[name] = {
        "MAE": float(mean_absolute_error(y.iloc[cut:], pred)),
        "RMSE": float(mean_squared_error(y.iloc[cut:], pred) ** .5),
        "R2": float(r2_score(y.iloc[cut:], pred))
    }

# Classification: infer load class from calendar/clock variables only.
class_features = ["NSM", "hour", "month", "dayofweek_num", "is_weekend"]
Xc, yc = df[class_features], df.Load_Type
split = int(len(df) * .8)
classifiers = {
    "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                      ("model", LogisticRegression(max_iter=1000))]),
    "Random Forest": RandomForestClassifier(n_estimators=180, min_samples_leaf=3,
                                             class_weight="balanced", random_state=42, n_jobs=-1)
}
class_results, class_preds = {}, {}
for name, model in classifiers.items():
    model.fit(Xc.iloc[:split], yc.iloc[:split])
    pred = model.predict(Xc.iloc[split:])
    class_preds[name] = pred
    class_results[name] = {
        "accuracy": float(accuracy_score(yc.iloc[split:], pred)),
        "report": classification_report(yc.iloc[split:], pred, output_dict=True, zero_division=0)
    }

# Unsupervised learning: operational profiles and unusual observations.
cluster_cols = ["Usage_kWh", "Lagging_Current_Reactive.Power_kVarh",
                "Leading_Current_Reactive_Power_kVarh", "Lagging_Current_Power_Factor",
                "Leading_Current_Power_Factor", "NSM"]
scaled = StandardScaler().fit_transform(df[cluster_cols])
km = KMeans(n_clusters=3, random_state=42, n_init=20).fit(scaled)
df["cluster"] = km.labels_
silhouette = float(silhouette_score(scaled[::10], km.labels_[::10]))
cluster_profile = df.groupby("cluster")[cluster_cols].mean().round(2).to_dict("index")
iso = IsolationForest(contamination=.01, random_state=42, n_jobs=-1)
df["anomaly"] = iso.fit_predict(scaled) == -1
anomaly_count = int(df.anomaly.sum())

sns.set_theme(style="whitegrid", palette="crest")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
hourly.plot(ax=axes[0], color="#0ea5e9", marker="o", linewidth=2)
axes[0].set(title="Average Electricity Use by Hour", xlabel="Hour", ylabel="Average kWh")
daily.plot(kind="bar", ax=axes[1], color="#8b5cf6")
axes[1].set(title="Average Electricity Use by Day", xlabel="", ylabel="Average kWh")
axes[1].tick_params(axis="x", rotation=35)
fig.tight_layout(); fig.savefig(ASSETS / "steel_usage_patterns.png", dpi=180); plt.close(fig)

best = min(reg_results, key=lambda n: reg_results[n]["MAE"])
actual = y.iloc[cut:].to_numpy()
sample = np.arange(min(480, len(actual)))
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(sample, actual[:len(sample)], label="Actual", color="#111827", linewidth=1.4)
ax.plot(sample, predictions[best][:len(sample)], label=f"Predicted — {best}", color="#0ea5e9", linewidth=1.3)
ax.set(title="Held-out Chronological Test: Actual vs. Predicted", xlabel="15-minute interval", ylabel="Usage (kWh)")
ax.legend(); fig.tight_layout(); fig.savefig(ASSETS / "steel_forecast_results.png", dpi=180); plt.close(fig)

best_class = max(class_results, key=lambda n: class_results[n]["accuracy"])
labels = sorted(yc.unique())
cm = confusion_matrix(yc.iloc[split:], class_preds[best_class], labels=labels)
fig, ax = plt.subplots(figsize=(6.5, 5.3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
ax.set(title=f"Load Classification — {best_class}", xlabel="Predicted", ylabel="Actual")
fig.tight_layout(); fig.savefig(ASSETS / "steel_load_confusion.png", dpi=180); plt.close(fig)

summary = {"quality": quality, "eda": eda, "regression": reg_results,
           "classification": class_results, "clustering": {"silhouette": silhouette,
           "profiles": cluster_profile}, "anomalies": anomaly_count,
           "best_regression": best, "best_classifier": best_class}
(ROOT / "code" / "steel_energy_results.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
