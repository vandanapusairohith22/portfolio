"""Artifact 4: reproducible multi-output regression on the Linnerud dataset."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_linnerud
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DATA = ROOT / "data"
ASSETS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

# This small real-world dataset links three exercise measures to three
# physiological measures for 20 adult participants.
dataset = load_linnerud(as_frame=True)
X = dataset.data.copy()
y = dataset.target.copy()
combined = pd.concat([X, y], axis=1)
combined.to_csv(DATA / "linnerud_wellness.csv", index=False)

# Standardizing both predictors and targets lets Ridge treat different units
# more fairly. Leave-one-out validation is suitable for the limited sample.
regressor = TransformedTargetRegressor(
    regressor=Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ]),
    transformer=StandardScaler(),
)

predictions = cross_val_predict(regressor, X, y, cv=LeaveOneOut())
mae_each = mean_absolute_error(y, predictions, multioutput="raw_values")
r2_each = r2_score(y, predictions, multioutput="raw_values")

results = {
    "dataset": "Linnerud exercise and physiological dataset",
    "rows": int(X.shape[0]),
    "exercise_features": list(X.columns),
    "physiological_targets": list(y.columns),
    "validation": "Leave-One-Out Cross-Validation",
    "model": "Standardized Ridge Regression (alpha=10)",
    "mae": {name: round(float(value), 2) for name, value in zip(y.columns, mae_each)},
    "r2": {name: round(float(value), 3) for name, value in zip(y.columns, r2_each)},
}

with open(ROOT / "code" / "linnerud_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2)

# Output 1: a compact feature-correlation view for exploratory analysis.
fig, ax = plt.subplots(figsize=(8, 6))
corr = combined.corr()
image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr.columns)), corr.columns)
for row in range(len(corr.columns)):
    for col in range(len(corr.columns)):
        ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(image, ax=ax, label="Pearson correlation")
ax.set_title("Linnerud Dataset: Exercise and Physiological Relationships")
fig.tight_layout()
fig.savefig(ASSETS / "linnerud-correlation.png", dpi=180, facecolor="white")
plt.close(fig)

# Output 2: honest held-out predictions from leave-one-out validation.
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for index, (axis, target) in enumerate(zip(axes, y.columns)):
    actual = y[target].to_numpy()
    predicted = predictions[:, index]
    axis.scatter(actual, predicted, color="#2563eb", edgecolor="white", s=58)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    axis.plot([low, high], [low, high], "--", color="#64748b")
    axis.set_title(f"{target}\nMAE = {mae_each[index]:.2f}")
    axis.set_xlabel("Actual")
    axis.set_ylabel("LOOCV prediction")
    axis.grid(alpha=0.2)
fig.suptitle("Ridge Regression: Actual vs. Cross-Validated Predictions", fontweight="bold")
fig.tight_layout()
fig.savefig(ASSETS / "linnerud-predictions.png", dpi=180, facecolor="white")
plt.close(fig)

print(json.dumps(results, indent=2))
