# Gerekli paketleri kurmak icin terminalde calistirabilirsin:
# pip install kagglehub[pandas-datasets] pandas scikit-learn matplotlib seaborn

import glob
import os
import warnings
import kagglehub
from kagglehub import KaggleDatasetAdapter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 1. VERI SETINI YUKLEME (KAGGLEHUB VEYA YEREL CSV)
# ---------------------------------------------------------
file_path = "heart_disease.csv"

try:
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "oktayrdeki/heart-disease",
        file_path,
    )
    print("Veri seti kagglehub uzerinden basariyla yuklendi.")
except Exception as e:
    print(f"kagglehub uyarisi ({e}), yerel CSV dosyalari araniyor...")
    csv_files = glob.glob("**/*.csv", recursive=True)
    if not csv_files:
        raise FileNotFoundError(
            "Klasorde .csv dosyasi bulunamadi. Indirdigin zip icindeki .csv dosyasini klasore cikar."
        )
    # Oncelikle 'heart_disease.csv' varsa onu sec, yoksa ilk bulunan CSV'yi al
    selected_csv = next(
        (f for f in csv_files if os.path.basename(f).lower() == "heart_disease.csv"),
        csv_files[0],
    )
    df = pd.read_csv(selected_csv)
    print(f"Yerel CSV dosyasi yuklendi: {selected_csv}")

print("\nIlk 5 kayit:\n", df.head())
print("\nSutunlar ve veri tipleri:\n", df.dtypes)

# ---------------------------------------------------------
# 2. HEDEF (TARGET) VE OZELLIK (X, y) AYRIMI
# ---------------------------------------------------------
possible_targets = [
    "Heart Disease Status",
    "target",
    "HeartDisease",
    "output",
    "num",
    "condition",
]
target_col = None

for col in possible_targets:
    if col in df.columns:
        target_col = col
        break

if target_col is None:
    target_col = df.columns[-1]

print(f"\nSecilen hedef (target) sutunu: {target_col}")

y_raw = df[target_col].astype(str).str.strip()

positive_labels = {"yes", "y", "true", "1", "present", "disease", "positive"}
negative_labels = {"no", "n", "false", "0", "absent", "healthy", "negative"}
lower_vals = set(y_raw.str.lower().dropna().unique())

if target_col == "num":
    y = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int)
elif lower_vals.issubset(positive_labels | negative_labels):
    y = y_raw.str.lower().isin(positive_labels).astype(int)
else:
    numeric_try = pd.to_numeric(y_raw, errors="coerce")
    if numeric_try.notna().all():
        y = (
            (numeric_try > 0).astype(int)
            if numeric_try.nunique() > 2
            else numeric_try.astype(int)
        )
    else:
        y, _ = pd.factorize(y_raw)

X = df.drop(columns=[target_col])

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# ---------------------------------------------------------
# 3. ON ISLEME VE EGITIM / TEST BOLUNMESI
# ---------------------------------------------------------
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y if len(np.unique(y)) > 1 else None,
)

# ---------------------------------------------------------
# 4. ALGORITMA PARAMETRELERI VE MODEL EGITIMI
# ---------------------------------------------------------
# Secilen algoritma: GradientBoostingClassifier
# Parametreleri ayri bir degiskende tutuyoruz
model_params = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "random_state": 42,
}

classifier = GradientBoostingClassifier(**model_params)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ]
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------------------------------------
# 5. SINIFLANDIRMA METRIKLERI (DEGISKENLERDE TUTULUYOR)
# ---------------------------------------------------------
avg_mode = "binary" if len(np.unique(y)) == 2 else "weighted"

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average=avg_mode, zero_division=0)
recall = recall_score(y_test, y_pred, average=avg_mode, zero_division=0)
f1 = f1_score(y_test, y_pred, average=avg_mode, zero_division=0)

metrics_summary = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
}

print("\n--- MODEL PARAMETRELERI ---")
for k, v in model_params.items():
    print(f"{k}: {v}")

print("\n--- SINIFLANDIRMA METRIKLERI ---")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# ---------------------------------------------------------
# 6. GRAFIKLERIN OLUSTURULMASI VE GOSTERILMESI
# ---------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

metric_names = list(metrics_summary.keys())
metric_values = list(metrics_summary.values())

bars = axes[0].bar(metric_names, metric_values, width=0.55)
axes[0].set_ylim(0, 1.1)
axes[0].set_title("Gradient Boosting Siniflandirma Metrikleri")
axes[0].set_ylabel("Skor")

for bar, val in zip(bars, metric_values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        val + 0.02,
        f"{val:.3f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    ax=axes[1],
)
axes[1].set_title("Confusion Matrix (Test Seti)")
axes[1].set_xlabel("Tahmin Edilen Sinif")
axes[1].set_ylabel("Gercek Sinif")

plt.tight_layout()
plt.savefig("model_sonuclari.png", dpi=300)
plt.show()