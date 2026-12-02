import os
import numpy as np
import pandas as pd
from scipy import signal, stats

SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
X_train = np.load(f"{DATA}/train_vibration.npy").astype(np.float32)
X_test = np.load(f"{DATA}/test_vibration.npy").astype(np.float32)
train = pd.read_csv(f"{DATA}/train_machines.csv")
test = pd.read_csv(f"{DATA}/test_machines.csv")
bearings = pd.read_csv(f"{DATA}/bearings.csv")

print("=== SHAPES ===")
print("X_train:", X_train.shape, "NaN:", np.isnan(X_train).sum(), "Inf:", np.isinf(X_train).sum())
print("X_test :", X_test.shape, "NaN:", np.isnan(X_test).sum(), "Inf:", np.isinf(X_test).sum())

print("\n=== LABEL DISTRIBUTION ===")
vc = train["label"].value_counts()
for k, v in vc.items():
    print(f"  {k:15s}: {v:5d} ({v/len(train)*100:.2f}%)")

print("\n=== MISSING VALUES ===")
print("train nulls:\n", train.isnull().sum()[train.isnull().sum() > 0])
print("test nulls:\n", test.isnull().sum()[test.isnull().sum() > 0])

print("\n=== CATEGORICAL DISTRIBUTIONS (TRAIN vs TEST) ===")
for col in ["machine_type", "bearing_model", "sensor_mount"]:
    tr_vc = train[col].value_counts(normalize=True).round(4)
    te_vc = test[col].value_counts(normalize=True).round(4)
    df_cmp = pd.DataFrame({"train": tr_vc, "test": te_vc})
    print(f"\n-- {col} --\n{df_cmp}")

print("\n=== NUMERIC SUMMARY (TRAIN vs TEST) ===")
for col in ["rpm", "load_pct", "power_kw", "age_years", "temperature_c"]:
    print(f"{col:15s} | train: min={train[col].min():.2f} med={train[col].median():.2f} max={train[col].max():.2f} "
          f"| test: min={test[col].min():.2f} med={test[col].median():.2f} max={test[col].max():.2f}")

print("\n=== LABEL vs MACHINE_TYPE ===")
print(pd.crosstab(train["machine_type"], train["label"], normalize="index").round(3))

print("\n=== LABEL vs SENSOR_MOUNT ===")
print(pd.crosstab(train["sensor_mount"], train["label"], normalize="index").round(3))

print("\n=== MEAN METADATA BY LABEL ===")
print(train.groupby("label")[["rpm", "load_pct", "power_kw", "age_years", "temperature_c"]].mean().round(2))

print("\n=== SIGNAL STATS BY LABEL ===")
rms = X_train.std(axis=1)
mean_val = X_train.mean(axis=1)
peak = np.abs(X_train).max(axis=1)
kurt = stats.kurtosis(X_train, axis=1)
skew = stats.skew(X_train, axis=1)
sig_df = pd.DataFrame({
    "label": train["label"],
    "mean_abs": np.abs(mean_val),
    "rms": rms,
    "peak": peak,
    "crest": peak / (rms + 1e-9),
    "kurtosis": kurt,
    "skew": skew,
})
print(sig_df.groupby("label").median().round(3))

print("\n=== CHECK DUPLICATE IDs OR OVERLAP ===")
print("train unique ids:", train["id"].nunique(), "test unique ids:", test["id"].nunique())
print("overlap ids:", len(set(train["id"]).intersection(set(test["id"]))))

