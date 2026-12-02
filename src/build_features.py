import os
import time
import numpy as np
import pandas as pd
from features import extract_features

t0 = time.time()
SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
X_train_raw = np.load(f"{DATA}/train_vibration.npy")
X_test_raw = np.load(f"{DATA}/test_vibration.npy")
train_df = pd.read_csv(f"{DATA}/train_machines.csv")
test_df = pd.read_csv(f"{DATA}/test_machines.csv")
bearings_df = pd.read_csv(f"{DATA}/bearings.csv")

print("Extracting train features...")
F_train = extract_features(X_train_raw, train_df, bearings_df)
print(f"Train features: {F_train.shape}, NaNs: {F_train.isna().sum().sum()}, elapsed: {time.time()-t0:.1f}s")

print("Extracting test features...")
F_test = extract_features(X_test_raw, test_df, bearings_df)
print(f"Test features: {F_test.shape}, NaNs: {F_test.isna().sum().sum()}, elapsed: {time.time()-t0:.1f}s")

# Add group-normalized z-scores by (machine_type, sensor_mount) using combined unlabeled metadata+signals
# (No label leakage since only input features are used; we can also compute train-only stats)
norm_cols = [
    "rms", "peak", "crest", "kurtosis", "ord_1_0_amp", "ord_2_0_amp", "ord_3_0_amp",
    "sum_4x_10x", "sum_half_orders", "bp_rms", "env_rms", "env_bearing_max_amp", "temperature_c"
]
grp_tr = train_df["machine_type"] + "_" + train_df["sensor_mount"]
grp_te = test_df["machine_type"] + "_" + test_df["sensor_mount"]

for col in norm_cols:
    stats_df = pd.DataFrame({"grp": grp_tr, "val": F_train[col].values}).groupby("grp")["val"].agg(["mean", "std"])
    tr_mean = grp_tr.map(stats_df["mean"]).values
    tr_std = grp_tr.map(stats_df["std"]).values + 1e-6
    te_mean = grp_te.map(stats_df["mean"]).values
    te_std = grp_te.map(stats_df["std"]).values + 1e-6
    F_train[f"{col}_grp_z"] = ((F_train[col].values - tr_mean) / tr_std).astype(np.float32)
    F_test[f"{col}_grp_z"] = ((F_test[col].values - te_mean) / te_std).astype(np.float32)

F_train.to_pickle(f"{SRC}/F_train.pkl")
F_test.to_pickle(f"{SRC}/F_test.pkl")
print(f"Saved F_train.pkl {F_train.shape} and F_test.pkl {F_test.shape} in {time.time()-t0:.1f}s")

