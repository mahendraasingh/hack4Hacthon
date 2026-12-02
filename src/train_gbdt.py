import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix

SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
F_train = pd.read_pickle(f"{SRC}/F_train.pkl")
F_test = pd.read_pickle(f"{SRC}/F_test.pkl")
train_df = pd.read_csv(f"{DATA}/train_machines.csv")

CLASSES = sorted(train_df["label"].unique())
cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
y = train_df["label"].map(cls_to_idx).values
print("Classes:", CLASSES)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# --- 1. XGBoost ---
t0 = time.time()
oof_xgb = np.zeros((len(F_train), len(CLASSES)), dtype=np.float32)
test_xgb = np.zeros((len(F_test), len(CLASSES)), dtype=np.float32)

for fold, (tr_idx, va_idx) in enumerate(skf.split(F_train, y)):
    X_tr, y_tr = F_train.iloc[tr_idx], y[tr_idx]
    X_va, y_va = F_train.iloc[va_idx], y[va_idx]

    model = xgb.XGBClassifier(
        n_estimators=2000,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        early_stopping_rounds=80,
        tree_method="hist",
        n_jobs=4,
        random_state=42 + fold,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )
    oof_xgb[va_idx] = model.predict_proba(X_va)
    test_xgb += model.predict_proba(F_test) / 5.0
    fold_f1 = f1_score(y_va, oof_xgb[va_idx].argmax(1), average="macro")
    print(f"[XGB] Fold {fold} best_iter={model.best_iteration:4d} macro-F1={fold_f1:.5f}", flush=True)

xgb_f1 = f1_score(y, oof_xgb.argmax(1), average="macro")
print(f"\n=== XGBoost 5-Fold OOF Macro-F1: {xgb_f1:.5f} (elapsed {time.time()-t0:.1f}s) ===")
print(classification_report(y, oof_xgb.argmax(1), target_names=CLASSES, digits=4))
print("Confusion matrix:\n", confusion_matrix(y, oof_xgb.argmax(1)))

np.save(f"{SRC}/oof_xgb.npy", oof_xgb)
np.save(f"{SRC}/test_xgb.npy", test_xgb)

# Top 20 feature importances from last fold
imp = pd.Series(model.feature_importances_, index=F_train.columns).sort_values(ascending=False)
print("\nTop 20 XGBoost features:")
print(imp.head(20).round(4))

# --- 2. HistGradientBoosting ---
t1 = time.time()
oof_hgb = np.zeros((len(F_train), len(CLASSES)), dtype=np.float32)
test_hgb = np.zeros((len(F_test), len(CLASSES)), dtype=np.float32)

for fold, (tr_idx, va_idx) in enumerate(skf.split(F_train, y)):
    X_tr, y_tr = F_train.iloc[tr_idx], y[tr_idx]
    X_va, y_va = F_train.iloc[va_idx], y[va_idx]

    hgb = HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.04,
        max_leaf_nodes=63,
        min_samples_leaf=30,
        l2_regularization=3.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=40,
        random_state=42 + fold,
    )
    hgb.fit(X_tr, y_tr)
    oof_hgb[va_idx] = hgb.predict_proba(X_va)
    test_hgb += hgb.predict_proba(F_test) / 5.0
    fold_f1 = f1_score(y_va, oof_hgb[va_idx].argmax(1), average="macro")
    print(f"[HGB] Fold {fold} n_iter={hgb.n_iter_:3d} macro-F1={fold_f1:.5f}")

hgb_f1 = f1_score(y, oof_hgb.argmax(1), average="macro")
print(f"\n=== HistGBDT 5-Fold OOF Macro-F1: {hgb_f1:.5f} (elapsed {time.time()-t1:.1f}s) ===")

np.save(f"{SRC}/oof_hgb.npy", oof_hgb)
np.save(f"{SRC}/test_hgb.npy", test_hgb)

blend_f1 = f1_score(y, (0.6 * oof_xgb + 0.4 * oof_hgb).argmax(1), average="macro")
print(f"\n=== XGB+HGB Blend OOF Macro-F1: {blend_f1:.5f} ===")

