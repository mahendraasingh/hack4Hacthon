import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import time
import numpy as np
import pandas as pd
import xgboost as xgb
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

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_xgb = np.zeros((len(F_train), len(CLASSES)), dtype=np.float32)
test_xgb = np.zeros((len(F_test), len(CLASSES)), dtype=np.float32)

t0 = time.time()
for fold, (tr_idx, va_idx) in enumerate(skf.split(F_train, y)):
    ft0 = time.time()
    X_tr, y_tr = F_train.iloc[tr_idx], y[tr_idx]
    X_va, y_va = F_train.iloc[va_idx], y[va_idx]

    model = xgb.XGBClassifier(
        n_estimators=800,
        learning_rate=0.06,
        max_depth=5,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_alpha=1.0,
        reg_lambda=5.0,
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        early_stopping_rounds=40,
        tree_method="hist",
        n_jobs=1,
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
    print(f"[XGB] Fold {fold} best_iter={model.best_iteration:3d} macro-F1={fold_f1:.5f} ({time.time()-ft0:.1f}s)", flush=True)

xgb_f1 = f1_score(y, oof_xgb.argmax(1), average="macro")
print(f"\n=== XGBoost 5-Fold OOF Macro-F1: {xgb_f1:.5f} (total {time.time()-t0:.1f}s) ===", flush=True)
print(classification_report(y, oof_xgb.argmax(1), target_names=CLASSES, digits=4), flush=True)
print("Confusion matrix:\n", confusion_matrix(y, oof_xgb.argmax(1)), flush=True)

np.save(f"{SRC}/oof_xgb.npy", oof_xgb)
np.save(f"{SRC}/test_xgb.npy", test_xgb)

