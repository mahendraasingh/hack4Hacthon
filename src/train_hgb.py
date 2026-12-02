import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import time
import numpy as np
import pandas as pd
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
print("Classes:", CLASSES, flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_hgb = np.zeros((len(F_train), len(CLASSES)), dtype=np.float32)
test_hgb = np.zeros((len(F_test), len(CLASSES)), dtype=np.float32)

t0 = time.time()
for fold, (tr_idx, va_idx) in enumerate(skf.split(F_train, y)):
    ft0 = time.time()
    X_tr, y_tr = F_train.iloc[tr_idx], y[tr_idx]
    X_va, y_va = F_train.iloc[va_idx], y[va_idx]

    hgb = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=30,
        l2_regularization=3.0,
        max_features=0.7,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=42 + fold,
    )
    hgb.fit(X_tr, y_tr)
    oof_hgb[va_idx] = hgb.predict_proba(X_va)
    test_hgb += hgb.predict_proba(F_test) / 5.0
    fold_f1 = f1_score(y_va, oof_hgb[va_idx].argmax(1), average="macro")
    print(f"[HGB] Fold {fold} n_iter={hgb.n_iter_:3d} macro-F1={fold_f1:.5f} ({time.time()-ft0:.1f}s)", flush=True)

hgb_f1 = f1_score(y, oof_hgb.argmax(1), average="macro")
print(f"\n=== HistGBDT 5-Fold OOF Macro-F1: {hgb_f1:.5f} (total {time.time()-t0:.1f}s) ===", flush=True)
print(classification_report(y, oof_hgb.argmax(1), target_names=CLASSES, digits=4), flush=True)
print("Confusion matrix:\n", confusion_matrix(y, oof_hgb.argmax(1)), flush=True)

np.save(f"{SRC}/oof_hgb.npy", oof_hgb)
np.save(f"{SRC}/test_hgb.npy", test_hgb)

