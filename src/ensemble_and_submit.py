import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix

SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
train_df = pd.read_csv(f"{DATA}/train_machines.csv")
test_df = pd.read_csv(f"{DATA}/test_machines.csv")
sample_sub = pd.read_csv(f"{DATA}/sample_submission.csv")

CLASSES = sorted(train_df["label"].unique())
cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
y = train_df["label"].map(cls_to_idx).values

oof_xgb = np.load(f"{SRC}/oof_xgb.npy")
oof_hgb = np.load(f"{SRC}/oof_hgb.npy")
oof_nn = np.load(f"{SRC}/oof_nn.npy")

test_xgb = np.load(f"{SRC}/test_xgb.npy")
test_hgb = np.load(f"{SRC}/test_hgb.npy")
test_nn = np.load(f"{SRC}/test_nn.npy")

print(f"Individual 5-Fold OOF Macro-F1:")
print(f"  XGBoost      : {f1_score(y, oof_xgb.argmax(1), average='macro'):.5f}")
print(f"  HistGBDT     : {f1_score(y, oof_hgb.argmax(1), average='macro'):.5f}")
print(f"  OrderTabNet  : {f1_score(y, oof_nn.argmax(1), average='macro'):.5f}")

# Grid search ensemble weights
best_w = None
best_f1 = -1.0
for w_xgb in np.linspace(0.3, 0.7, 9):
    for w_hgb in np.linspace(0.1, 0.5, 9):
        w_nn = round(1.0 - w_xgb - w_hgb, 4)
        if w_nn < 0 or w_nn > 0.4:
            continue
        blend = w_xgb * oof_xgb + w_hgb * oof_hgb + w_nn * oof_nn
        f1 = f1_score(y, blend.argmax(1), average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_w = (w_xgb, w_hgb, w_nn)

print(f"\nBest Ensemble Weights (XGB, HGB, NN): {best_w} -> OOF Macro-F1: {best_f1:.5f}")

oof_ens = best_w[0] * oof_xgb + best_w[1] * oof_hgb + best_w[2] * oof_nn
test_ens = best_w[0] * test_xgb + best_w[1] * test_hgb + best_w[2] * test_nn

# Nested CV class multiplier optimization (coordinate ascent on 4 folds, evaluate on 5th)
def tune_multipliers(probs, y_true):
    mult = np.ones(len(CLASSES), dtype=np.float32)
    best_score = f1_score(y_true, (probs * mult).argmax(1), average="macro")
    for _ in range(3):
        for c in range(len(CLASSES)):
            best_m = mult[c]
            for m in np.linspace(0.75, 1.35, 31):
                cand = mult.copy()
                cand[c] = m
                sc = f1_score(y_true, (probs * cand).argmax(1), average="macro")
                if sc > best_score:
                    best_score = sc
                    best_m = m
            mult[c] = best_m
    return mult

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_tuned_preds = np.zeros(len(y), dtype=np.int64)
fold_mults = []
for fold, (tr_idx, va_idx) in enumerate(skf.split(oof_ens, y)):
    m = tune_multipliers(oof_ens[tr_idx], y[tr_idx])
    fold_mults.append(m)
    oof_tuned_preds[va_idx] = (oof_ens[va_idx] * m).argmax(1)

nested_f1 = f1_score(y, oof_tuned_preds, average="macro")
avg_mult = np.mean(fold_mults, axis=0)
print(f"Nested-CV Tuned Multipliers: {np.round(avg_mult, 3)} -> OOF Macro-F1: {nested_f1:.5f}")

if nested_f1 > best_f1 + 0.0002:
    print("Using tuned class multipliers for final predictions!")
    final_oof_preds = oof_tuned_preds
    final_test_preds = (test_ens * avg_mult).argmax(1)
else:
    print("Using raw ensemble argmax (multipliers did not improve nested CV meaningfully).")
    final_oof_preds = oof_ens.argmax(1)
    final_test_preds = test_ens.argmax(1)

print("\n=== FINAL ENSEMBLE CLASSIFICATION REPORT ===")
print(classification_report(y, final_oof_preds, target_names=CLASSES, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y, final_oof_preds))

sub = pd.DataFrame({
    "id": test_df["id"].values,
    "label": [CLASSES[i] for i in final_test_preds],
})
sub_path = f"{SRC}/submission.csv"
sub.to_csv(sub_path, index=False)

# Strict verification
assert list(sub.columns) == ["id", "label"], f"Bad columns: {sub.columns}"
assert len(sub) == len(sample_sub) == 10000, f"Bad length: {len(sub)}"
assert (sub["id"].values == sample_sub["id"].values).all(), "IDs do not match sample_submission order!"
assert set(sub["label"].unique()).issubset(set(CLASSES)), f"Invalid labels: {set(sub['label'].unique())}"
assert sub.isna().sum().sum() == 0, "NaNs found in submission!"

print(f"\nSaved and verified {sub_path} ({len(sub)} rows).")
print("\nTest Prediction Distribution vs Train Distribution:")
tr_dist = train_df["label"].value_counts(normalize=True).round(4)
te_dist = sub["label"].value_counts(normalize=True).round(4)
print(pd.DataFrame({"train": tr_dist, "test_pred": te_dist, "test_count": sub["label"].value_counts()}))

