import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy import signal
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report

torch.set_num_threads(4)
SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
FS = 2048

t0 = time.time()
print("Loading data and computing order-resampled spectral tensors...", flush=True)
X_train_raw = np.load(f"{DATA}/train_vibration.npy").astype(np.float32)
X_test_raw = np.load(f"{DATA}/test_vibration.npy").astype(np.float32)
F_train = pd.read_pickle(f"{SRC}/F_train.pkl").values.astype(np.float32)
F_test = pd.read_pickle(f"{SRC}/F_test.pkl").values.astype(np.float32)
train_df = pd.read_csv(f"{DATA}/train_machines.csv")
test_df = pd.read_csv(f"{DATA}/test_machines.csv")

CLASSES = sorted(train_df["label"].unique())
cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
y = train_df["label"].map(cls_to_idx).values

def make_order_tensors(X_raw, df_meta):
    n = len(X_raw)
    X_zm = X_raw - X_raw.mean(axis=1, keepdims=True)
    win = np.hanning(FS).astype(np.float32)
    scale = win.sum() / 2.0

    S = np.abs(np.fft.rfft(X_zm * win, axis=1)) / scale
    f1 = (df_meta["rpm"].values / 60.0).astype(np.float32)
    ord_grid = np.linspace(0.2, 11.0, 120, dtype=np.float32)
    freq_axis = np.arange(S.shape[1], dtype=np.float32)

    ord_spec = np.zeros((n, len(ord_grid)), dtype=np.float32)
    for i in range(n):
        ord_spec[i] = np.interp(np.clip(ord_grid * f1[i], 0.0, 1024.0), freq_axis, S[i])
    log_ord_spec = np.log1p(ord_spec * 50.0).astype(np.float32)

    sos = signal.butter(4, [400, 1000], btype="bandpass", fs=FS, output="sos")
    X_bp = signal.sosfiltfilt(sos, X_zm, axis=1).astype(np.float32)
    env = np.abs(signal.hilbert(X_bp, axis=1)).astype(np.float32)
    env_zm = env - env.mean(axis=1, keepdims=True)
    E = np.abs(np.fft.rfft(env_zm * win, axis=1)) / scale

    ord_env = np.zeros((n, len(ord_grid)), dtype=np.float32)
    for i in range(n):
        ord_env[i] = np.interp(np.clip(ord_grid * f1[i], 0.0, 1024.0), freq_axis, E[i])
    log_ord_env = np.log1p(ord_env * 100.0).astype(np.float32)

    return np.stack([log_ord_spec, log_ord_env], axis=1)

ord_tr = make_order_tensors(X_train_raw, train_df)
ord_te = make_order_tensors(X_test_raw, test_df)
print(f"Order tensors ready in {time.time()-t0:.1f}s: {ord_tr.shape}", flush=True)


class OrderTabNet(nn.Module):
    def __init__(self, tab_dim: int, num_classes: int = 5):
        super().__init__()
        self.ord_conv = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=5, padding=2),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(48 * 4 + 128, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_ord, x_tab):
        return self.head(torch.cat([self.ord_conv(x_ord), self.tab_mlp(x_tab)], dim=1))


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_nn = np.zeros((len(F_train), len(CLASSES)), dtype=np.float32)
test_nn = np.zeros((len(F_test), len(CLASSES)), dtype=np.float32)

EPOCHS = 18
BATCH_SIZE = 512

for fold, (tr_idx, va_idx) in enumerate(skf.split(F_train, y)):
    ft0 = time.time()
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    scaler = StandardScaler()
    tab_tr = np.clip(scaler.fit_transform(F_train[tr_idx]), -10.0, 10.0).astype(np.float32)
    tab_va = np.clip(scaler.transform(F_train[va_idx]), -10.0, 10.0).astype(np.float32)
    tab_te = np.clip(scaler.transform(F_test), -10.0, 10.0).astype(np.float32)

    dl_tr = DataLoader(
        TensorDataset(torch.from_numpy(ord_tr[tr_idx]), torch.from_numpy(tab_tr), torch.from_numpy(y[tr_idx]).long()),
        batch_size=BATCH_SIZE, shuffle=True
    )
    dl_va = DataLoader(
        TensorDataset(torch.from_numpy(ord_tr[va_idx]), torch.from_numpy(tab_va)),
        batch_size=1024, shuffle=False
    )
    dl_te = DataLoader(
        TensorDataset(torch.from_numpy(ord_te), torch.from_numpy(tab_te)),
        batch_size=1024, shuffle=False
    )

    model = OrderTabNet(tab_dim=F_train.shape[1], num_classes=len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)

    best_f1 = -1.0
    best_probs = None
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for b_ord, b_tab, b_y in dl_tr:
            optimizer.zero_grad()
            loss = criterion(model(b_ord, b_tab), b_y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if epoch >= 6 or epoch == EPOCHS - 1:
            model.eval()
            va_probs = []
            with torch.no_grad():
                for b_ord, b_tab in dl_va:
                    va_probs.append(torch.softmax(model(b_ord, b_tab), dim=1).numpy())
            va_probs = np.concatenate(va_probs, axis=0)
            f1 = f1_score(y[va_idx], va_probs.argmax(1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_probs = va_probs
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    oof_nn[va_idx] = best_probs
    model.load_state_dict(best_state)
    model.eval()
    te_probs = []
    with torch.no_grad():
        for b_ord, b_tab in dl_te:
            te_probs.append(torch.softmax(model(b_ord, b_tab), dim=1).numpy())
    test_nn += np.concatenate(te_probs, axis=0) / 5.0
    print(f"[NN] Fold {fold} best macro-F1={best_f1:.5f} ({time.time()-ft0:.1f}s)", flush=True)

nn_f1 = f1_score(y, oof_nn.argmax(1), average="macro")
print(f"\n=== OrderTabNet 5-Fold OOF Macro-F1: {nn_f1:.5f} (total {time.time()-t0:.1f}s) ===", flush=True)
print(classification_report(y, oof_nn.argmax(1), target_names=CLASSES, digits=4), flush=True)

np.save(f"{SRC}/oof_nn.npy", oof_nn)
np.save(f"{SRC}/test_nn.npy", test_nn)
