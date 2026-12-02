import os
import numpy as np
import pandas as pd
from scipy import signal

SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
X_train = np.load(f"{DATA}/train_vibration.npy").astype(np.float32)
train = pd.read_csv(f"{DATA}/train_machines.csv")
bearings = pd.read_csv(f"{DATA}/bearings.csv")
df = train.merge(bearings, on="bearing_model", how="left")

# 1. Power spectral density by class (averaged over samples)
win = np.hanning(2048).astype(np.float32)
S_raw = np.abs(np.fft.rfft(X_train, axis=1)) / 1024.0
S_win = np.abs(np.fft.rfft(X_train * win, axis=1)) / (win.sum() / 2.0)

print("=== MEAN SPECTRAL ENERGY IN BANDS BY CLASS (Hann windowed) ===")
bands = [(0, 15), (15, 45), (45, 55), (55, 95), (95, 105), (105, 200), (200, 400), (400, 600), (600, 800), (800, 1025)]
for lab in sorted(df["label"].unique()):
    mask = (df["label"] == lab).values
    vals = []
    for a, b in bands:
        e = (S_win[mask, a:b] ** 2).sum(axis=1).mean()
        vals.append(f"{a}-{b}:{e:.5f}")
    print(f"{lab:15s}: " + " | ".join(vals))

# 2. Order-tracked amplitudes (Hann windowed)
print("\n=== MEDIAN ORDER AMPLITUDES BY CLASS ===")
f1 = df["rpm"].values / 60.0
orders = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
res = {o: [] for o in orders}
for i in range(len(df)):
    s = S_win[i]
    fi = f1[i]
    for o in orders:
        c = o * fi
        hw = max(1.5, 0.012 * c)
        lo = max(1, int(np.floor(c - hw)))
        hi = min(1024, int(np.ceil(c + hw)))
        res[o].append(s[lo:hi+1].max())
ord_df = pd.DataFrame(res)
ord_df["label"] = df["label"].values
print(ord_df.groupby("label").median().round(4))

# 3. Envelope spectrum at bearing frequencies (400-1000 Hz bandpass)
print("\n=== MEDIAN ENVELOPE AMPLITUDES AT BEARING ORDERS BY CLASS ===")
sos = signal.butter(4, [400, 1000], btype="bandpass", fs=2048, output="sos")
X_bp = signal.sosfiltfilt(sos, X_train, axis=1)
env = np.abs(signal.hilbert(X_bp, axis=1))
env = env - env.mean(axis=1, keepdims=True)
E = np.abs(np.fft.rfft(env * win, axis=1)) / (win.sum() / 2.0)

b_res = {"bpfo": [], "bpfi": [], "bsf2": [], "ftf": [], "env_rms": []}
for i in range(len(df)):
    e = E[i]
    fi = f1[i]
    b_res["env_rms"].append(env[i].std())
    for name, mult in [
        ("bpfo", df["bpfo_order"].iloc[i]),
        ("bpfi", df["bpfi_order"].iloc[i]),
        ("bsf2", 2.0 * df["bsf_order"].iloc[i]),
        ("ftf", df["ftf_order"].iloc[i]),
    ]:
        c = mult * fi
        hw = max(1.5, 0.012 * c)
        lo = max(1, int(np.floor(c - hw)))
        hi = min(1024, int(np.ceil(c + hw)))
        b_res[name].append(e[lo:hi+1].max())

b_df = pd.DataFrame(b_res)
b_df["label"] = df["label"].values
print(b_df.groupby("label").median().round(4))

