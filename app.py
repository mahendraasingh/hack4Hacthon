import os
import numpy as np
import pandas as pd
from scipy import signal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import uvicorn

DATA = "d:/hack4hack"
FS = 2048
CLASSES = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
WEIGHTS = (0.55, 0.15, 0.30)
MULTS = np.array([1.27, 0.77, 0.982, 1.146, 1.21], dtype=np.float32)

app = FastAPI(title="Factory Doctor — Vibration Fault Diagnosis")

# Load data at startup
test_df = pd.read_csv(f"{DATA}/test_machines.csv")
bearings_df = pd.read_csv(f"{DATA}/bearings.csv")
sub_df = pd.read_csv(f"{DATA}/submission.csv")
X_test = np.load(f"{DATA}/test_vibration.npy").astype(np.float32)

test_xgb = np.load(f"{DATA}/test_xgb.npy")
test_hgb = np.load(f"{DATA}/test_hgb.npy")
test_nn = np.load(f"{DATA}/test_nn.npy")
test_ens = WEIGHTS[0] * test_xgb + WEIGHTS[1] * test_hgb + WEIGHTS[2] * test_nn
test_adj = test_ens * MULTS
test_adj = test_adj / test_adj.sum(axis=1, keepdims=True)

test_df = test_df.merge(bearings_df, on="bearing_model", how="left")
test_df["pred_label"] = sub_df["label"].values
test_df["confidence"] = test_adj.max(axis=1).round(4)
test_df["idx"] = np.arange(len(test_df))

WIN = np.hanning(FS).astype(np.float32)
SCALE = WIN.sum() / 2.0
SOS = signal.butter(4, [400, 1000], btype="bandpass", fs=FS, output="sos")


@app.get("/")
def index():
    return FileResponse(f"{DATA}/static/index.html")


@app.get("/api/summary")
def get_summary():
    counts = test_df["pred_label"].value_counts().to_dict()
    by_type = (
        pd.crosstab(test_df["machine_type"], test_df["pred_label"])
        .to_dict(orient="index")
    )
    return {
        "total_test_machines": len(test_df),
        "cv_scores": {
            "XGBoost": 0.96702,
            "HistGBDT": 0.96593,
            "OrderTabNet (1D-CNN+MLP)": 0.96256,
            "Ensemble (Blended + Tuned)": 0.96857,
        },
        "class_counts": counts,
        "by_machine_type": by_type,
    }


@app.get("/api/machines")
def list_machines(
    label: str = Query("", description="Filter by predicted label"),
    machine_type: str = Query("", description="Filter by machine_type"),
    sensor_mount: str = Query("", description="Filter by sensor_mount"),
    q: str = Query("", description="Search by machine ID"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    df = test_df
    if label:
        df = df[df["pred_label"] == label]
    if machine_type:
        df = df[df["machine_type"] == machine_type]
    if sensor_mount:
        df = df[df["sensor_mount"] == sensor_mount]
    if q:
        df = df[df["id"].str.contains(q.strip(), case=False, na=False)]

    total = len(df)
    page = df.iloc[offset : offset + limit][
        ["idx", "id", "machine_type", "rpm", "load_pct", "power_kw", "bearing_model", "sensor_mount", "temperature_c", "pred_label", "confidence"]
    ]
    return {"total": total, "items": page.to_dict(orient="records")}


@app.get("/api/machine/{idx}")
def get_machine(idx: int):
    if idx < 0 or idx >= len(test_df):
        raise HTTPException(status_code=404, detail="Machine index out of range")

    row = test_df.iloc[idx]
    x = X_test[idx]
    x_zm = x - x.mean()

    # FFT spectrum (0-1024 Hz)
    spec = np.abs(np.fft.rfft(x_zm * WIN)) / SCALE

    # Envelope spectrum (400-1000 Hz bandpass)
    x_bp = signal.sosfiltfilt(SOS, x_zm)
    env = np.abs(signal.hilbert(x_bp))
    env_zm = env - env.mean()
    env_spec = np.abs(np.fft.rfft(env_zm * WIN)) / SCALE

    f1 = float(row["rpm"]) / 60.0
    markers = {
        "1X": round(f1, 2),
        "2X": round(2 * f1, 2),
        "3X": round(3 * f1, 2),
        "bpfo": round(float(row["bpfo_order"]) * f1, 2),
        "bpfi": round(float(row["bpfi_order"]) * f1, 2),
        "bsf2": round(2.0 * float(row["bsf_order"]) * f1, 2),
        "ftf": round(float(row["ftf_order"]) * f1, 2),
    }

    probs = {
        "ensemble": {c: round(float(test_adj[idx, i]), 4) for i, c in enumerate(CLASSES)},
        "xgb": {c: round(float(test_xgb[idx, i]), 4) for i, c in enumerate(CLASSES)},
        "hgb": {c: round(float(test_hgb[idx, i]), 4) for i, c in enumerate(CLASSES)},
        "nn": {c: round(float(test_nn[idx, i]), 4) for i, c in enumerate(CLASSES)},
    }

    return {
        "meta": {
            "idx": int(row["idx"]),
            "id": str(row["id"]),
            "machine_type": str(row["machine_type"]),
            "rpm": int(row["rpm"]),
            "f1_hz": round(f1, 2),
            "load_pct": int(row["load_pct"]),
            "power_kw": float(row["power_kw"]),
            "bearing_model": str(row["bearing_model"]),
            "sensor_mount": str(row["sensor_mount"]),
            "age_years": float(row["age_years"]),
            "temperature_c": float(row["temperature_c"]),
            "pred_label": str(row["pred_label"]),
            "confidence": float(row["confidence"]),
        },
        "markers": markers,
        "probs": probs,
        "waveform": np.round(x[:512], 5).tolist(),
        "spectrum": np.round(spec[:500], 5).tolist(),
        "env_spectrum": np.round(env_spec[:300], 5).tolist(),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

