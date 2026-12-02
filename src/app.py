import os
import numpy as np
import pandas as pd
from scipy import signal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uvicorn

from inference import LivePredictor, explain_physics, prescribe_fix, simulate_signal, CLASSES, FS

SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
WEIGHTS = (0.55, 0.15, 0.30)
MULTS = np.array([1.27, 0.77, 0.982, 1.146, 1.21], dtype=np.float32)

app = FastAPI(title="Factory Doctor — Advanced Vibration Fault Diagnosis")

# Load datasets, cached features, and OOF/test probabilities
test_df = pd.read_csv(f"{DATA}/test_machines.csv")
bearings_df = pd.read_csv(f"{DATA}/bearings.csv")
sub_df = pd.read_csv(f"{SRC}/submission.csv")
X_test = np.load(f"{DATA}/test_vibration.npy").astype(np.float32)
F_test = pd.read_pickle(f"{SRC}/F_test.pkl")

test_xgb = np.load(f"{SRC}/test_xgb.npy")
test_hgb = np.load(f"{SRC}/test_hgb.npy")
test_nn = np.load(f"{SRC}/test_nn.npy")
test_ens = WEIGHTS[0] * test_xgb + WEIGHTS[1] * test_hgb + WEIGHTS[2] * test_nn
test_adj = test_ens * MULTS
test_adj = test_adj / test_adj.sum(axis=1, keepdims=True)

xgb_top = test_xgb.argmax(axis=1)
hgb_top = test_hgb.argmax(axis=1)
nn_top = test_nn.argmax(axis=1)
disagree_arr = ~((xgb_top == hgb_top) & (hgb_top == nn_top))

test_df = test_df.merge(bearings_df, on="bearing_model", how="left")
test_df["pred_label"] = sub_df["label"].values
test_df["confidence"] = test_adj.max(axis=1).round(4)
test_df["disagree"] = disagree_arr
test_df["idx"] = np.arange(len(test_df))

WIN = np.hanning(FS).astype(np.float32)
SCALE = WIN.sum() / 2.0
SOS = signal.butter(4, [400, 1000], btype="bandpass", fs=FS, output="sos")

predictor = LivePredictor()


class SimulateRequest(BaseModel):
    machine_type: str = "fan"
    rpm: float = Field(1500.0, ge=600.0, le=3800.0)
    bearing_model: str = "6205"
    sensor_mount: str = "bearing_housing"
    load_pct: float = Field(60.0, ge=10.0, le=100.0)
    power_kw: float = 15.0
    age_years: float = 4.5
    temperature_c: float = 46.0
    fault_type: str = "bearing_fault"
    severity: float = Field(1.0, ge=0.2, le=2.5)
    seed: int = 42


class PredictRequest(BaseModel):
    machine_type: str = "pump"
    rpm: float = 1800.0
    bearing_model: str = "6205"
    sensor_mount: str = "bearing_housing"
    load_pct: float = 60.0
    power_kw: float = 15.0
    age_years: float = 5.0
    temperature_c: float = 45.0
    signal: list[float]


@app.get("/")
def index():
    return FileResponse(f"{SRC}/static/index.html")


@app.get("/api/summary")
def get_summary():
    counts = test_df["pred_label"].value_counts().to_dict()
    by_type = pd.crosstab(test_df["machine_type"], test_df["pred_label"]).to_dict(orient="index")
    by_mount = pd.crosstab(test_df["sensor_mount"], test_df["pred_label"]).to_dict(orient="index")
    return {
        "total_test_machines": len(test_df),
        "uncertain_count": int(((test_df["confidence"] < 0.75) | test_df["disagree"]).sum()),
        "disagree_count": int(test_df["disagree"].sum()),
        "cv_scores": {
            "XGBoost": 0.96702,
            "HistGBDT": 0.96593,
            "OrderTabNet (1D-CNN+MLP)": 0.96256,
            "Ensemble (Blended + Tuned)": 0.96857,
        },
        "per_class_f1": {
            "bearing_fault": 0.9709,
            "healthy": 0.9532,
            "imbalance": 0.9598,
            "looseness": 0.9830,
            "misalignment": 0.9760,
        },
        "class_counts": counts,
        "by_machine_type": by_type,
        "by_sensor_mount": by_mount,
    }


@app.get("/api/machines")
def list_machines(
    label: str = Query("", description="Filter by predicted label"),
    machine_type: str = Query("", description="Filter by machine_type"),
    sensor_mount: str = Query("", description="Filter by sensor_mount"),
    uncertain_only: bool = Query(False, description="Only show low-confidence or model-disagreement cases"),
    q: str = Query("", description="Search by machine ID"),
    limit: int = Query(60, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    df = test_df
    if label:
        df = df[df["pred_label"] == label]
    if machine_type:
        df = df[df["machine_type"] == machine_type]
    if sensor_mount:
        df = df[df["sensor_mount"] == sensor_mount]
    if uncertain_only:
        df = df[(df["confidence"] < 0.75) | df["disagree"]]
    if q:
        df = df[df["id"].str.contains(q.strip(), case=False, na=False)]

    total = len(df)
    cols = [
        "idx", "id", "machine_type", "rpm", "load_pct", "power_kw",
        "bearing_model", "sensor_mount", "temperature_c", "pred_label", "confidence", "disagree",
    ]
    page = df.iloc[offset : offset + limit][cols]
    return {"total": total, "items": page.to_dict(orient="records")}


@app.get("/api/machine/{idx}")
def get_machine(idx: int):
    if idx < 0 or idx >= len(test_df):
        raise HTTPException(status_code=404, detail="Machine index out of range")

    row = test_df.iloc[idx]
    x = X_test[idx]
    x_zm = x - x.mean()

    spec = np.abs(np.fft.rfft(x_zm * WIN)) / SCALE
    x_bp = signal.sosfiltfilt(SOS, x_zm)
    env = np.abs(signal.hilbert(x_bp))
    env_spec = np.abs(np.fft.rfft((env - env.mean()) * WIN)) / SCALE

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

    meta_dict = {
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
        "disagree": bool(row["disagree"]),
    }

    f_row = F_test.iloc[idx].to_dict()
    physics = explain_physics(f_row, meta_dict, bearings_df)
    fix_plan = prescribe_fix(meta_dict["pred_label"], meta_dict["confidence"], f_row, meta_dict)

    return {
        "meta": meta_dict,
        "markers": markers,
        "probs": probs,
        "physics": physics,
        "fix_plan": fix_plan,
        "waveform": np.round(x[:512], 5).tolist(),
        "spectrum": np.round(spec[:500], 5).tolist(),
        "env_spectrum": np.round(env_spec[:300], 5).tolist(),
    }


@app.get("/api/stream_tick")
def stream_tick(fault_bias: str = Query("", description="Optional fault filter for live stream demo")):
    """Sample a machine packet from the live factory stream with full diagnosis & fix prescription."""
    df = test_df if not fault_bias else test_df[test_df["pred_label"] == fault_bias]
    if len(df) == 0:
        df = test_df
    idx = int(df.sample(n=1).iloc[0]["idx"])
    return get_machine(idx)


@app.post("/api/simulate")
def simulate_and_predict(req: SimulateRequest):
    sig = simulate_signal(
        machine_type=req.machine_type,
        rpm=req.rpm,
        bearing_model=req.bearing_model,
        sensor_mount=req.sensor_mount,
        load_pct=req.load_pct,
        fault_type=req.fault_type,
        severity=req.severity,
        seed=req.seed,
    )
    meta = {
        "machine_type": req.machine_type,
        "rpm": req.rpm,
        "bearing_model": req.bearing_model,
        "sensor_mount": req.sensor_mount,
        "load_pct": req.load_pct,
        "power_kw": req.power_kw,
        "age_years": req.age_years,
        "temperature_c": req.temperature_c,
    }
    res = predictor.predict_single(sig, meta)
    res["injected_fault"] = req.fault_type
    return res


@app.post("/api/predict")
def predict_custom(req: PredictRequest):
    if len(req.signal) != FS:
        raise HTTPException(status_code=400, detail=f"Expected {FS} samples (1s at 2048 Hz), got {len(req.signal)}")
    meta = req.model_dump(exclude={"signal"})
    return predictor.predict_single(np.array(req.signal, dtype=np.float32), meta)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
