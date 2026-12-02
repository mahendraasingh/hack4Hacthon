import json
import os
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import signal
from features import extract_features, FS

SRC = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(SRC), "data")
MODELS_DIR = os.path.join(SRC, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

CLASSES = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
NORM_COLS = [
    "rms", "peak", "crest", "kurtosis", "ord_1_0_amp", "ord_2_0_amp", "ord_3_0_amp",
    "sum_4x_10x", "sum_half_orders", "bp_rms", "env_rms", "env_bearing_max_amp", "temperature_c",
]


def train_and_export_live_model():
    t0 = time.time()
    F_train = pd.read_pickle(f"{SRC}/F_train.pkl")
    train_df = pd.read_csv(f"{DATA}/train_machines.csv")
    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y = train_df["label"].map(cls_to_idx).values

    # Save group normalization stats for live single-sample inference
    grp_tr = train_df["machine_type"] + "_" + train_df["sensor_mount"]
    grp_stats = {}
    for col in NORM_COLS:
        agg = pd.DataFrame({"grp": grp_tr, "val": F_train[col].values}).groupby("grp")["val"].agg(["mean", "std"])
        grp_stats[col] = {
            g: {"mean": float(row["mean"]), "std": float(row["std"]) + 1e-6}
            for g, row in agg.iterrows()
        }
    with open(f"{MODELS_DIR}/group_stats.json", "w", encoding="utf-8") as f:
        json.dump({"norm_cols": NORM_COLS, "stats": grp_stats, "feature_names": list(F_train.columns)}, f, indent=2)

    # Train full XGBoost model (220 trees, matching 5-fold CV optimal iteration)
    model = xgb.XGBClassifier(
        n_estimators=220,
        learning_rate=0.06,
        max_depth=5,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_alpha=1.0,
        reg_lambda=5.0,
        objective="multi:softprob",
        num_class=len(CLASSES),
        tree_method="hist",
        n_jobs=1,
        random_state=42,
    )
    model.fit(F_train, y, verbose=False)
    model.save_model(f"{MODELS_DIR}/xgb_live.json")
    print(f"Exported xgb_live.json and group_stats.json in {time.time()-t0:.1f}s")


class LivePredictor:
    """Runs feature extraction, group normalization, live XGBoost inference, and physics diagnostics."""

    def __init__(self, models_dir: str = MODELS_DIR, data_dir: str = DATA):
        self.bearings_df = pd.read_csv(f"{data_dir}/bearings.csv")
        with open(f"{models_dir}/group_stats.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.norm_cols = meta["norm_cols"]
        self.grp_stats = meta["stats"]
        self.feature_names = meta["feature_names"]

        self.model = xgb.XGBClassifier()
        self.model.load_model(f"{models_dir}/xgb_live.json")

        self.win = np.hanning(FS).astype(np.float32)
        self.scale = self.win.sum() / 2.0
        self.sos = signal.butter(4, [400, 1000], btype="bandpass", fs=FS, output="sos")

    def predict_single(self, x_raw: np.ndarray, meta_dict: dict) -> dict:
        x = np.asarray(x_raw, dtype=np.float32).reshape(1, FS)
        df_meta = pd.DataFrame([meta_dict])
        feats = extract_features(x, df_meta, self.bearings_df)

        grp = f"{meta_dict['machine_type']}_{meta_dict['sensor_mount']}"
        for col in self.norm_cols:
            st = self.grp_stats[col].get(grp, {"mean": 0.0, "std": 1.0})
            feats[f"{col}_grp_z"] = np.float32((feats[col].values[0] - st["mean"]) / st["std"])

        feats = feats[self.feature_names]
        probs = self.model.predict_proba(feats)[0]
        pred_idx = int(np.argmax(probs))

        row_f = feats.iloc[0].to_dict()
        physics = explain_physics(row_f, meta_dict, self.bearings_df)
        fix_plan = prescribe_fix(CLASSES[pred_idx], float(probs[pred_idx]), row_f, meta_dict)

        x_zm = x[0] - x[0].mean()
        spec = np.abs(np.fft.rfft(x_zm * self.win)) / self.scale
        x_bp = signal.sosfiltfilt(self.sos, x_zm)
        env = np.abs(signal.hilbert(x_bp))
        env_spec = np.abs(np.fft.rfft((env - env.mean()) * self.win)) / self.scale

        f1 = float(meta_dict["rpm"]) / 60.0
        b_row = self.bearings_df[self.bearings_df["bearing_model"] == meta_dict["bearing_model"]].iloc[0]

        return {
            "pred_label": CLASSES[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
            "probs": {c: round(float(probs[i]), 4) for i, c in enumerate(CLASSES)},
            "physics": physics,
            "fix_plan": fix_plan,
            "markers": {
                "1X": round(f1, 2),
                "2X": round(2 * f1, 2),
                "3X": round(3 * f1, 2),
                "bpfo": round(float(b_row["bpfo_order"]) * f1, 2),
                "bpfi": round(float(b_row["bpfi_order"]) * f1, 2),
                "bsf2": round(2.0 * float(b_row["bsf_order"]) * f1, 2),
                "ftf": round(float(b_row["ftf_order"]) * f1, 2),
            },
            "waveform": np.round(x[0, :512], 5).tolist(),
            "spectrum": np.round(spec[:500], 5).tolist(),
            "env_spectrum": np.round(env_spec[:300], 5).tolist(),
        }


def explain_physics(f: dict, meta: dict, bearings_df: pd.DataFrame) -> dict:
    """Generate human-readable engineering diagnostics from vibration & envelope features."""
    f1 = float(meta["rpm"]) / 60.0
    hum_overlap = min(abs(f1 - 50.0), abs(2 * f1 - 50.0), abs(2 * f1 - 100.0), abs(3 * f1 - 100.0)) < 2.5

    indicators = [
        {
            "name": "1X Shaft Vibration",
            "value": f"{f['ord_1_0_amp']:.4f} g (z={f['ord_1_0_amp_grp_z']:+.2f})",
            "status": "critical" if f["ord_1_0_amp_grp_z"] > 1.8 else ("elevated" if f["ord_1_0_amp_grp_z"] > 0.8 else "normal"),
        },
        {
            "name": "2X / 1X Ratio (Misalignment)",
            "value": f"{f['ratio_2x_1x']:.2f}x (2X={f['ord_2_0_amp']:.4f} g)",
            "status": "critical" if f["ratio_2x_1x"] > 0.65 and f["ord_2_0_amp_grp_z"] > 1.0 else ("elevated" if f["ratio_2x_1x"] > 0.4 else "normal"),
        },
        {
            "name": "High Harmonics (4X–10X) & Half-Orders",
            "value": f"4-10X={f['sum_4x_10x']:.4f} g · 0.5X SNR={f['half_snr_max']:.1f}",
            "status": "critical" if f["sum_4x_10x_grp_z"] > 1.5 or f["half_snr_max"] > 4.0 else ("elevated" if f["sum_4x_10x_grp_z"] > 0.7 else "normal"),
        },
        {
            "name": "Bearing Envelope (400–1000 Hz)",
            "value": f"Env RMS={f['env_rms']:.4f} g · Max SNR={f['env_bearing_max_snr']:.1f}",
            "status": "critical" if f["env_bearing_max_snr"] > 3.5 or f["env_rms_grp_z"] > 1.5 else ("elevated" if f["env_rms_grp_z"] > 0.7 else "normal"),
        },
        {
            "name": "Knock Repeatability (vs Odd Knock)",
            "value": f"Peak/Med={f['env_chunk_max_ratio']:.2f} · Crest={f['crest']:.2f}",
            "status": "elevated" if f["crest"] > 3.3 and f["env_chunk_max_ratio"] < 2.2 else "normal",
        },
        {
            "name": "50/100 Hz Electrical Hum Check",
            "value": "Near 50/100 Hz harmonic" if hum_overlap else "Clear of 50/100 Hz",
            "status": "elevated" if hum_overlap else "normal",
        },
    ]
    return {"indicators": indicators, "hum_overlap": hum_overlap}


def prescribe_fix(label: str, confidence: float, f: dict, meta: dict) -> dict:
    """Generate actionable maintenance & repair prescription based on fault, machine, and severity."""
    mtype = meta.get("machine_type", "machine")
    bmodel = meta.get("bearing_model", "bearing")
    temp = float(meta.get("temperature_c", 45.0))
    rms_z = float(f.get("rms_grp_z", 0.0))

    if label == "healthy":
        return {
            "urgency": "NORMAL",
            "sla": "Routine Monitoring",
            "title": "Machine Operating Within Normal Baseline",
            "actions": [
                f"Continue standard 2,048 Hz periodic vibration logging on {mtype}.",
                "No mechanical intervention required.",
            ],
        }

    if label == "bearing_fault":
        urgency = "CRITICAL" if (temp > 52.0 or f.get("env_bearing_max_snr", 0) > 4.0) else "HIGH"
        return {
            "urgency": urgency,
            "sla": "Inspect within 12–24h" if urgency == "CRITICAL" else "Schedule within 48h",
            "title": f"Bearing Raceway/Ball Damage ({bmodel})",
            "actions": [
                f"Inspect and replace {bmodel} bearing (housing temp {temp:.1f}°C).",
                "Check lubrication contamination and grease condition.",
                "Verify post-repair 400–1000 Hz envelope RMS returns to baseline.",
            ],
        }

    if label == "looseness":
        urgency = "HIGH" if rms_z > 1.2 else "MEDIUM"
        return {
            "urgency": urgency,
            "sla": "Torque & Inspect within 24–48h",
            "title": "Structural / Mechanical Looseness",
            "actions": [
                f"Check and re-torque {mtype} baseplate anchor bolts and frame mounts.",
                "Inspect bearing housing fit, shaft keyway, and foundation for cracks.",
                "Confirm 4X–10X harmonics and half-orders (0.5X, 1.5X) drop after tightening.",
            ],
        }

    if label == "misalignment":
        urgency = "HIGH" if f.get("ratio_2x_1x", 0) > 0.7 else "MEDIUM"
        return {
            "urgency": urgency,
            "sla": "Re-align within 72h",
            "title": "Shaft / Coupling Misalignment",
            "actions": [
                f"Perform laser shaft alignment between motor and {mtype} coupling.",
                "Check for soft-foot on motor feet and thermal growth compensation.",
                "Verify 2X/1X amplitude ratio drops below 0.35 after alignment.",
            ],
        }

    # imbalance
    urgency = "HIGH" if rms_z > 1.5 else "MEDIUM"
    return {
        "urgency": urgency,
        "sla": "Balance within 72h",
        "title": "Rotor Mass Imbalance",
        "actions": [
            f"Clean material buildup (dirt/scale) on {mtype} rotor/impeller/blades.",
            "Perform single-plane or two-plane trim balancing at running speed (1X).",
            "Re-measure 1X amplitude to confirm return to normal group baseline.",
        ],
    }


def simulate_signal(
    machine_type: str,
    rpm: float,
    bearing_model: str,
    sensor_mount: str,
    load_pct: float,
    fault_type: str,
    severity: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a realistic 2,048 Hz, 1-second vibration signal for testing."""
    rng = np.random.default_rng(seed)
    t = np.arange(FS, dtype=np.float32) / FS
    f1 = rpm / 60.0
    atten = 0.65 if sensor_mount == "motor_base" else 1.0
    base_amp = {"fan": 0.06, "pump": 0.05, "conveyor_motor": 0.045, "compressor": 0.04}.get(machine_type, 0.05)
    load_scale = 0.8 + 0.4 * (load_pct / 100.0)

    # Healthy baseline: 1X + machine tone + 50/100 Hz hum + white noise
    x = base_amp * load_scale * np.sin(2 * np.pi * f1 * t)
    x += 0.012 * np.sin(2 * np.pi * 50.0 * t + 0.4) + 0.008 * np.sin(2 * np.pi * 100.0 * t + 1.1)
    x += rng.normal(0.0, 0.018, size=FS).astype(np.float32)

    if fault_type == "imbalance":
        x += severity * 0.16 * load_scale * np.sin(2 * np.pi * f1 * t + 0.5)
    elif fault_type == "misalignment":
        x += severity * 0.03 * np.sin(2 * np.pi * f1 * t)
        x += severity * 0.10 * np.sin(2 * np.pi * 2.0 * f1 * t + 0.3)
        x += severity * 0.04 * np.sin(2 * np.pi * 3.0 * f1 * t + 0.7)
    elif fault_type == "looseness":
        for k in range(2, 10):
            x += severity * (0.028 / (k ** 0.55)) * np.sin(2 * np.pi * k * f1 * t + k * 0.4)
        for h in [0.5, 1.5, 2.5]:
            x += severity * 0.012 * np.sin(2 * np.pi * h * f1 * t)
        x = np.where(x > 0.12, 0.12 + 0.3 * (x - 0.12), x)
    elif fault_type == "bearing_fault":
        bearings = pd.read_csv(f"{DATA}/bearings.csv")
        row = bearings[bearings["bearing_model"] == bearing_model].iloc[0]
        f_fault = float(row["bpfo_order"]) * f1
        period = 1.0 / f_fault
        knock_times = np.arange(0.01, 1.0, period)
        ring_freq = 680.0
        for kt in knock_times:
            dt = t - kt
            mask = (dt >= 0) & (dt < 0.025)
            x[mask] += severity * atten * 0.35 * np.exp(-220.0 * dt[mask]) * np.sin(2 * np.pi * ring_freq * dt[mask])

    return x.astype(np.float32)


if __name__ == "__main__":
    train_and_export_live_model()

