import numpy as np
import pandas as pd
from scipy import signal, stats


FS = 2048
HALF_ORDERS = [0.5, 1.5, 2.5, 3.5, 4.5]
INT_ORDERS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
ALL_ORDERS = HALF_ORDERS + INT_ORDERS

BANDS = [0, 10, 20, 35, 45, 55, 70, 95, 105, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1025]


def _order_peak_and_snr(spec: np.ndarray, freqs: np.ndarray, hw_min: float = 1.5, rel_hw: float = 0.012):
    """Vectorized extraction of peak amplitude and local SNR around target frequencies."""
    n = spec.shape[0]
    peaks = np.zeros(n, dtype=np.float32)
    snrs = np.zeros(n, dtype=np.float32)
    n_bins = spec.shape[1]

    for i in range(n):
        c = freqs[i]
        hw = max(hw_min, rel_hw * c)
        lo = max(1, int(np.floor(c - hw)))
        hi = min(n_bins - 1, int(np.ceil(c + hw)))
        if lo > hi:
            continue
        pk = spec[i, lo : hi + 1].max()
        peaks[i] = pk

        bg_lo = max(1, int(np.floor(c - 15.0)))
        bg_hi = min(n_bins - 1, int(np.ceil(c + 15.0)))
        # Exclude peak window for background median
        left = spec[i, bg_lo:lo] if lo > bg_lo else np.empty(0, dtype=np.float32)
        right = spec[i, hi + 1 : bg_hi + 1] if bg_hi > hi else np.empty(0, dtype=np.float32)
        bg = np.concatenate([left, right])
        med = np.median(bg) if bg.size > 0 else 1e-6
        snrs[i] = pk / (med + 1e-6)
    return peaks, snrs


def extract_features(X_raw: np.ndarray, df_meta: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    """Extract time-domain, spectral, order-tracked, envelope, and metadata features."""
    df = df_meta.merge(bearings_df, on="bearing_model", how="left")
    n = len(df)
    X = X_raw.astype(np.float32)
    X_zm = X - X.mean(axis=1, keepdims=True)

    feats = {}

    # 1. Time-domain statistics
    rms = X_zm.std(axis=1) + 1e-9
    abs_x = np.abs(X_zm)
    peak = abs_x.max(axis=1)
    mean_abs = abs_x.mean(axis=1) + 1e-9
    sqrt_abs_mean_sq = (np.mean(np.sqrt(abs_x), axis=1) ** 2) + 1e-9

    feats["mean_raw"] = X.mean(axis=1)
    feats["rms"] = rms
    feats["peak"] = peak
    feats["ptp"] = X_zm.max(axis=1) - X_zm.min(axis=1)
    feats["crest"] = peak / rms
    feats["shape_factor"] = rms / mean_abs
    feats["impulse_factor"] = peak / mean_abs
    feats["clearance_factor"] = peak / sqrt_abs_mean_sq
    feats["kurtosis"] = stats.kurtosis(X_zm, axis=1)
    feats["skew"] = stats.skew(X_zm, axis=1)

    pcts = np.percentile(X_zm, [1, 5, 10, 25, 50, 75, 90, 95, 99], axis=1)
    for idx, p in enumerate([1, 5, 10, 25, 50, 75, 90, 95, 99]):
        feats[f"p{p:02d}"] = pcts[idx]

    # Asymmetry / clipping features (looseness)
    pos_x = np.maximum(X_zm, 0.0)
    neg_x = np.maximum(-X_zm, 0.0)
    pos_rms = np.sqrt(np.mean(pos_x ** 2, axis=1)) + 1e-9
    neg_rms = np.sqrt(np.mean(neg_x ** 2, axis=1)) + 1e-9
    feats["pos_neg_rms_ratio"] = pos_rms / neg_rms
    feats["pos_neg_rms_diff"] = np.abs(pos_rms - neg_rms) / rms
    feats["pos_neg_peak_ratio"] = (X_zm.max(axis=1) + 1e-6) / (-X_zm.min(axis=1) + 1e-6)
    feats["p99_plus_p01"] = feats["p99"] + feats["p01"]
    feats["p95_plus_p05"] = feats["p95"] + feats["p05"]
    feats["abs_p99_plus_p01_norm"] = np.abs(feats["p99_plus_p01"]) / rms
    feats["frac_gt_2std"] = (X_zm > 2.0 * rms[:, None]).mean(axis=1)
    feats["frac_lt_2std"] = (X_zm < -2.0 * rms[:, None]).mean(axis=1)
    feats["frac_gt_3std"] = (abs_x > 3.0 * rms[:, None]).mean(axis=1)

    # First-difference features (high-frequency roughness / impacts)
    dx = np.diff(X_zm, axis=1)
    feats["dx_rms"] = dx.std(axis=1)
    feats["dx_rms_ratio"] = feats["dx_rms"] / rms
    feats["dx_kurtosis"] = stats.kurtosis(dx, axis=1)

    # 2. Hann-windowed FFT
    win = np.hanning(FS).astype(np.float32)
    scale = win.sum() / 2.0
    S = np.abs(np.fft.rfft(X_zm * win, axis=1)) / scale  # amplitude in g
    P = S ** 2

    total_power = P[:, 1:].sum(axis=1) + 1e-12
    feats["log_total_power"] = np.log(total_power)

    for a, b in zip(BANDS[:-1], BANDS[1:]):
        be = P[:, max(1, a):b].sum(axis=1)
        feats[f"log_band_{a}_{b}"] = np.log(be + 1e-12)
        feats[f"frac_band_{a}_{b}"] = be / total_power

    # Spectral shape
    freqs_axis = np.arange(S.shape[1], dtype=np.float32)
    p_norm = P[:, 1:] / total_power[:, None]
    feats["spec_centroid"] = (p_norm * freqs_axis[1:][None, :]).sum(axis=1)
    feats["spec_entropy"] = -(p_norm * np.log(p_norm + 1e-12)).sum(axis=1)
    feats["spec_flatness"] = np.exp(np.log(P[:, 1:] + 1e-12).mean(axis=1)) / (P[:, 1:].mean(axis=1) + 1e-12)

    # 400-1000 Hz spectral shape
    p_hf = P[:, 400:1001]
    hf_tot = p_hf.sum(axis=1) + 1e-12
    feats["hf_400_1000_frac"] = hf_tot / total_power
    feats["hf_500_900_frac"] = P[:, 500:901].sum(axis=1) / total_power
    feats["hf_peak"] = S[:, 400:1001].max(axis=1)

    # Electrical hum bins (50 Hz, 100 Hz)
    feats["amp_50hz"] = S[:, 49:52].max(axis=1)
    feats["amp_100hz"] = S[:, 99:102].max(axis=1)

    # 3. Order-tracked FFT amplitudes & SNRs
    f1 = (df["rpm"].values / 60.0).astype(np.float32)
    feats["f1_hz"] = f1
    feats["dist_1x_50"] = np.abs(f1 - 50.0)
    feats["dist_2x_50"] = np.abs(2.0 * f1 - 50.0)
    feats["dist_2x_100"] = np.abs(2.0 * f1 - 100.0)
    feats["dist_3x_100"] = np.abs(3.0 * f1 - 100.0)

    order_amps = {}
    order_snrs = {}
    for o in ALL_ORDERS:
        name = f"ord_{str(o).replace('.', '_')}"
        pk, snr = _order_peak_and_snr(S, o * f1)
        feats[f"{name}_amp"] = pk
        feats[f"{name}_snr"] = snr
        feats[f"{name}_log"] = np.log(pk + 1e-9)
        feats[f"{name}_rms_frac"] = pk / rms
        order_amps[o] = pk
        order_snrs[o] = snr

    # Key harmonic ratios & aggregates
    a1 = order_amps[1.0] + 1e-6
    a2 = order_amps[2.0] + 1e-6
    a3 = order_amps[3.0] + 1e-6
    feats["ratio_2x_1x"] = order_amps[2.0] / a1
    feats["ratio_3x_1x"] = order_amps[3.0] / a1
    feats["ratio_3x_2x"] = order_amps[3.0] / a2
    feats["ratio_2x3x_1x"] = (order_amps[2.0] + order_amps[3.0]) / a1

    high_harm = sum(order_amps[o] for o in [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    very_high_harm = sum(order_amps[o] for o in [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    half_harm = sum(order_amps[o] for o in HALF_ORDERS)
    half_snr_max = np.maximum.reduce([order_snrs[o] for o in HALF_ORDERS])
    half_snr_mean = np.mean([order_snrs[o] for o in HALF_ORDERS], axis=0)
    high_snr_mean = np.mean([order_snrs[o] for o in [4.0, 5.0, 6.0, 7.0, 8.0]], axis=0)

    feats["sum_3x_10x"] = high_harm
    feats["sum_4x_10x"] = very_high_harm
    feats["ratio_high_1x"] = very_high_harm / a1
    feats["ratio_high_1x2x"] = very_high_harm / (a1 + a2)
    feats["sum_half_orders"] = half_harm
    feats["ratio_half_1x"] = half_harm / a1
    feats["half_snr_max"] = half_snr_max
    feats["half_snr_mean"] = half_snr_mean
    feats["high_snr_mean"] = high_snr_mean

    # 4. Bandpass (400-1000 Hz) & Envelope Spectrum (bearing faults)
    sos = signal.butter(4, [400, 1000], btype="bandpass", fs=FS, output="sos")
    X_bp = signal.sosfiltfilt(sos, X_zm, axis=1).astype(np.float32)
    bp_rms = X_bp.std(axis=1) + 1e-9
    bp_peak = np.abs(X_bp).max(axis=1)
    feats["bp_rms"] = bp_rms
    feats["bp_peak"] = bp_peak
    feats["bp_crest"] = bp_peak / bp_rms
    feats["bp_kurtosis"] = stats.kurtosis(X_bp, axis=1)
    feats["bp_rms_ratio"] = bp_rms / rms

    env = np.abs(signal.hilbert(X_bp, axis=1)).astype(np.float32)
    env_zm = env - env.mean(axis=1, keepdims=True)
    env_rms = env_zm.std(axis=1) + 1e-9
    feats["env_mean"] = env.mean(axis=1)
    feats["env_rms"] = env_rms
    feats["env_max"] = env.max(axis=1)
    feats["env_crest"] = env.max(axis=1) / env_rms
    feats["env_kurtosis"] = stats.kurtosis(env, axis=1)
    feats["env_skew"] = stats.skew(env, axis=1)
    feats["env_p99_p50"] = np.percentile(env, 99, axis=1) / (np.percentile(env, 50, axis=1) + 1e-6)

    # Chunk-level consistency of knocks (distinguishes repeating bearing knocks from odd process knock)
    chunks = env.reshape(n, 8, 256)
    c_max = chunks.max(axis=2)
    c_rms = chunks.std(axis=2)
    feats["env_chunk_max_min"] = c_max.min(axis=1)
    feats["env_chunk_max_med"] = np.median(c_max, axis=1)
    feats["env_chunk_max_ratio"] = c_max.max(axis=1) / (np.median(c_max, axis=1) + 1e-6)
    feats["env_chunk_rms_cv"] = c_rms.std(axis=1) / (c_rms.mean(axis=1) + 1e-6)
    feats["env_chunk_rms_min"] = c_rms.min(axis=1)

    # Envelope FFT
    E = np.abs(np.fft.rfft(env_zm * win, axis=1)) / scale
    feats["env_spec_max"] = E[:, 1:400].max(axis=1)

    bearing_freqs = {
        "bpfo": df["bpfo_order"].values * f1,
        "bpfo2": 2.0 * df["bpfo_order"].values * f1,
        "bpfi": df["bpfi_order"].values * f1,
        "bpfi2": 2.0 * df["bpfi_order"].values * f1,
        "bpfi_m1": (df["bpfi_order"].values - 1.0) * f1,
        "bpfi_p1": (df["bpfi_order"].values + 1.0) * f1,
        "bsf2": 2.0 * df["bsf_order"].values * f1,
        "bsf1": df["bsf_order"].values * f1,
        "ftf": df["ftf_order"].values * f1,
    }
    b_snrs = []
    b_amps = []
    for bname, bfreq in bearing_freqs.items():
        pk, snr = _order_peak_and_snr(E, bfreq)
        feats[f"env_{bname}_amp"] = pk
        feats[f"env_{bname}_snr"] = snr
        feats[f"env_{bname}_norm"] = pk / env_rms
        if bname in ("bpfo", "bpfi", "bsf2", "ftf"):
            b_snrs.append(snr)
            b_amps.append(pk)

    feats["env_bearing_max_snr"] = np.maximum.reduce(b_snrs)
    feats["env_bearing_sum_snr"] = np.sum(b_snrs, axis=0)
    feats["env_bearing_max_amp"] = np.maximum.reduce(b_amps)
    feats["env_bearing_max_norm"] = feats["env_bearing_max_amp"] / env_rms

    # Also check envelope peaks at 1X, 2X
    e1_pk, e1_snr = _order_peak_and_snr(E, f1)
    e2_pk, e2_snr = _order_peak_and_snr(E, 2.0 * f1)
    feats["env_1x_amp"] = e1_pk
    feats["env_1x_snr"] = e1_snr
    feats["env_2x_amp"] = e2_pk
    feats["env_2x_snr"] = e2_snr

    # 5. Metadata features
    feats["rpm"] = df["rpm"].values.astype(np.float32)
    feats["load_pct"] = df["load_pct"].values.astype(np.float32)
    feats["power_kw"] = df["power_kw"].values.astype(np.float32)
    feats["age_years"] = df["age_years"].values.astype(np.float32)
    feats["temperature_c"] = df["temperature_c"].values.astype(np.float32)
    feats["motor_base"] = (df["sensor_mount"].values == "motor_base").astype(np.float32)

    for ty in ["pump", "fan", "compressor", "conveyor_motor"]:
        feats[f"type_{ty}"] = (df["machine_type"].values == ty).astype(np.float32)

    for bm in ["6205", "6206", "6305", "6308", "NU206", "22310"]:
        feats[f"bm_{bm}"] = (df["bearing_model"].values == bm).astype(np.float32)

    # Bearing geometry raw orders
    feats["bpfo_order"] = df["bpfo_order"].values.astype(np.float32)
    feats["bpfi_order"] = df["bpfi_order"].values.astype(np.float32)
    feats["bsf_order"] = df["bsf_order"].values.astype(np.float32)
    feats["ftf_order"] = df["ftf_order"].values.astype(np.float32)

    # Metadata interactions
    feats["temp_per_load"] = feats["temperature_c"] / (feats["load_pct"] + 10.0)
    feats["load_x_power"] = feats["load_pct"] * feats["power_kw"]

    out = pd.DataFrame(feats)
    return out.astype(np.float32)

