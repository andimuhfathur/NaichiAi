"""
Naichi Cafe AI Training & Scheduled Retraining Pipeline (v2.2.0)
- Model 1: WeightedDecayKNN (Hybrid Audit Pengadaan 4 Jalur + Sample Weight Decay)
- Model 2: RandomForestRegressor (Prediksi Porsi Harian + Paceklik + Ramadhan)

Mendukung Scheduled Retraining bulanan dari data live Laravel:
  python train_ai.py --feedback-csv data/feedback_admin.csv --pos-daily-csv data/pos_daily_live.csv
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from ml_core import (
    AUDIT_FEATURE_NAMES,
    DEMAND_FEATURE_NAMES,
    WeightedDecayKNN,
    compute_synthetic_weight,
    extract_audit_features,
    extract_demand_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import tempfile

def atomic_joblib_dump(obj: Any, path: str) -> None:
    """Simpan file model .joblib secara atomik agar tidak korup saat diganti."""
    dir_name = os.path.dirname(os.path.abspath(path))
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=dir_name)
    os.close(fd)
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    dir_name = os.path.dirname(os.path.abspath(path))
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=dir_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise



def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_cold_start_audit_data(
    config: Dict[str, Any],
    baseline: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Membuat dataset pancingan (cold-start) untuk keempat jalur belanja.
    Dataset ini BUKAN pengganti data lapangan riil; bobotnya otomatis meluruh
    (0.30 -> 0.00) seiring masuknya label WAJAR/JANGGAL dari Om Ari & Cika.
    """
    rng = np.random.default_rng(seed)
    items = baseline["items"]
    by_channel: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
        "pasar_basah_subuh": [],
        "toko_grosir_kering": [],
        "pemasok_rutin": [],
        "online": [],
    }
    for k, v in items.items():
        by_channel[v["jalur_default"]].append((k, v))

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    tags: List[str] = []

    # 1) Normal transactions across all 4 channels (480 rows)
    for ch, ch_items in by_channel.items():
        for _ in range(120):
            _, info = ch_items[int(rng.integers(0, len(ch_items)))]
            med = float(info["median_rp"])
            pct_noise = float(rng.uniform(-0.12, 0.14))
            if ch == "pemasok_rutin":
                pct_noise = float(rng.uniform(-0.05, 0.10))
            harga = max(1000.0, round(med * (1.0 + pct_noise), -2))
            qty = float(rng.integers(1, 12))

            if ch == "pasar_basah_subuh":
                jam = float(rng.uniform(5.0, 7.8))
            elif ch == "toko_grosir_kering":
                jam = float(rng.uniform(9.0, 16.5))
            else:
                jam = float(rng.uniform(7.0, 20.0))

            qty_terima = None
            if info.get("wajib_timbang_ulang") and rng.random() < 0.7:
                qty_terima = round(qty * float(rng.uniform(0.94, 1.0)), 2)

            p_status = "prioritas" if rng.random() < 0.35 else "normal"
            vec, _ = extract_audit_features(harga, med, qty, jam, ch, config, qty_terima, p_status)
            X_rows.append(vec)
            y_rows.append(0)
            tags.append(f"normal_{ch}")

    # 2) Non-material price spikes (>25% tapi selisih < Rp50rb -> labeled 0 agar tidak alert fatigue) (80 rows)
    cheap_items = [(k, v) for k, v in items.items() if v["median_rp"] <= 20000]
    for _ in range(80):
        _, info = cheap_items[int(rng.integers(0, len(cheap_items)))]
        ch = info["jalur_default"]
        med = float(info["median_rp"])
        pct = float(rng.uniform(0.26, 0.55))
        harga = round(med * (1.0 + pct), -2)
        # Pilih qty kecil agar total selisih < 50.000
        max_qty = max(1, int(45000 // max(1.0, (harga - med))))
        qty = float(rng.integers(1, min(max_qty + 1, 5)))
        jam = float(rng.uniform(5.2, 7.5)) if ch == "pasar_basah_subuh" else float(rng.uniform(10.0, 16.0))
        vec, _ = extract_audit_features(harga, med, qty, jam, ch, config, None, "normal")
        X_rows.append(vec)
        y_rows.append(0)
        tags.append("non_material_spike")

    # 3) Material price markup anomalies across ALL 4 channels (>25% / >15% rutin AND >= Rp50k) (200 rows)
    for ch, ch_items in by_channel.items():
        thr = config["procurement_channels"][ch]["price_increase_threshold_pct"] / 100.0
        for _ in range(50):
            _, info = ch_items[int(rng.integers(0, len(ch_items)))]
            med = float(info["median_rp"])
            pct = float(rng.uniform(thr + 0.01, thr + 0.65))
            harga = round(med * (1.0 + pct), -2)
            min_qty = max(1, int(np.ceil(52000.0 / max(1.0, (harga - med)))))
            qty = float(rng.integers(min_qty, min_qty + 8))
            jam = float(rng.uniform(5.5, 11.5)) if ch == "pasar_basah_subuh" else float(rng.uniform(9.0, 19.0))
            p_status = "blacklist" if rng.random() < 0.25 else "normal"
            vec, _ = extract_audit_features(harga, med, qty, jam, ch, config, None, p_status)
            X_rows.append(vec)
            y_rows.append(1)
            tags.append(f"markup_{ch}")

    # 4) Short-weight fraud (harga & jam normal, tapi qty_diterima_kg kurang >10%) (90 rows)
    weighed_items = [(k, v) for k, v in items.items() if v.get("wajib_timbang_ulang")]
    for _ in range(90):
        _, info = weighed_items[int(rng.integers(0, len(weighed_items)))]
        med = float(info["median_rp"])
        harga = round(med * float(rng.uniform(0.95, 1.08)), -2)
        qty = float(rng.integers(2, 10))
        short_pct = float(rng.uniform(0.11, 0.30))
        qty_terima = round(qty * (1.0 - short_pct), 2)
        jam = float(rng.uniform(5.2, 7.6))
        p_status = "blacklist" if rng.random() < 0.3 else "normal"
        vec, _ = extract_audit_features(harga, med, qty, jam, "pasar_basah_subuh", config, qty_terima, p_status)
        X_rows.append(vec)
        y_rows.append(1)
        tags.append("short_weight_weighed")

    # 5) Late wet-market reseller purchase (>08:30 WITA) with inflated price (50 rows)
    for _ in range(50):
        _, info = by_channel["pasar_basah_subuh"][int(rng.integers(0, len(by_channel["pasar_basah_subuh"])))]
        med = float(info["median_rp"])
        harga = round(med * float(rng.uniform(1.22, 1.55)), -2)
        qty = float(rng.integers(4, 14))
        jam = float(rng.uniform(8.5, 14.0))
        vec, _ = extract_audit_features(harga, med, qty, jam, "pasar_basah_subuh", config, None, "normal")
        X_rows.append(vec)
        y_rows.append(1)
        tags.append("late_wet_market")

    return np.vstack(X_rows), np.array(y_rows, dtype=np.int64), tags


def load_real_feedback_csv(
    csv_path: Optional[str],
    config: Dict[str, Any],
    baseline: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Memuat data berlabel asli dari tombol Wajar/Janggal Om Ari & Cika."""
    if not csv_path or not os.path.exists(csv_path):
        return None, None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None, None

    X_real: List[np.ndarray] = []
    y_real: List[int] = []
    items = baseline["items"]

    for _, row in df.iterrows():
        kode = str(row["kode_bahan"])
        if kode not in items:
            continue
        med = float(items[kode]["median_rp"])
        qty_terima = None if pd.isna(row.get("qty_diterima_kg")) else float(row["qty_diterima_kg"])
        vec, _ = extract_audit_features(
            harga_klaim=float(row["harga_satuan_klaim"]),
            median_rp=med,
            qty_klaim=float(row["qty_klaim"]),
            jam_wita=float(row["jam_belanja_wita"]),
            jalur_belanja=str(row["jalur_belanja"]),
            config=config,
            qty_diterima_kg=qty_terima,
            pedagang_status=str(row.get("pedagang_status", "normal")),
        )
        X_real.append(vec)
        y_real.append(1 if str(row["label_admin"]).upper() == "JANGGAL" else 0)

    if not X_real:
        return None, None
    return np.vstack(X_real), np.array(y_real, dtype=np.int64)


def generate_simulated_pos_daily(n_days: int = 365, seed: int = 42) -> pd.DataFrame:
    """
    Simulasi histori porsi harian Naichi Cafe Polewali Mandar untuk cold-start.
    JUJUR: Ini adalah data simulasi terkalibrasi (bukan transaksi POS asli) yang
    wajib diganti melalui --pos-daily-csv begitu POS web Fathur berjalan 2-3 bulan.
    """
    rng = np.random.default_rng(seed)
    records = []
    porsi_hist: List[float] = []

    for day_idx in range(n_days):
        dow = day_idx % 7
        is_weekend = 1 if dow in (5, 6) else 0
        is_holiday = 1 if (rng.random() < 0.04) else 0
        # Simulasi 30 hari Ramadhan + 45 hari paceklik lokal
        is_ramadhan = 1 if (60 <= day_idx < 90) else 0
        is_paceklik = 1 if (150 <= day_idx < 195 or 280 <= day_idx < 310) and not is_ramadhan else 0
        hujan = int(rng.choice([0, 1, 2], p=[0.65, 0.23, 0.12]))
        promo = 1 if (rng.random() < 0.08) else 0

        base = 170.0
        if is_weekend:
            base += 95.0
        if is_holiday:
            base += 55.0
        if is_ramadhan:
            base = 420.0 + (75.0 if is_weekend else 0.0)
        if is_paceklik:
            base *= 0.78
        if hujan == 1:
            base *= 0.92
        elif hujan == 2:
            base *= 0.80
        if promo:
            base += 30.0

        # Autocorrelation with recent trend
        r7 = float(np.mean(porsi_hist[-7:])) if len(porsi_hist) >= 7 else base
        r14 = float(np.mean(porsi_hist[-14:])) if len(porsi_hist) >= 14 else base
        trend_blend = 0.75 * base + 0.25 * r7
        porsi = max(40, int(round(trend_blend + rng.normal(0.0, 14.0))))
        porsi_hist.append(float(porsi))

        records.append(
            {
                "day_idx": day_idx,
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "is_holiday": is_holiday,
                "is_ramadhan": is_ramadhan,
                "is_paceklik": is_paceklik,
                "hujan_intensity": hujan,
                "rolling_avg_7": round(r7, 2),
                "rolling_avg_14": round(r14, 2),
                "promo_aktif": promo,
                "total_porsi": porsi,
            }
        )
    return pd.DataFrame(records)


def train_all(
    feedback_csv: Optional[str] = None,
    pos_daily_csv: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    config = load_json(os.path.join(BASE_DIR, "model_config.json"))
    baseline = load_json(os.path.join(BASE_DIR, "price_baseline.json"))
    models_dir = output_dir or os.path.join(BASE_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    # =========================================================================
    # MODEL 1: AUDIT PENGADAAN (WeightedDecayKNN)
    # =========================================================================
    X_syn, y_syn, syn_tags = generate_cold_start_audit_data(config, baseline, seed=42)
    X_real, y_real = load_real_feedback_csv(feedback_csv, config, baseline)
    n_real = 0 if y_real is None else len(y_real)

    decay_cfg = config["knn_decay"]
    w_syn = compute_synthetic_weight(
        n_real_feedback=n_real,
        initial_weight=decay_cfg["initial_synthetic_weight"],
        target_real_samples=decay_cfg["decay_target_real_samples"],
    )
    w_real = float(decay_cfg["real_feedback_weight"])

    # Stratified split on synthetic (plus real if present) for honest holdout evaluation
    X_syn_tr, X_syn_te, y_syn_tr, y_syn_te, tag_tr, tag_te = train_test_split(
        X_syn, y_syn, syn_tags, test_size=0.25, random_state=42, stratify=y_syn
    )

    if X_real is not None and y_real is not None and len(y_real) >= 10:
        X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(
            X_real, y_real, test_size=0.25, random_state=42, stratify=y_real if len(np.unique(y_real)) > 1 else None
        )
        X_train = np.vstack([X_syn_tr, X_r_tr])
        y_train = np.concatenate([y_syn_tr, y_r_tr])
        w_train = np.concatenate([np.full(len(y_syn_tr), w_syn), np.full(len(y_r_tr), w_real)])
        X_test = np.vstack([X_syn_te, X_r_te])
        y_test = np.concatenate([y_syn_te, y_r_te])
    else:
        X_train = X_syn_tr
        y_train = y_syn_tr
        w_train = np.full(len(y_syn_tr), w_syn if w_syn > 0 else 0.30)
        if X_real is not None and y_real is not None:
            X_train = np.vstack([X_train, X_real])
            y_train = np.concatenate([y_train, y_real])
            w_train = np.concatenate([w_train, np.full(len(y_real), w_real)])
        X_test = X_syn_te
        y_test = y_syn_te

    audit_model = WeightedDecayKNN(n_neighbors=int(decay_cfg["k_neighbors"]))
    audit_model.fit(X_train, y_train, sample_weight=w_train)

    y_pred_prob = audit_model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_prob >= float(decay_cfg["ml_alert_prob_threshold"])).astype(int)

    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    # Honest Blind-Spot Audit: What happens to short-weight test cases if staff skips qty_diterima_kg?
    sw_indices = [i for i, t in enumerate(tag_te) if t == "short_weight_weighed"]
    if sw_indices:
        X_sw_weighed = X_syn_te[sw_indices].copy()
        sw_recall_weighed = float(
            np.mean(audit_model.predict_proba(X_sw_weighed)[:, 1] >= float(decay_cfg["ml_alert_prob_threshold"]))
        )
        # Simulate staff NOT weighing: zero out short_weight_pct (col 4) and has_weight_check (col 5)
        X_sw_unweighed = X_sw_weighed.copy()
        X_sw_unweighed[:, AUDIT_FEATURE_NAMES.index("short_weight_pct")] = 0.0
        X_sw_unweighed[:, AUDIT_FEATURE_NAMES.index("has_weight_check")] = 0.0
        sw_recall_unweighed = float(
            np.mean(audit_model.predict_proba(X_sw_unweighed)[:, 1] >= float(decay_cfg["ml_alert_prob_threshold"]))
        )
    else:
        sw_recall_weighed = 0.0
        sw_recall_unweighed = 0.0

    # Channel-specific recall audit (verifying pemasok_rutin & online are no longer blind!)
    channel_recall = {}
    for ch in ["pasar_basah_subuh", "toko_grosir_kering", "pemasok_rutin", "online"]:
        idxs = [i for i, t in enumerate(tag_te) if t == f"markup_{ch}"]
        if idxs:
            probs = audit_model.predict_proba(X_syn_te[idxs])[:, 1]
            channel_recall[ch] = round(float(np.mean(probs >= float(decay_cfg["ml_alert_prob_threshold"]))), 4)

    # Fit final production model on full dataset
    if X_real is not None and y_real is not None:
        X_full = np.vstack([X_syn, X_real])
        y_full = np.concatenate([y_syn, y_real])
        w_full = np.concatenate([np.full(len(y_syn), w_syn), np.full(len(y_real), w_real)])
    else:
        X_full, y_full = X_syn, y_syn
        w_full = np.full(len(y_syn), w_syn)

    final_audit_model = WeightedDecayKNN(n_neighbors=int(decay_cfg["k_neighbors"]))
    final_audit_model.fit(X_full, y_full, sample_weight=w_full)

    audit_artifact = {
        "version": config["version"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_names": AUDIT_FEATURE_NAMES,
        "model": final_audit_model,
        "n_real_feedback": n_real,
        "synthetic_weight_used": w_syn,
        "data_maturity": "real_only" if w_syn == 0.0 else ("hybrid_real_and_synthetic" if n_real > 0 else "cold_start_synthetic"),
    }
    # Validation gate Model 1 sebelum menimpa file produksi
    gate = config.get("retraining_validation_gate", {})
    audit_valid = (
        precision >= float(gate.get("min_audit_precision", 0.80))
        and recall >= float(gate.get("min_audit_recall", 0.70))
    )
    if audit_valid:
        atomic_joblib_dump(audit_artifact, os.path.join(models_dir, "audit_knn_v2_2.joblib"))

    # =========================================================================
    # MODEL 2: PREDIKSI PORSI HARIAN (RandomForestRegressor)
    # =========================================================================
    if pos_daily_csv and os.path.exists(pos_daily_csv):
        df_pos = pd.read_csv(pos_daily_csv)
        demand_data_source = "live_pos_naichi"
    else:
        df_pos = generate_simulated_pos_daily(n_days=365, seed=42)
        demand_data_source = "simulated_cold_start_calibrated"

    X_dem = np.vstack(
        [
            extract_demand_features(
                day_of_week=int(r["day_of_week"]),
                is_weekend=bool(r["is_weekend"]),
                is_holiday=bool(r["is_holiday"]),
                is_ramadhan=bool(r["is_ramadhan"]),
                is_paceklik=bool(r["is_paceklik"]),
                hujan_intensity=int(r["hujan_intensity"]),
                rolling_avg_7=float(r["rolling_avg_7"]),
                rolling_avg_14=float(r["rolling_avg_14"]),
                promo_aktif=bool(r["promo_aktif"]),
            )
            for _, r in df_pos.iterrows()
        ]
    )
    y_dem = df_pos["total_porsi"].to_numpy(dtype=np.float64)

    # Chronological split (first 80% train, last 20% test — no future leakage)
    split_idx = int(len(df_pos) * 0.80)
    rf_eval = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1,  # Hemat RAM & CPU untuk 1 VPS entry-level
    )
    rf_eval.fit(X_dem[:split_idx], y_dem[:split_idx])
    dem_pred = rf_eval.predict(X_dem[split_idx:])
    dem_mae = float(mean_absolute_error(y_dem[split_idx:], dem_pred))
    dem_rmse = float(np.sqrt(mean_squared_error(y_dem[split_idx:], dem_pred)))
    dem_r2 = float(r2_score(y_dem[split_idx:], dem_pred))

    rf_final = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1,
    )
    rf_final.fit(X_dem, y_dem)

    demand_artifact = {
        "version": config["version"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_names": DEMAND_FEATURE_NAMES,
        "model": rf_final,
        "data_source": demand_data_source,
        "n_days_trained": len(df_pos),
    }
    # Validation gate Model 2 sebelum menimpa file produksi
    demand_valid = (
        dem_mae <= float(gate.get("max_demand_mae_porsi", 45.0))
        and dem_r2 >= float(gate.get("min_demand_r2", 0.40))
    )
    if demand_valid:
        atomic_joblib_dump(demand_artifact, os.path.join(models_dir, "demand_rf_v2_2.joblib"))

    report = {
        "version": config["version"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "audit_model": {
            "data_maturity": audit_artifact["data_maturity"],
            "n_synthetic_samples": int(len(y_syn)),
            "n_real_feedback_samples": int(n_real),
            "synthetic_weight_used": w_syn,
            "holdout_precision": round(precision, 4),
            "holdout_recall": round(recall, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "channel_markup_recall": channel_recall,
            "short_weight_recall_when_weighed": round(sw_recall_weighed, 4),
            "short_weight_recall_when_NOT_weighed_blindspot": round(sw_recall_unweighed, 4),
        },
        "demand_model": {
            "data_source": demand_data_source,
            "n_days_total": int(len(df_pos)),
            "chronological_holdout_mae_porsi": round(dem_mae, 2),
            "chronological_holdout_rmse_porsi": round(dem_rmse, 2),
            "chronological_holdout_r2": round(dem_r2, 4),
        },
        "honest_disclaimer": (
            "Metrik di atas berasal dari data cold-start/simulasi terkalibrasi selama data transaksi POS "
            "dan feedback berlabel Om Ari/Cika belum terkumpul. Akurasi produksi nyata hanya dapat diukur "
            "setelah 2-3 bulan operasional live dan retraining menggunakan CSV asli dari backend Laravel."
        ),
    }

    report["validation_gate"] = {
        "audit_model_passed": bool(audit_valid),
        "demand_model_passed": bool(demand_valid),
        "all_passed": bool(audit_valid and demand_valid),
    }
    atomic_write_json(os.path.join(models_dir, "training_report.json"), report)
    if not (audit_valid and demand_valid):
        raise RuntimeError(
            f"Retraining GAGAL validation gate (audit_valid={audit_valid}, demand_valid={demand_valid}). "
            "Model produksi sebelumnya tetap dipertahankan."
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Naichi Cafe AI Models v2.2.0")
    parser.add_argument("--feedback-csv", type=str, default=None, help="Path ke CSV label WAJAR/JANGGAL dari Admin")
    parser.add_argument("--pos-daily-csv", type=str, default=None, help="Path ke CSV porsi harian asli dari POS Laravel")
    args = parser.parse_args()

    rep = train_all(feedback_csv=args.feedback_csv, pos_daily_csv=args.pos_daily_csv)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
