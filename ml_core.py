"""
Naichi Cafe AI Core Module (v2.2.0)
Shared feature engineering, WeightedDecayKNN, and rolling baseline updater
to guarantee 0.00e+00 train-vs-inference skew.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

CHANNEL_LIST = [
    "pasar_basah_subuh",
    "toko_grosir_kering",
    "pemasok_rutin",
    "online",
]
CHANNEL_TO_IDX = {ch: idx for idx, ch in enumerate(CHANNEL_LIST)}

PEDAGANG_STATUS_MAP = {
    "prioritas": -1.0,
    "normal": 0.0,
    "blacklist": 1.0,
}

AUDIT_FEATURE_NAMES = [
    "price_diff_pct",         # (harga_klaim - median) / median * 100
    "excess_over_ch_pct",     # kelebihan % di atas batas jalur (15% pemasok rutin / 25% lainnya)
    "log1p_loss_rp",          # sign-preserving log1p of total selisih Rp
    "loss_units_50k",         # total_selisih_rp / 50000 (clipped [-5, 10])
    "is_material_markup",     # 1.0 jika naik > batas jalur DAN selisih >= Rp50.000
    "hours_past_limit",       # jam lewat batas jalur (0.0 untuk jalur bebas jam)
    "is_late_for_channel",    # 1.0 jika jam belanja melewati batas jalur
    "short_weight_pct",       # (qty_klaim - qty_diterima)/qty_klaim*100, 0 jika tidak ditimbang
    "has_weight_check",       # 1.0 jika qty_diterima_kg diisi, else 0.0
    "pedagang_risk_code",     # -1 prioritas, 0 normal, 1 blacklist
    "ch_pasar_basah_subuh",
    "ch_toko_grosir_kering",
    "ch_pemasok_rutin",
    "ch_online",
]

DEMAND_FEATURE_NAMES = [
    "day_of_week",            # 0=Senin .. 6=Minggu
    "is_weekend",             # 1 jika Sabtu/Minggu
    "is_holiday",             # 1 jika tanggal merah / libur nasional
    "is_ramadhan",            # 1 jika bulan Ramadhan
    "is_paceklik",            # 1 jika musim paceklik petani Polman aktif
    "hujan_intensity",        # 0=cerah, 1=gerimis, 2=hujan deras
    "rolling_avg_7",          # rata-rata porsi 7 hari terakhir
    "rolling_avg_14",         # rata-rata porsi 14 hari terakhir
    "promo_aktif",            # 1 jika ada promo/event
]


def compute_synthetic_weight(
    n_real_feedback: int,
    initial_weight: float = 0.30,
    target_real_samples: int = 300,
) -> float:
    """
    Sample Weight Decay untuk data dummy curang (cold-start).
    - Saat n_real_feedback = 0  -> bobot = 0.30 (initial_weight)
    - Berkurang linear seiring bertambahnya data berlabel asli Om Ari/Cika
    - Saat n_real_feedback >= target_real_samples (300) -> bobot = 0.0 (hilang total)
    """
    if n_real_feedback <= 0:
        return float(initial_weight)
    if target_real_samples <= 0 or n_real_feedback >= target_real_samples:
        return 0.0
    ratio = 1.0 - (n_real_feedback / float(target_real_samples))
    return round(float(initial_weight * ratio), 6)


def extract_audit_features(
    harga_klaim: float,
    median_rp: float,
    qty_klaim: float,
    jam_wita: float,
    jalur_belanja: str,
    config: Dict[str, Any],
    qty_diterima_kg: Optional[float] = None,
    pedagang_status: str = "normal",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Shared deterministic feature extractor for Model 1 (Audit Pengadaan).
    Used identically in train_ai.py and naichi_inference.py.
    """
    if jalur_belanja not in CHANNEL_TO_IDX:
        raise ValueError(f"Jalur belanja tidak dikenal: {jalur_belanja}")
    if median_rp <= 0:
        raise ValueError("median_rp harus > 0")

    price_diff_pct = ((harga_klaim - median_rp) / median_rp) * 100.0
    total_selisih_rp = (harga_klaim - median_rp) * qty_klaim
    signed_log_loss = float(np.sign(total_selisih_rp) * np.log1p(abs(total_selisih_rp)))

    ch_cfg = config["procurement_channels"][jalur_belanja]
    ch_pct_thr = float(ch_cfg["price_increase_threshold_pct"])
    excess_over_ch_pct = max(0.0, price_diff_pct - ch_pct_thr)
    loss_units_50k = float(np.clip(total_selisih_rp / 50000.0, -5.0, 10.0))

    waspada_min = float(config["materiality_threshold_rp"]["waspada_min"])
    is_material_markup = 1.0 if (price_diff_pct > ch_pct_thr and total_selisih_rp >= waspada_min) else 0.0

    max_hour = ch_cfg.get("max_hour_wita")
    if max_hour is not None and jam_wita > float(max_hour):
        is_late = 1.0
        hours_past_limit = float(jam_wita - float(max_hour))
    else:
        is_late = 0.0
        hours_past_limit = 0.0

    has_weight_check = 1.0 if qty_diterima_kg is not None else 0.0
    if qty_diterima_kg is not None and qty_klaim > 0:
        short_weight_pct = max(0.0, ((qty_klaim - qty_diterima_kg) / qty_klaim) * 100.0)
        estimasi_rugi_timbangan_rp = max(0.0, (qty_klaim - qty_diterima_kg) * harga_klaim)
    else:
        short_weight_pct = 0.0
        estimasi_rugi_timbangan_rp = 0.0

    pedagang_code = PEDAGANG_STATUS_MAP.get(pedagang_status, 0.0)
    one_hot = [1.0 if ch == jalur_belanja else 0.0 for ch in CHANNEL_LIST]

    vec = np.array(
        [
            price_diff_pct,
            excess_over_ch_pct,
            signed_log_loss,
            loss_units_50k,
            is_material_markup,
            hours_past_limit,
            is_late,
            short_weight_pct,
            has_weight_check,
            pedagang_code,
            *one_hot,
        ],
        dtype=np.float64,
    )

    metrics = {
        "price_diff_pct": round(float(price_diff_pct), 2),
        "total_selisih_rp": round(float(total_selisih_rp), 2),
        "is_late": float(is_late),
        "short_weight_pct": round(float(short_weight_pct), 2),
        "estimasi_rugi_timbangan_rp": round(float(estimasi_rugi_timbangan_rp), 2),
    }
    return vec, metrics


def extract_demand_features(
    day_of_week: int,
    is_weekend: bool,
    is_holiday: bool,
    is_ramadhan: bool,
    is_paceklik: bool,
    hujan_intensity: int,
    rolling_avg_7: float,
    rolling_avg_14: float,
    promo_aktif: bool = False,
) -> np.ndarray:
    """Shared deterministic feature extractor for Model 2 (Demand Forecast)."""
    return np.array(
        [
            float(day_of_week),
            1.0 if is_weekend else 0.0,
            1.0 if is_holiday else 0.0,
            1.0 if is_ramadhan else 0.0,
            1.0 if is_paceklik else 0.0,
            float(hujan_intensity),
            float(rolling_avg_7),
            float(rolling_avg_14),
            1.0 if promo_aktif else 0.0,
        ],
        dtype=np.float64,
    )


class WeightedDecayKNN:
    """
    Distance- & Sample-Weighted K-Nearest Neighbors Classifier.
    Mendukung Sample Weight Decay nyata:
      P(anomali | x) = sum( (w_i / (d_i + eps)) * y_i ) / sum( w_i / (d_i + eps) )
    Jika sampel sintetis memiliki bobot 0.0, sampel tersebut otomatis dibuang saat fit().
    """

    def __init__(self, n_neighbors: int = 7, eps: float = 1e-4):
        self.n_neighbors = n_neighbors
        self.eps = eps
        self.scaler = StandardScaler()
        self.nn: Optional[NearestNeighbors] = None
        self.y_train_: Optional[np.ndarray] = None
        self.w_train_: Optional[np.ndarray] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "WeightedDecayKNN":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if sample_weight is None:
            w = np.ones(len(y), dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)

        # Drop zero-weight samples completely (true decay to 0.0)
        keep_mask = w > 0.0
        X_kept = X[keep_mask]
        y_kept = y[keep_mask]
        w_kept = w[keep_mask]

        if len(y_kept) == 0:
            raise ValueError("Tidak ada sampel latih dengan bobot > 0.")

        X_scaled = self.scaler.fit_transform(X_kept)
        k = min(self.n_neighbors, len(y_kept))
        self.nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        self.nn.fit(X_scaled)
        self.y_train_ = y_kept
        self.w_train_ = w_kept
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.nn is None or self.y_train_ is None or self.w_train_ is None:
            raise RuntimeError("Model belum dilatih.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        dists, idxs = self.nn.kneighbors(X_scaled)

        inv_d = 1.0 / (dists + self.eps)
        neigh_w = self.w_train_[idxs] * inv_d
        neigh_y = self.y_train_[idxs]

        p1 = np.sum(neigh_w * neigh_y, axis=1) / np.sum(neigh_w, axis=1)
        p1 = np.clip(p1, 0.0, 1.0)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(np.int64)


def update_baseline_rolling(
    baseline_data: Dict[str, Any],
    kode_bahan: str,
    harga_disetujui_rp: float,
    window_size: int = 30,
) -> Dict[str, Any]:
    """
    Memperbarui patokan harga (price_baseline.json) secara otomatis dari
    transaksi riil yang sudah disetujui Om Ari/Cika (rolling window 30 transaksi).
    """
    items = baseline_data.setdefault("items", {})
    if kode_bahan not in items:
        raise KeyError(f"Bahan '{kode_bahan}' belum terdaftar di price_baseline.json")

    item = items[kode_bahan]
    history: List[float] = list(item.get("history_prices", [item["median_rp"]]))
    history.append(float(harga_disetujui_rp))
    history = history[-window_size:]

    arr = np.array(history, dtype=np.float64)
    new_median = round(float(np.median(arr)), 2)
    q10 = round(float(np.percentile(arr, 10)), 2)
    q90 = round(float(np.percentile(arr, 90)), 2)

    item["history_prices"] = [round(float(x), 2) for x in history]
    item["median_rp"] = new_median
    item["min_wajar_rp"] = min(q10, round(new_median * 0.85, 2))
    item["max_wajar_rp"] = max(q90, round(new_median * 1.15, 2))
    item["n_samples"] = len(history)
    item["sumber"] = "rolling_transaksi_riil"
    baseline_data.setdefault("metadata", {})["last_updated"] = datetime.now().strftime("%Y-%m-%d")
    return item
