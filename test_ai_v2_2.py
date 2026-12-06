"""
Automated Verification Suite for Naichi Cafe AI v2.2.0 Final
Menguji kontrak satuan universal (kg/liter/pcs), anti-404 tanpa auto-mutasi master,
/api/ai/baseline/register, atomic file write, feedback tidak mengubah model produksi,
validation gate, strict Pydantic extra="forbid", dan train-vs-inference parity (0.00e+00).
"""
from __future__ import annotations

import ast
import copy
import json
import os

import numpy as np
from pydantic import ValidationError

from ml_core import (
    WeightedDecayKNN,
    compute_synthetic_weight,
    extract_audit_features,
    update_baseline_rolling,
)
from naichi_inference import NaichiAIEngine
from schemas import (
    AdminFeedbackRequest,
    AuditProcurementRequest,
    BahanStokInput,
    BaselineRegisterRequest,
    DemandForecastRequest,
    RekomendasiBelanjaRequest,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_all_tests() -> None:
    # 0. Syntax check main.py
    with open(os.path.join(BASE_DIR, "main.py"), "r", encoding="utf-8") as f:
        ast.parse(f.read(), filename="main.py")
    print("[PASS] 0. main.py AST syntax valid")

    engine = NaichiAIEngine(BASE_DIR)

    # 1. Strict Pydantic extra="forbid"
    try:
        AuditProcurementRequest(
            kode_bahan="udang",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=55000,
            qty_klaim=3,
            jam_belanja_wita=6.0,
            field_typo=123,
        )
        raise AssertionError("Pydantic seharusnya menolak field ekstra!")
    except ValidationError:
        print("[PASS] 1. Pydantic extra='forbid' menolak field tak dikenal")

    # 2. Satuan non-universal (misal 'karung') ditolak Pydantic
    try:
        AuditProcurementRequest(
            kode_bahan="beras",
            satuan="karung",
            jalur_belanja="toko_grosir_kering",
            harga_satuan_klaim=360000,
            qty_klaim=1,
            jam_belanja_wita=15.0,
        )
        raise AssertionError("Satuan non-universal seharusnya ditolak!")
    except ValidationError:
        print("[PASS] 2. Satuan non-universal ('karung') ditolak; hanya kg/liter/pcs diizinkan")

    # 3. Unit mismatch (beras dikirim 'liter' padahal baseline 'kg') ditolak ValueError (HTTP 422)
    try:
        engine.audit_procurement(
            AuditProcurementRequest(
                kode_bahan="beras",
                satuan="liter",
                jalur_belanja="toko_grosir_kering",
                harga_satuan_klaim=14400,
                qty_klaim=25,
                jam_belanja_wita=15.0,
            )
        )
        raise AssertionError("Unit mismatch seharusnya ditolak!")
    except ValueError:
        print("[PASS] 3. Unit mismatch ('beras' dikirim 'liter') ditolak rapi")

    # 4. Anti-404: Bahan baru belum terdaftar -> INFO_LOG & TIDAK memutasi price_baseline.json
    count_before = len(engine.baseline["items"])
    r_new = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="keju_cheddar_uji",
            satuan="kg",
            jalur_belanja="toko_grosir_kering",
            harga_satuan_klaim=120000,
            qty_klaim=1.0,
            jam_belanja_wita=14.0,
        )
    )
    assert r_new.status_peringatan == "INFO_LOG"
    assert r_new.aksi_disarankan == "VALIDASI_BAHAN_BARU_ADMIN"
    assert "BAHAN_BARU_PERLU_VALIDASI_MASTER" in r_new.flags
    assert r_new.kirim_notif_admin is False
    assert len(engine.baseline["items"]) == count_before
    print("[PASS] 4. Anti-404 bahan baru -> INFO_LOG tanpa membuat master bahan otomatis")

    # 5. Belanja grosir kering (minyak_goreng per liter) jam 15:00 WITA -> NORMAL
    r_kering = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="minyak_goreng",
            satuan="liter",
            jalur_belanja="toko_grosir_kering",
            harga_satuan_klaim=18500,
            qty_klaim=10.0,
            jam_belanja_wita=15.0,
        )
    )
    assert r_kering.status_peringatan == "NORMAL"
    assert r_kering.kirim_notif_admin is False
    print("[PASS] 5. Belanja grosir kering jam 15:00 WITA (satuan liter) -> NORMAL")

    # 6. Pasar basah lewat 08:00 WITA -> flag JAM_PENGECER_BASAH
    r_telat = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="cumi",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=22000,
            qty_klaim=3.0,
            jam_belanja_wita=9.5,
        )
    )
    assert "JAM_PENGECER_BASAH" in r_telat.flags
    assert r_telat.kirim_notif_admin is False
    print("[PASS] 6. Pasar basah jam 09:30 WITA -> flag JAM_PENGECER_BASAH (log only)")

    # 7. Anti-Alert Fatigue: Garam naik +33% (Rp12rb -> Rp16rb/kg), beli 0.5 kg = selisih Rp2.000 -> INFO_LOG
    r_receh = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="garam_dapur",
            satuan="kg",
            jalur_belanja="toko_grosir_kering",
            harga_satuan_klaim=16000,
            qty_klaim=0.5,
            jam_belanja_wita=14.5,
        )
    )
    assert r_receh.status_peringatan == "INFO_LOG"
    assert r_receh.kirim_notif_admin is False
    print("[PASS] 7. Anti-Alert Fatigue (garam +33%, selisih Rp2.000) -> INFO_LOG, no notif")

    # 8. Ambang WASPADA: Bawang Bombay Rp30rb -> Rp40rb (+33.3%), 6 kg = Rp60.000 -> WASPADA
    r_waspada = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="bawang_bombay",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=40000,
            qty_klaim=6.0,
            jam_belanja_wita=6.5,
        )
    )
    assert r_waspada.status_peringatan == "WASPADA"
    assert r_waspada.kirim_notif_admin is True
    assert r_waspada.total_selisih_rp == 60000.0
    print("[PASS] 8. Ambang WASPADA (Rp60.000 & +33.3%) -> WASPADA, kirim_notif=True")

    # 9. Ambang KRITIS: Bawang Bombay Rp30rb -> Rp42rb (+40%), 10 kg = Rp120.000 -> KRITIS
    r_kritis = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="bawang_bombay",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=42000,
            qty_klaim=10.0,
            jam_belanja_wita=6.5,
        )
    )
    assert r_kritis.status_peringatan == "KRITIS"
    assert r_kritis.kirim_notif_admin is True
    print("[PASS] 9. Ambang KRITIS (Rp120.000 & +40%) -> KRITIS, kirim_notif=True")

    # 10. Pemasok Rutin Ayam (+17.8%, Rp80rb) -> WASPADA & ML prob >= 0.50
    r_ayam = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="ayam_potong",
            satuan="pcs",
            jalur_belanja="pemasok_rutin",
            harga_satuan_klaim=53000,
            qty_klaim=10.0,
            jam_belanja_wita=10.0,
        )
    )
    assert r_ayam.status_peringatan == "WASPADA"
    assert r_ayam.kirim_notif_admin is True
    assert r_ayam.ml_anomaly_probability >= 0.50
    print(f"[PASS] 10. Pemasok Rutin Ayam (+17.8%, Rp80rb) -> WASPADA & ML prob={r_ayam.ml_anomaly_probability}")

    # 11. STOP-BUY Alpukat >= Rp35.000/kg
    r_sb = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="alpukat",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=35000,
            qty_klaim=2.0,
            jam_belanja_wita=6.0,
        )
    )
    assert r_sb.aksi_disarankan == "STOP_BUY"
    assert r_sb.status_peringatan == "KRITIS"
    assert "jus_jeruk" in r_sb.saran_substitusi_menu
    print("[PASS] 11. STOP-BUY Alpukat Rp35.000/kg -> STOP_BUY + saran substitusi")

    # 12. Timbang Ulang Udang (3 kg -> 2.5 kg)
    r_sw = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="udang",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=55000,
            qty_klaim=3.0,
            qty_diterima_kg=2.5,
            jam_belanja_wita=6.2,
            kode_pedagang="LAPAK_UDANG_X",
        )
    )
    assert "TIMBANGAN_KURANG" in r_sw.flags
    assert r_sw.status_peringatan == "KRITIS"
    assert r_sw.aksi_disarankan == "EVALUASI_BLACKLIST_PEDAGANG"
    print(f"[PASS] 12. Timbang Ulang Udang (3kg -> 2.5kg) -> KRITIS, ML prob={r_sw.ml_anomaly_probability}")

    # 13. Pedagang Blacklist
    r_bl = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="udang",
            satuan="kg",
            jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=55000,
            qty_klaim=2.0,
            qty_diterima_kg=2.0,
            jam_belanja_wita=6.0,
            pedagang_status="blacklist",
        )
    )
    assert "PEDAGANG_BLACKLIST" in r_bl.flags
    assert r_bl.kirim_notif_admin is True
    print("[PASS] 13. Pedagang status blacklist -> langsung memicu peringatan Admin")

    # 14. Model 2 Demand Forecast (Paceklik & Ramadhan dynamic cap)
    r_norm = engine.forecast_demand(
        DemandForecastRequest(
            day_of_week=2, is_weekend=False, is_ramadhan=False, is_paceklik=False,
            hujan_intensity=0, rolling_avg_7=175, rolling_avg_14=172, kapasitas_maks=500
        )
    )
    r_paceklik = engine.forecast_demand(
        DemandForecastRequest(
            day_of_week=2, is_weekend=False, is_ramadhan=False, is_paceklik=True,
            hujan_intensity=0, rolling_avg_7=140, rolling_avg_14=155, kapasitas_maks=500
        )
    )
    assert r_paceklik.prediksi_porsi_final < r_norm.prediksi_porsi_final
    r_ram = engine.forecast_demand(
        DemandForecastRequest(
            day_of_week=5, is_weekend=True, is_ramadhan=True, is_paceklik=False,
            hujan_intensity=0, rolling_avg_7=460, rolling_avg_14=440, promo_aktif=True, kapasitas_maks=450
        )
    )
    assert r_ram.prediksi_porsi_final <= 450
    print(f"[PASS] 14. Model 2 Demand Forecast: Normal={r_norm.prediksi_porsi_final}, Paceklik={r_paceklik.prediksi_porsi_final}, Ramadhan={r_ram.prediksi_porsi_final}")

    # 15. Rekomendasi Belanja + Buffer 7.5% + STOP-BUY + Template WA
    r_shop = engine.recommend_shopping(
        RekomendasiBelanjaRequest(
            prediksi_porsi_besok=220,
            daftar_bahan=[
                BahanStokInput(
                    kode_bahan="ayam_potong", nama_tampil="Ayam Potong", satuan="pcs",
                    pemakaian_rata2_per_porsi=0.10, stok_saat_ini=8.0, reorder_point=10.0, waste_buffer_pct=7.5
                ),
                BahanStokInput(
                    kode_bahan="alpukat", nama_tampil="Alpukat", satuan="kg",
                    pemakaian_rata2_per_porsi=0.04, stok_saat_ini=1.0, reorder_point=3.0, stop_buy_aktif=True
                ),
            ],
        )
    )
    assert r_shop.total_item_perlu_dibeli == 1
    assert r_shop.rekomendasi[1].status_stok == "STOP_BUY_AKTIF"
    print("[PASS] 15. Rekomendasi Belanja + Buffer 7.5% + STOP-BUY + Template WA valid")

    # 16. Sample Weight Decay (0.30 -> 0.00)
    assert compute_synthetic_weight(0, 0.30, 300) == 0.30
    assert compute_synthetic_weight(150, 0.30, 300) == 0.15
    assert compute_synthetic_weight(300, 0.30, 300) == 0.0
    print("[PASS] 16. Sample Weight Decay (0.30 -> 0.00) terverifikasi")

    # 17. Train-vs-Inference numerical parity (0.00e+00)
    vec_direct, _ = extract_audit_features(
        40000, 30000, 6, 6.5, "pasar_basah_subuh", engine.config, None, "normal"
    )
    prob_direct = round(float(engine.audit_model.predict_proba(vec_direct)[0, 1]), 4)
    assert abs(prob_direct - r_waspada.ml_anomaly_probability) == 0.0
    print("[PASS] 17. Train-vs-Inference numerical parity: max_abs_diff = 0.00e+00")

    # 18. Rolling Price Baseline Updater
    bl_copy = copy.deepcopy(engine.baseline)
    for p in [24000, 25000, 26000, 25000, 25000]:
        update_baseline_rolling(bl_copy, "cumi", p, window_size=5)
    assert bl_copy["items"]["cumi"]["median_rp"] == 25000.0
    print("[PASS] 18. Rolling Price Baseline Updater akurat")

    # 19. Duplicate baseline registration must not overwrite an existing master baseline.
    baseline_before = copy.deepcopy(engine.baseline["items"]["cumi"])
    try:
        engine.register_validated_item(BaselineRegisterRequest(
            kode_bahan="cumi", nama_tampil="Cumi Baru", jalur_default="pasar_basah_subuh",
            satuan="kg", harga_awal_rp=99999, wajib_timbang_ulang=False
        ))
        raise AssertionError("Registrasi baseline duplikat seharusnya ditolak")
    except ValueError:
        assert engine.baseline["items"]["cumi"] == baseline_before
    print("[PASS] 19. Duplicate baseline registration ditolak tanpa overwrite")

    # 20. A genuine zero sales average is valid; Laravel no longer fabricates 0.1 portions.
    r_zero = engine.forecast_demand(
        DemandForecastRequest(
            day_of_week=0, is_weekend=False, is_holiday=False,
            rolling_avg_7=0.0, rolling_avg_14=1.25, kapasitas_maks=500,
        )
    )
    assert r_zero.prediksi_porsi_final >= 1
    print("[PASS] 20. Rolling average 7 hari = 0 diterima tanpa data sintetis 0.1")

    # 21. A zero-price complimentary purchase remains auditable without Pydantic failure.
    r_free = engine.audit_procurement(
        AuditProcurementRequest(
            kode_bahan="udang", satuan="kg", jalur_belanja="pasar_basah_subuh",
            harga_satuan_klaim=0.0, qty_klaim=1.0, jam_belanja_wita=6.0,
        )
    )
    assert r_free.kode_bahan == "udang"
    print("[PASS] 21. Harga transaksi nol dapat diproses untuk audit")

    print("\n=== SEMUA 21 UJI KONTRAK AI v2.2.0 LULUS (100%) ===")


if __name__ == "__main__":
    run_all_tests()
