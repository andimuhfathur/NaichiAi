"""
Naichi Cafe Production AI Inference Engine (v2.2.0 Final)
- Atomic file write untuk price_baseline.json (anti-korup)
- Validasi satuan universal (kg, liter, pcs)
- Anti-404 untuk bahan baru: tidak membuat master bahan otomatis tanpa validasi Admin
- Feedback tidak langsung mengubah model produksi (.joblib) tanpa validasi retraining
"""
from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime
from typing import Any, Dict, List

import joblib

from ml_core import (
    compute_synthetic_weight,
    extract_audit_features,
    extract_demand_features,
    update_baseline_rolling,
)
from schemas import (
    AdminFeedbackRequest,
    AdminFeedbackResponse,
    AuditProcurementRequest,
    AuditProcurementResponse,
    BaselineRegisterRequest,
    DemandForecastRequest,
    DemandForecastResponse,
    RekomendasiBahanItem,
    RekomendasiBelanjaRequest,
    RekomendasiBelanjaResponse,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ALERT_RANK = {"NORMAL": 0, "INFO_LOG": 1, "WASPADA": 2, "KRITIS": 3}


def _escalate(current: str, target: str) -> str:
    return target if ALERT_RANK[target] > ALERT_RANK[current] else current


def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    """Menulis file JSON secara atomik (tulis ke file sementara lalu os.replace)."""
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


class NaichiAIEngine:
    def __init__(self, base_dir: str = BASE_DIR):
        self.base_dir = base_dir
        self.config_path = os.path.join(base_dir, "model_config.json")
        self.baseline_path = os.path.join(base_dir, "price_baseline.json")
        self.feedback_csv_path = os.path.join(base_dir, "data", "feedback_admin.csv")
        os.makedirs(os.path.dirname(self.feedback_csv_path), exist_ok=True)

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)
        with open(self.baseline_path, "r", encoding="utf-8") as f:
            self.baseline: Dict[str, Any] = json.load(f)

        audit_bundle = joblib.load(os.path.join(base_dir, "models", "audit_knn_v2_2.joblib"))
        demand_bundle = joblib.load(os.path.join(base_dir, "models", "demand_rf_v2_2.joblib"))

        self.version: str = self.config["version"]
        self.audit_model = audit_bundle["model"]
        self.audit_meta = {k: v for k, v in audit_bundle.items() if k != "model"}
        self.demand_model = demand_bundle["model"]
        self.demand_meta = {k: v for k, v in demand_bundle.items() if k != "model"}

    def _save_baseline(self) -> None:
        atomic_write_json(self.baseline_path, self.baseline)

    # =========================================================================
    # MODEL 1: AUDIT PENGADAAN BAHAN BAKU
    # =========================================================================
    def audit_procurement(self, req: AuditProcurementRequest) -> AuditProcurementResponse:
        items = self.baseline["items"]

        # Anti-404: Jika kode_bahan belum terdaftar di baseline, JANGAN error & JANGAN buat master otomatis.
        if req.kode_bahan not in items:
            return AuditProcurementResponse(
                version=self.version,
                kode_bahan=req.kode_bahan,
                satuan=req.satuan,
                jalur_belanja=req.jalur_belanja,
                status_peringatan="INFO_LOG",
                kirim_notif_admin=False,
                aksi_disarankan="VALIDASI_BAHAN_BARU_ADMIN",
                flags=["BAHAN_BARU_PERLU_VALIDASI_MASTER"],
                harga_patokan_median_rp=0.0,
                kenaikan_harga_pct=0.0,
                total_selisih_rp=0.0,
                selisih_timbangan_pct=0.0,
                estimasi_rugi_timbangan_rp=0.0,
                ml_anomaly_probability=0.0,
                saran_substitusi_menu=[],
                alasan_ringkas=(
                    f"Bahan '{req.kode_bahan}' belum ada di baseline AI. Tidak dibuat otomatis; "
                    "Admin perlu memvalidasi di master Inventory lalu daftarkan lewat /api/ai/baseline/register."
                ),
                sumber_patokan="belum_terdaftar",
                n_samples_patokan=0,
            )

        item = items[req.kode_bahan]
        expected_unit = item["satuan"]
        if req.satuan != expected_unit:
            raise ValueError(
                f"Satuan tidak cocok untuk '{req.kode_bahan}': dikirim '{req.satuan}', "
                f"seharusnya '{expected_unit}' (pastikan normalisasi Laravel ke kg/liter/pcs)."
            )

        median_rp = float(item["median_rp"])
        ch_cfg = self.config["procurement_channels"][req.jalur_belanja]
        mat_cfg = self.config["materiality_threshold_rp"]
        sw_cfg = self.config["short_weight"]

        vec, m = extract_audit_features(
            harga_klaim=req.harga_satuan_klaim,
            median_rp=median_rp,
            qty_klaim=req.qty_klaim,
            jam_wita=req.jam_belanja_wita,
            jalur_belanja=req.jalur_belanja,
            config=self.config,
            qty_diterima_kg=req.qty_diterima_kg,
            pedagang_status=req.pedagang_status,
        )

        ml_prob = round(float(self.audit_model.predict_proba(vec)[0, 1]), 4)

        status = "NORMAL"
        kirim_notif = False
        aksi = "SETUJUI_NORMAL"
        flags: List[str] = []
        reasons: List[str] = []
        substitutes: List[str] = []

        # 1) Cek STOP-BUY Rule
        stop_buy_rules = self.config.get("stop_buy_rules", {})
        if req.kode_bahan in stop_buy_rules:
            sb = stop_buy_rules[req.kode_bahan]
            if req.harga_satuan_klaim >= float(sb["max_buy_price_rp"]):
                flags.append("STOP_BUY_HARGA_MELEWATI_BATAS")
                status = _escalate(status, "KRITIS")
                kirim_notif = True
                aksi = "STOP_BUY"
                substitutes = list(sb.get("substitutes", []))
                reasons.append(sb["message"])

        # 2) Cek Harga + Ambang Kerugian Rupiah Om Ari (+25% / +15% rutin & Rp50k / Rp100k)
        pct_thr = float(ch_cfg["price_increase_threshold_pct"])
        if m["price_diff_pct"] > pct_thr:
            selisih_rp = m["total_selisih_rp"]
            if selisih_rp >= float(mat_cfg["kritis_min"]):
                flags.append("MARKUP_HARGA_KRITIS")
                status = _escalate(status, "KRITIS")
                kirim_notif = True
                if aksi != "STOP_BUY":
                    aksi = "TAHAN_APPROVAL_CEK_OWNER"
                reasons.append(
                    f"Harga naik {m['price_diff_pct']:.1f}% (> {pct_thr:.0f}%) dengan total selisih Rp{selisih_rp:,.0f} (>= Rp100.000)."
                )
            elif selisih_rp >= float(mat_cfg["waspada_min"]):
                flags.append("MARKUP_HARGA_WASPADA")
                status = _escalate(status, "WASPADA")
                kirim_notif = True
                if aksi == "SETUJUI_NORMAL":
                    aksi = "CEK_ADMIN_SANTAI"
                reasons.append(
                    f"Harga naik {m['price_diff_pct']:.1f}% (> {pct_thr:.0f}%) dengan total selisih Rp{selisih_rp:,.0f} (Rp50.000-Rp99.999)."
                )
            else:
                flags.append("KENAIKAN_NON_MATERIAL_LOG_ONLY")
                status = _escalate(status, "INFO_LOG")
                reasons.append(
                    f"Harga naik {m['price_diff_pct']:.1f}% tetapi selisih hanya Rp{selisih_rp:,.0f} (< Rp50.000); dicatat di log tanpa notif."
                )

        # 3) Cek Jam Belanja sesuai Jalur
        if m["is_late"] == 1.0 and ch_cfg.get("late_flag"):
            flags.append(ch_cfg["late_flag"])
            status = _escalate(status, "INFO_LOG")
            reasons.append(ch_cfg["late_note"])

        # 4) Cek Timbang Ulang Dapur (qty_diterima_kg)
        if req.qty_diterima_kg is not None and m["short_weight_pct"] > float(sw_cfg["tolerance_pct"]):
            flags.append("TIMBANGAN_KURANG")
            kirim_notif = True
            rugi_t = m["estimasi_rugi_timbangan_rp"]
            if m["short_weight_pct"] >= float(sw_cfg["critical_pct"]) or rugi_t >= float(sw_cfg["critical_loss_rp"]):
                status = _escalate(status, "KRITIS")
            else:
                status = _escalate(status, "WASPADA")
            if aksi != "STOP_BUY":
                aksi = "EVALUASI_BLACKLIST_PEDAGANG"
            reasons.append(
                f"Berat diterima kurang {m['short_weight_pct']:.1f}% dari klaim (estimasi rugi Rp{rugi_t:,.0f}). Pertimbangkan blacklist pedagang."
            )
        elif req.qty_diterima_kg is None and item.get("wajib_timbang_ulang", False):
            flags.append("BELUM_TIMBANG_ULANG_DAPUR")

        # 5) Cek Status Blacklist / Prioritas Pedagang
        if req.pedagang_status == "blacklist":
            flags.append("PEDAGANG_BLACKLIST")
            kirim_notif = True
            status = _escalate(status, "KRITIS" if len(flags) > 1 else "WASPADA")
            if aksi == "SETUJUI_NORMAL":
                aksi = "PERINGATAN_PEDAGANG_BLACKLIST"
            reasons.append("Transaksi berasal dari pedagang berstatus BLACKLIST; wajib verifikasi Owner/Cika.")
        elif req.pedagang_status == "prioritas":
            flags.append("PEDAGANG_PRIORITAS")

        # 6) Integrasi Sinyal ML (WeightedDecayKNN)
        ml_thr = float(self.config["knn_decay"]["ml_alert_prob_threshold"])
        if ml_prob >= ml_thr:
            flags.append("ML_KNN_ANOMALI_TERDETEKSI")
            if status == "NORMAL":
                status = "INFO_LOG"
                reasons.append(
                    f"Pola kombinasi transaksi dinilai tidak biasa oleh model KNN (skor {ml_prob:.2f}); dicatat di log audit."
                )

        if not reasons:
            reasons.append("Harga, jam belanja, dan profil jalur berada dalam batas wajar operasional Naichi Cafe.")

        return AuditProcurementResponse(
            version=self.version,
            kode_bahan=req.kode_bahan,
            satuan=req.satuan,
            jalur_belanja=req.jalur_belanja,
            status_peringatan=status,
            kirim_notif_admin=kirim_notif,
            aksi_disarankan=aksi,
            flags=flags,
            harga_patokan_median_rp=median_rp,
            kenaikan_harga_pct=m["price_diff_pct"],
            total_selisih_rp=m["total_selisih_rp"],
            selisih_timbangan_pct=m["short_weight_pct"],
            estimasi_rugi_timbangan_rp=m["estimasi_rugi_timbangan_rp"],
            ml_anomaly_probability=ml_prob,
            saran_substitusi_menu=substitutes,
            alasan_ringkas=" ".join(reasons),
            sumber_patokan=str(item.get("sumber", "unknown")),
            n_samples_patokan=int(item.get("n_samples", 0)),
        )

    # =========================================================================
    # MODEL 2: PREDIKSI PORSI HARIAN (DYNAMIC CAPACITY & PACEKLIK)
    # =========================================================================
    def forecast_demand(self, req: DemandForecastRequest) -> DemandForecastResponse:
        vec = extract_demand_features(
            day_of_week=req.day_of_week,
            is_weekend=req.is_weekend,
            is_holiday=req.is_holiday,
            is_ramadhan=req.is_ramadhan,
            is_paceklik=req.is_paceklik,
            hujan_intensity=req.hujan_intensity,
            rolling_avg_7=req.rolling_avg_7,
            rolling_avg_14=req.rolling_avg_14,
            promo_aktif=req.promo_aktif,
        ).reshape(1, -1)

        raw_pred = max(1, int(round(float(self.demand_model.predict(vec)[0]))))
        kap = int(req.kapasitas_maks)

        if raw_pred > kap:
            final_pred = kap
            waitlist = raw_pred - kap
            status_kap = "PENUH_AKTIFKAN_WAITING_LIST"
            catatan = (
                f"Permintaan mentah ({raw_pred} porsi) melebihi kapasitas maksimal ({kap}). "
                f"Kunci reservasi pada {kap} dan aktifkan antrean Waiting List (~{waitlist} orang)."
            )
        else:
            final_pred = raw_pred
            waitlist = 0
            status_kap = "AMAN"
            if req.is_paceklik:
                catatan = (
                    f"Mode Paceklik aktif: prediksi porsi disesuaikan ke {final_pred} porsi untuk mencegah overstock bahan segar."
                )
            else:
                catatan = f"Prediksi kebutuhan normal {final_pred} porsi (masih di bawah kapasitas {kap})."

        return DemandForecastResponse(
            version=self.version,
            prediksi_porsi_mentah=raw_pred,
            prediksi_porsi_final=final_pred,
            kapasitas_maks=kap,
            status_kapasitas=status_kap,
            estimasi_waiting_list=waitlist,
            mode_paceklik_aktif=req.is_paceklik,
            catatan_operasional=catatan,
        )

    # =========================================================================
    # JEMBATAN REKOMENDASI BELANJA BESOK + TEMPLATE WA
    # =========================================================================
    def recommend_shopping(self, req: RekomendasiBelanjaRequest) -> RekomendasiBelanjaResponse:
        rekomendasi: List[RekomendasiBahanItem] = []
        wa_lines: List[str] = []

        for b in req.daftar_bahan:
            kebutuhan = round(
                req.prediksi_porsi_besok * b.pemakaian_rata2_per_porsi * (1.0 + b.waste_buffer_pct / 100.0),
                2,
            )
            if b.stop_buy_aktif:
                rekomendasi.append(
                    RekomendasiBahanItem(
                        kode_bahan=b.kode_bahan,
                        nama_tampil=b.nama_tampil,
                        satuan=b.satuan,
                        kebutuhan_estimasi=kebutuhan,
                        stok_saat_ini=b.stok_saat_ini,
                        qty_rekomendasi_beli=0.0,
                        perlu_beli=False,
                        status_stok="STOP_BUY_AKTIF",
                    )
                )
                continue

            target_stok = max(kebutuhan, b.reorder_point)
            kurang = round(max(0.0, target_stok - b.stok_saat_ini), 2)

            if b.stok_saat_ini < b.reorder_point and kurang > 0:
                status_stok = "DI_BAWAH_REORDER_POINT"
                perlu_beli = True
            elif kurang > 0:
                status_stok = "KURANG_UNTUK_BESOK"
                perlu_beli = True
            else:
                status_stok = "AMAN"
                perlu_beli = False

            rekomendasi.append(
                RekomendasiBahanItem(
                    kode_bahan=b.kode_bahan,
                    nama_tampil=b.nama_tampil,
                    satuan=b.satuan,
                    kebutuhan_estimasi=kebutuhan,
                    stok_saat_ini=b.stok_saat_ini,
                    qty_rekomendasi_beli=kurang,
                    perlu_beli=perlu_beli,
                    status_stok=status_stok,
                )
            )
            if perlu_beli:
                wa_lines.append(f"- {b.nama_tampil}: {kurang:g} {b.satuan} (sisa {b.stok_saat_ini:g} {b.satuan})")

        if wa_lines:
            template_wa = (
                f"Halo, tolong belanja stok besok (prediksi {req.prediksi_porsi_besok} porsi):\n"
                + "\n".join(wa_lines)
                + "\nTerima kasih."
            )
        else:
            template_wa = f"Stok bahan utama masih aman untuk estimasi {req.prediksi_porsi_besok} porsi besok."

        return RekomendasiBelanjaResponse(
            version=self.version,
            prediksi_porsi_besok=req.prediksi_porsi_besok,
            total_item_perlu_dibeli=len(wa_lines),
            rekomendasi=rekomendasi,
            template_pesan_wa=template_wa,
        )

    # =========================================================================
    # FEEDBACK LOGGER (TIDAK MENGUBAH MODEL PRODUKSI LANGSUNG)
    # =========================================================================
    def record_admin_feedback(self, req: AdminFeedbackRequest) -> AdminFeedbackResponse:
        file_exists = os.path.exists(self.feedback_csv_path)
        fieldnames = [
            "timestamp",
            "kode_bahan",
            "satuan",
            "jalur_belanja",
            "harga_satuan_klaim",
            "qty_klaim",
            "jam_belanja_wita",
            "qty_diterima_kg",
            "pedagang_status",
            "label_admin",
            "catatan_admin",
        ]
        with open(self.feedback_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "kode_bahan": req.kode_bahan,
                    "satuan": req.satuan,
                    "jalur_belanja": req.jalur_belanja,
                    "harga_satuan_klaim": req.harga_satuan_klaim,
                    "qty_klaim": req.qty_klaim,
                    "jam_belanja_wita": req.jam_belanja_wita,
                    "qty_diterima_kg": "" if req.qty_diterima_kg is None else req.qty_diterima_kg,
                    "pedagang_status": req.pedagang_status,
                    "label_admin": req.label_admin,
                    "catatan_admin": req.catatan_admin or "",
                }
            )

        with open(self.feedback_csv_path, "r", encoding="utf-8") as f:
            total_real = max(0, sum(1 for _ in f) - 1)

        decay_cfg = self.config["knn_decay"]
        next_w_syn = compute_synthetic_weight(
            n_real_feedback=total_real,
            initial_weight=decay_cfg["initial_synthetic_weight"],
            target_real_samples=decay_cfg["decay_target_real_samples"],
        )

        return AdminFeedbackResponse(
            saved=True,
            total_feedback_riil=total_real,
            bobot_dummy_saat_ini=next_w_syn,
            model_produksi_diubah=False,
            pesan=(
                f"Feedback '{req.label_admin}' tersimpan untuk retraining bulanan tervalidasi. "
                f"Model produksi tidak diubah langsung. Total label asli: {total_real} (bobot dummy berikutnya: {next_w_syn:.3f})."
            ),
        )

    # =========================================================================
    # BASELINE MANAGEMENT (ATOMIC WRITE & VALIDATED REGISTRATION)
    # =========================================================================
    def refresh_price_baseline(self, kode_bahan: str, satuan: str, harga_disetujui_rp: float) -> Dict[str, Any]:
        items = self.baseline["items"]
        if kode_bahan not in items:
            raise KeyError(f"Bahan '{kode_bahan}' belum terdaftar di price_baseline.json.")
        if items[kode_bahan]["satuan"] != satuan:
            raise ValueError(
                f"Satuan tidak cocok untuk '{kode_bahan}': dikirim '{satuan}', seharusnya '{items[kode_bahan]['satuan']}'."
            )
        window = int(self.config["demand_forecast"]["rolling_baseline_window"])
        updated_item = update_baseline_rolling(self.baseline, kode_bahan, harga_disetujui_rp, window_size=window)
        self._save_baseline()
        return updated_item

    def register_validated_item(self, req: BaselineRegisterRequest) -> Dict[str, Any]:
        """Mendaftarkan bahan baru ke price_baseline.json HANYA setelah validasi master Inventory Laravel."""
        items = self.baseline.setdefault("items", {})
        if req.kode_bahan in items:
            raise ValueError(f"Bahan '{req.kode_bahan}' sudah terdaftar pada price_baseline.json. Gunakan endpoint baseline/update untuk memperbarui harga.")
        p = round(float(req.harga_awal_rp), 2)
        items[req.kode_bahan] = {
            "nama_tampil": req.nama_tampil,
            "jalur_default": req.jalur_default,
            "satuan": req.satuan,
            "median_rp": p,
            "min_wajar_rp": round(p * 0.85, 2),
            "max_wajar_rp": round(p * 1.15, 2),
            "wajib_timbang_ulang": req.wajib_timbang_ulang,
            "n_samples": 1,
            "sumber": "tervalidasi_master_inventory_laravel",
            "history_prices": [p],
        }
        self.baseline.setdefault("metadata", {})["last_updated"] = datetime.now().strftime("%Y-%m-%d")
        self._save_baseline()
        return items[req.kode_bahan]
