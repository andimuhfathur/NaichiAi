# Paket Integrasi AI Naichi Cafe & Resto (v2.2.0)

Layanan Python FastAPI mandiri yang berjalan pada port internal (`127.0.0.1:8001`) di **1 server VPS paket awal** bersama aplikasi web Laravel/Next.js. Seluruh data AI **dipisahkan sepenuhnya** dari tabel `payments` dan `session_settlements` milik Laravel.

---

> Dokumen implementasi utama, kebijakan final, migrasi, route Laravel, dan panduan Core API QRIS berada di `../README_IMPLEMENTASI_3_TAHAP.md` serta `../README_MIDTRANS_CORE_QRIS.md`.

## 1. Struktur File
* `main.py` — Aplikasi FastAPI (5 endpoint internal + `/health` + proteksi header `X-Internal-API-Key`).
* `naichi_inference.py` — Mesin inferensi Model 1 (Audit Pengadaan 4 Jalur), Model 2 (Prediksi Porsi Harian), jembatan Rekomendasi Belanja, dan pencatatan feedback Admin.
* `schemas.py` — Kontrak Pydantic v2 ketat (`extra="forbid"`, typo field langsung ditolak HTTP 422).
* `ml_core.py` — Ekstraktor fitur bersama (parity `0.00e+00`), `WeightedDecayKNN` (*Sample Weight Decay*), dan pembaruan patokan harga *rolling* 30 transaksi.
* `train_ai.py` — Skrip pelatihan & *scheduled retraining* bulanan dari CSV live Laravel.
* `model_config.json` — Seluruh aturan bisnis yang bisa diubah tanpa mengedit kode (4 jalur, jam batas, +25%/+15%, Rp50rb/Rp100rb, `STOP-BUY`, toleransi timbang ulang 10%).
* `price_baseline.json` — Patokan harga Pasar Wonomulyo & pemasok rutin (sudah dikoreksi dari wawancara Uti: `ayam_potong` di `pemasok_rutin`, `cumi` Rp20.000/kg, `alpukat` Rp20.000/kg + `STOP-BUY` Rp35.000/kg, `jeruk` Rp12.000/kg).
* `models/` — Artefak model siap pakai (`audit_knn_v2_2.joblib`, `demand_rf_v2_2.joblib`, `training_report.json`).
* `test_ai_v2_2.py` — 19 pengujian otomatis kontrak bisnis dan model.

---

## 2. Instalasi & Menjalankan di 1 Server VPS (Hemat RAM)
> **Catatan VPS:** Gunakan minimal **RAM 2 GB + Swap 2 GB** dan jalankan Uvicorn dengan `--workers 1` agar stabil berdampingan dengan Next.js & Laravel.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Verifikasi seluruh 19 uji kontrak
python test_ai_v2_2.py

# Jalankan di localhost internal (hanya bisa dipanggil Laravel)
export NAICHI_AI_API_KEY="ganti-dengan-token-rahasia-internal"
uvicorn main:app --host 127.0.0.1 --port 8001 --workers 1
```

---

## 3. Kontrak Endpoint untuk Laravel (Fathur)

Header `X-Internal-API-Key: <token>` wajib pada seluruh endpoint internal selain `/health`. Jika `NAICHI_AI_API_KEY` belum diisi, service menolak request endpoint internal dengan HTTP 503. Gunakan token yang sama pada `.env` Laravel dan `.env` FastAPI.

### A. `POST /api/ai/audit-procurement`
Dipanggil saat Sub-Admin menyimpan draf belanja atau saat Om Ari/Cika melakukan verifikasi penerimaan barang.

**Request JSON:**
```json
{
  "kode_bahan": "udang",
  "jalur_belanja": "pasar_basah_subuh",
  "harga_satuan_klaim": 55000,
  "qty_klaim": 3.0,
  "jam_belanja_wita": 6.25,
  "qty_diterima_kg": 2.5,
  "kode_pedagang": "LAPAK_UDANG_B",
  "pedagang_status": "normal"
}
```
*Nilai valid `jalur_belanja`:* `"pasar_basah_subuh"`, `"toko_grosir_kering"`, `"pemasok_rutin"`, `"online"`.
*Nilai valid `pedagang_status`:* `"prioritas"`, `"normal"`, `"blacklist"`.

**Aturan Notifikasi (`status_peringatan` & `kirim_notif_admin`):**
* `NORMAL` (`kirim_notif_admin: false`): Harga wajar.
* `INFO_LOG` (`kirim_notif_admin: false`): Kenaikan >25% tetapi selisih rupiah `< Rp50.000` (anti *alert fatigue*).
* `WASPADA` (`kirim_notif_admin: true`): Kenaikan >25% (atau >15% pemasok rutin) **DAN** selisih `Rp50.000 – Rp99.999`, atau pedagang *blacklist*, atau timbangan kurang 10%–14.9%.
* `KRITIS` (`kirim_notif_admin: true`): Selisih `>= Rp100.000`, atau `STOP-BUY` (misal alpukat `>= Rp35.000/kg`), atau timbangan kurang `>= 15%` / rugi `>= Rp50.000`.

### B. `POST /api/ai/demand-forecast`
Dipanggil setiap malam untuk memprediksi porsi besok. `kapasitas_maks` dikirim dinamis dari pengaturan Admin Laravel (default `500`).

```json
{
  "day_of_week": 5,
  "is_weekend": true,
  "is_holiday": false,
  "is_ramadhan": true,
  "is_paceklik": false,
  "hujan_intensity": 0,
  "rolling_avg_7": 450,
  "rolling_avg_14": 430,
  "promo_aktif": true,
  "kapasitas_maks": 500
}
```

### C. `POST /api/ai/rekomendasi-belanja`
Jembatan dari hasil prediksi porsi besok + rata-rata pemakaian 14 hari dari database Laravel + sisa stok + `waste_buffer_pct` (5–10%) -> menghasilkan kuantitas beli dan `template_pesan_wa` siap kirim lewat tautan `https://wa.me/628...`.

### D. `POST /api/ai/feedback`
Dipanggil saat Om Ari/Cika menekan tombol 1-klik **`WAJAR`** atau **`JANGGAL`** pada kartu audit AI. Jika klik `WAJAR`, `price_baseline.json` otomatis diperbarui (*rolling* 30 transaksi).

### E. Scheduled Retraining Bulanan (Cron di VPS)
Ekspor CSV porsi harian POS asli dari Laravel (`pos_daily_live.csv`) lalu jalankan sekali sebulan:
```bash
python train_ai.py --feedback-csv data/feedback_admin.csv --pos-daily-csv data/pos_daily_live.csv
```
Begitu `feedback_admin.csv` mencapai **300 label asli**, bobot data dummy curang otomatis turun menjadi **`0.0`** (hilang total dari model KNN).
