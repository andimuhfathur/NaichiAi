"""
Strict Pydantic v2 Request/Response Schemas for Naichi Cafe AI Service (v2.2.0 Final).
Uses extra="forbid" so payload mismatches from Laravel fail loudly (HTTP 422).
"""
from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

JalurBelanja = Literal[
    "pasar_basah_subuh",
    "toko_grosir_kering",
    "pemasok_rutin",
    "online",
]
SatuanUniversal = Literal["kg", "liter", "pcs"]
PedagangStatus = Literal["prioritas", "normal", "blacklist"]
AlertLevel = Literal["NORMAL", "INFO_LOG", "WASPADA", "KRITIS"]
FeedbackLabel = Literal["WAJAR", "JANGGAL"]


class AuditProcurementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kode_bahan: str = Field(..., min_length=1, description="Kode bahan dari master Inventory Laravel")
    satuan: SatuanUniversal = Field(..., description="Satuan universal setelah normalisasi Laravel: kg, liter, atau pcs")
    jalur_belanja: JalurBelanja = Field(..., description="4 jalur pengadaan resmi v2.2.0")
    harga_satuan_klaim: float = Field(..., ge=0.0, description="Harga per satuan universal (Rp/kg, Rp/liter, atau Rp/pcs)")
    qty_klaim: float = Field(..., gt=0, description="Kuantitas dalam satuan universal")
    jam_belanja_wita: float = Field(..., ge=0.0, le=24.0, description="Jam belanja format desimal WITA (misal 6.5 untuk 06:30 WITA)")
    qty_diterima_kg: Optional[float] = Field(default=None, ge=0.0, description="Opsional: hasil timbang ulang dapur (kg)")
    kode_pedagang: Optional[str] = Field(default=None, description="Opsional: kode internal lapak/pemasok")
    pedagang_status: PedagangStatus = Field(default="normal", description="Status pedagang dari tabel histori Laravel")


class AuditProcurementResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    kode_bahan: str
    satuan: SatuanUniversal
    jalur_belanja: JalurBelanja
    status_peringatan: AlertLevel
    kirim_notif_admin: bool
    aksi_disarankan: str
    flags: List[str]
    harga_patokan_median_rp: float
    kenaikan_harga_pct: float
    total_selisih_rp: float
    selisih_timbangan_pct: float
    estimasi_rugi_timbangan_rp: float
    ml_anomaly_probability: float
    saran_substitusi_menu: List[str]
    alasan_ringkas: str
    sumber_patokan: str
    n_samples_patokan: int


class DemandForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    day_of_week: int = Field(..., ge=0, le=6, description="0=Senin .. 6=Minggu")
    is_weekend: bool
    is_holiday: bool = False
    is_ramadhan: bool = False
    is_paceklik: bool = False
    hujan_intensity: int = Field(default=0, ge=0, le=2, description="0=cerah, 1=gerimis, 2=hujan deras")
    rolling_avg_7: float = Field(..., ge=0.0, description="Rata-rata total porsi terjual 7 hari terakhir dari POS")
    rolling_avg_14: float = Field(..., ge=0.0, description="Rata-rata total porsi terjual 14 hari terakhir dari POS")
    promo_aktif: bool = False
    kapasitas_maks: int = Field(default=500, ge=50, le=2000, description="Diatur dinamis dari panel Pengaturan AI Laravel")


class DemandForecastResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    prediksi_porsi_mentah: int
    prediksi_porsi_final: int
    kapasitas_maks: int
    status_kapasitas: Literal["AMAN", "PENUH_AKTIFKAN_WAITING_LIST"]
    estimasi_waiting_list: int
    mode_paceklik_aktif: bool
    catatan_operasional: str


class BahanStokInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kode_bahan: str = Field(..., min_length=1)
    nama_tampil: str = Field(..., min_length=1)
    satuan: SatuanUniversal
    pemakaian_rata2_per_porsi: float = Field(..., ge=0.0, description="Pemakaian rata-rata per porsi (satuan universal) dari histori POS 14 hari")
    stok_saat_ini: float = Field(..., ge=0.0)
    reorder_point: float = Field(..., ge=0.0)
    waste_buffer_pct: float = Field(default=7.5, ge=0.0, le=20.0, description="Konfigurasi cadangan susut 5-10% dari Laravel")
    stop_buy_aktif: bool = False


class RekomendasiBelanjaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediksi_porsi_besok: int = Field(..., ge=1)
    daftar_bahan: List[BahanStokInput] = Field(..., min_length=1)


class RekomendasiBahanItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kode_bahan: str
    nama_tampil: str
    satuan: SatuanUniversal
    kebutuhan_estimasi: float
    stok_saat_ini: float
    qty_rekomendasi_beli: float
    perlu_beli: bool
    status_stok: Literal["AMAN", "DI_BAWAH_REORDER_POINT", "KURANG_UNTUK_BESOK", "STOP_BUY_AKTIF"]


class RekomendasiBelanjaResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    prediksi_porsi_besok: int
    total_item_perlu_dibeli: int
    rekomendasi: List[RekomendasiBahanItem]
    template_pesan_wa: str


class AdminFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kode_bahan: str
    satuan: SatuanUniversal
    jalur_belanja: JalurBelanja
    harga_satuan_klaim: float = Field(..., ge=0.0)
    qty_klaim: float = Field(..., gt=0)
    jam_belanja_wita: float = Field(..., ge=0.0, le=24.0)
    qty_diterima_kg: Optional[float] = Field(default=None, ge=0.0)
    pedagang_status: PedagangStatus = "normal"
    kode_pedagang: Optional[str] = None
    label_admin: FeedbackLabel = Field(..., description="Hasil evaluasi Owner / Kasir Cika: WAJAR atau JANGGAL")
    catatan_admin: Optional[str] = None


class AdminFeedbackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    saved: bool
    total_feedback_riil: int
    bobot_dummy_saat_ini: float
    model_produksi_diubah: bool
    pesan: str


class BaselineUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kode_bahan: str = Field(..., min_length=1)
    satuan: SatuanUniversal
    harga_disetujui_rp: float = Field(..., gt=0)


class BaselineRegisterRequest(BaseModel):
    """Dipanggil Laravel HANYA setelah Admin memvalidasi bahan baru di master Inventory."""
    model_config = ConfigDict(extra="forbid")

    kode_bahan: str = Field(..., min_length=1)
    nama_tampil: str = Field(..., min_length=1)
    jalur_default: JalurBelanja
    satuan: SatuanUniversal
    harga_awal_rp: float = Field(..., gt=0)
    wajib_timbang_ulang: bool = False
