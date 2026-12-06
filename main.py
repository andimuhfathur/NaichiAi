"""
Naichi Cafe AI Microservice (FastAPI - v2.2.0 Final)
Dijalankan di port internal (127.0.0.1:8001) via systemd pada VPS Ubuntu 24.04 LTS.
TIDAK mengakses langsung tabel payments / session_settlements milik Laravel 13.

Cara jalan:
  uvicorn main:app --host 127.0.0.1 --port 8001 --workers 1
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException

from naichi_inference import NaichiAIEngine
from schemas import (
    AdminFeedbackRequest,
    AdminFeedbackResponse,
    AuditProcurementRequest,
    AuditProcurementResponse,
    BaselineRegisterRequest,
    BaselineUpdateRequest,
    DemandForecastRequest,
    DemandForecastResponse,
    RekomendasiBelanjaRequest,
    RekomendasiBelanjaResponse,
)

INTERNAL_API_KEY = os.getenv("NAICHI_AI_API_KEY", "")

app = FastAPI(
    title="Naichi Cafe AI Service",
    version="2.2.0",
    description="AI Audit Pengadaan 4 Jalur & Prediksi Porsi Harian (Satuan Universal kg/liter/pcs, Terpisah dari Payment Settlement Laravel).",
)

engine = NaichiAIEngine()


def verify_internal_key(x_internal_api_key: Optional[str] = Header(default=None)) -> None:
    """Jika env NAICHI_AI_API_KEY diset di VPS, wajib cocok dengan header dari Laravel."""
    if not INTERNAL_API_KEY:
        raise HTTPException(status_code=503, detail="NAICHI_AI_API_KEY is not configured")
    if x_internal_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid internal API key")


@app.get("/health")
def health_check():
    """Digunakan oleh submenu Pengaturan AI untuk menampilkan versi, waktu pembaruan, dan status layanan."""
    return {
        "status": "ok",
        "version": engine.version,
        "universal_units": engine.config.get("universal_units", {}).get("allowed", ["kg", "liter", "pcs"]),
        "audit_model_trained_at": engine.audit_meta.get("trained_at"),
        "audit_data_maturity": engine.audit_meta.get("data_maturity"),
        "demand_model_trained_at": engine.demand_meta.get("trained_at"),
        "demand_data_source": engine.demand_meta.get("data_source"),
        "baseline_items_count": len(engine.baseline.get("items", {})),
        "baseline_last_updated": engine.baseline.get("metadata", {}).get("last_updated"),
    }


@app.post(
    "/api/ai/audit-procurement",
    response_model=AuditProcurementResponse,
    dependencies=[Depends(verify_internal_key)],
)
def audit_procurement(payload: AuditProcurementRequest):
    try:
        return engine.audit_procurement(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/api/ai/demand-forecast",
    response_model=DemandForecastResponse,
    dependencies=[Depends(verify_internal_key)],
)
def demand_forecast(payload: DemandForecastRequest):
    return engine.forecast_demand(payload)


@app.post(
    "/api/ai/rekomendasi-belanja",
    response_model=RekomendasiBelanjaResponse,
    dependencies=[Depends(verify_internal_key)],
)
def rekomendasi_belanja(payload: RekomendasiBelanjaRequest):
    return engine.recommend_shopping(payload)


@app.post(
    "/api/ai/feedback",
    response_model=AdminFeedbackResponse,
    dependencies=[Depends(verify_internal_key)],
)
def record_feedback(payload: AdminFeedbackRequest):
    return engine.record_admin_feedback(payload)


@app.post(
    "/api/ai/baseline/update",
    dependencies=[Depends(verify_internal_key)],
)
def update_baseline(payload: BaselineUpdateRequest):
    try:
        updated = engine.refresh_price_baseline(payload.kode_bahan, payload.satuan, payload.harga_disetujui_rp)
        return {"updated": True, "kode_bahan": payload.kode_bahan, "baseline": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/api/ai/baseline/register",
    dependencies=[Depends(verify_internal_key)],
)
def register_baseline_item(payload: BaselineRegisterRequest):
    """Dipanggil Laravel hanya setelah Admin memvalidasi bahan baru pada master Inventory."""
    try:
        registered = engine.register_validated_item(payload)
        return {"registered": True, "kode_bahan": payload.kode_bahan, "baseline": registered}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
