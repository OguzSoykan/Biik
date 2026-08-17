"""İlan (aday listesi) API'si.

Bir İlan, HR kullanıcısının kendi adını verdiği ÖZEL aday listesidir — dışarıya
yayınlanmaz, yalnızca sahibi görür. Veri Memgraph'ta sistem seviyesi
`(:Ilan)-[:ICERIR]->(:Aday)` olarak durur (bkz. src/ilan_store.py).

Hesaplar henüz yok; tüm işlemler tek `owner` ("default") üzerinde çalışır.
Aşama 5'te giriş eklenince `_owner()` oturumdan okuyacak şekilde değişir ve
mevcut veri taşınmaya ihtiyaç duymaz.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.ilan_store import IlanStore
from src.labels import DEPARTMANLAR, ILAN_DURUMLARI

logger = logging.getLogger(__name__)
router = APIRouter()

_store: IlanStore | None = None


def get_store() -> IlanStore:
    global _store
    if _store is None:
        _store = IlanStore()
    return _store


# ---------------------------------------------------------------------------
# Şemalar
# ---------------------------------------------------------------------------

class IlanCreate(BaseModel):
    ad: str = Field(..., min_length=1, max_length=120)
    departman: str = ""          # boş = etiketsiz


class IlanGuncelle(BaseModel):
    """Ad ve/veya departman. departman="" gönderilirse etiket kaldırılır."""
    ad: str | None = Field(default=None, min_length=1, max_length=120)
    departman: str | None = None


class AdayEkle(BaseModel):
    aday_id: str = Field(..., min_length=1)


class AdayGuncelle(BaseModel):
    notu: str | None = Field(default=None, max_length=2000)
    durum: str | None = None


class Siralama(BaseModel):
    aday_ids: list[str] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# İlan uç noktaları
# ---------------------------------------------------------------------------

@router.get("/ilanlar")
def list_ilanlar():
    """Kullanıcının tüm ilanları (aday sayısıyla, en yeni başta)."""
    return {
        "ilanlar": get_store().list_ilanlar(),
        "durumlar": list(ILAN_DURUMLARI),
        "departmanlar": list(DEPARTMANLAR),
    }


@router.post("/ilanlar", status_code=201)
def create_ilan(body: IlanCreate):
    try:
        return get_store().create_ilan(body.ad, body.departman)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/ilanlar/{ilan_id}")
def get_ilan(ilan_id: str):
    """İlan + içindeki adaylar (sıraya göre, not ve durumlarıyla)."""
    ilan = get_store().get_ilan(ilan_id)
    if not ilan:
        raise HTTPException(status_code=404, detail="İlan bulunamadı")
    return {**ilan, "durumlar": list(ILAN_DURUMLARI), "departmanlar": list(DEPARTMANLAR)}


@router.patch("/ilanlar/{ilan_id}")
def update_ilan(ilan_id: str, body: IlanGuncelle):
    """İlanın adını ve/veya departmanını günceller."""
    if body.ad is None and body.departman is None:
        raise HTTPException(status_code=422, detail="ad veya departman verilmeli")
    try:
        ok = get_store().update_ilan(ilan_id, ad=body.ad, departman=body.departman)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail="İlan bulunamadı")
    return {"id": ilan_id, "ad": body.ad, "departman": body.departman}


@router.delete("/ilanlar/{ilan_id}")
def delete_ilan(ilan_id: str):
    if not get_store().delete_ilan(ilan_id):
        raise HTTPException(status_code=404, detail="İlan bulunamadı")
    return {"silindi": ilan_id}


# ---------------------------------------------------------------------------
# İlan içindeki adaylar
# ---------------------------------------------------------------------------

@router.post("/ilanlar/{ilan_id}/adaylar", status_code=201)
def add_aday(ilan_id: str, body: AdayEkle):
    """Adayı ilanın sonuna ekler. Zaten varsa `eklendi: false` döner (hata değil)."""
    try:
        return get_store().add_aday(ilan_id, body.aday_id)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete("/ilanlar/{ilan_id}/adaylar/{aday_id}")
def remove_aday(ilan_id: str, aday_id: str):
    if not get_store().remove_aday(ilan_id, aday_id):
        raise HTTPException(status_code=404, detail="Aday bu ilanda değil")
    return {"cikarildi": aday_id}


@router.patch("/ilanlar/{ilan_id}/adaylar/{aday_id}")
def update_aday(ilan_id: str, aday_id: str, body: AdayGuncelle):
    """Adayın notunu/durumunu günceller. (Departman ilanın özelliğidir.)"""
    if body.notu is None and body.durum is None:
        raise HTTPException(status_code=422, detail="notu veya durum verilmeli")
    try:
        ok = get_store().update_aday(ilan_id, aday_id, not_=body.notu, durum=body.durum)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail="Aday bu ilanda değil")
    return {"guncellendi": aday_id}


@router.post("/ilanlar/{ilan_id}/siralama")
def reorder(ilan_id: str, body: Siralama):
    """Adayları verilen sıraya göre yeniden sıralar."""
    if not get_store().reorder(ilan_id, body.aday_ids):
        raise HTTPException(status_code=404, detail="İlan bulunamadı veya aday yok")
    return {"siralandi": len(body.aday_ids)}


@router.get("/adaylar/{aday_id}/ilanlar")
def ilanlar_of_aday(aday_id: str):
    """Bu aday hangi ilanlarda? (arama kartında 'kaydedildi' göstergesi için)"""
    return {"ilan_ids": get_store().ilanlar_of_aday(aday_id)}
