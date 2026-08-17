"""İlan (aday listesi) deposu — Memgraph üzerinde.

Bir "İlan", HR kullanıcısının kendi adını verdiği özel aday listesidir; dışarıya
yayınlanan bir iş ilanı DEĞİLDİR, yalnızca sahibi görür.

Graf modeli (extraction şemasının DIŞINDA, sistem seviyesi):
    (:Ilan {id, ad, departman, sahip, olusturuldu})
        -[:ICERIR {sira, durum, notu, eklendi, aday_ad}]->
    (:Aday)

`departman` İLANIN özelliğidir, adayın değil: bir ilan belirli bir rol için
açılır ve içindeki tüm adaylar o rol için değerlendirilir.

Neden Memgraph: projenin çekirdek fikri bilgi grafı; ikinci bir veritabanı
mimariyi bölerdi. Bunun bilinen riski, grafın yeniden kurulmasında kullanıcı
verisinin silinmesiydi — `reset.py` artık SYSTEM_NODE_LABELS düğümlerini
koruyor, bu yüzden ilanlar yeniden işlemeden sağ çıkar.

`aday_ad` ilişkide anlık görüntü olarak tutulur: graf yeniden kurulurken bir
aday kaybolsa bile liste "kimin kaydedildiğini" göstermeye devam eder.
"""
from __future__ import annotations

import os
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any

from neo4j import GraphDatabase

from src.labels import DEPARTMAN_KEYS, ILAN_DURUMLARI, NODE_ILAN, REL_ICERIR

_DEFAULT_URI = "bolt://localhost:7687"
_DEFAULT_OWNER = "default"          # hesaplar gelene kadar tek kullanıcı
_DEFAULT_DURUM = ILAN_DURUMLARI[0]  # "incelenecek"

_driver = None


def get_driver():
    """Süreç ömrü boyunca tek driver — her istekte yeniden bağlanmayı önler."""
    global _driver
    if _driver is None:
        uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
        user = os.getenv("MEMGRAPH_USER", "")
        password = os.getenv("MEMGRAPH_PASSWORD", "")
        auth = (user, password) if user else None
        _driver = GraphDatabase.driver(uri, auth=auth)
    return _driver


def _dogrula_departman(departman: str | None) -> str:
    """Boş string = etiket yok. Tanımsız bir anahtar hatadır."""
    dep = (departman or "").strip()
    if dep and dep not in DEPARTMAN_KEYS:
        raise ValueError(f"Geçersiz departman: {dep}. Geçerliler: {DEPARTMAN_KEYS}")
    return dep


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(text: str) -> str:
    """'Backend Mühendisi 2026' → 'backend-muhendisi-2026' (ID üretimi için)."""
    s = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s or "ilan"


class IlanStore:
    """İlan CRUD + aday ekleme/çıkarma/güncelleme/sıralama."""

    def __init__(self, driver=None, owner: str = _DEFAULT_OWNER):
        self._driver = driver or get_driver()
        self.owner = owner

    # ------------------------------------------------------------------ ilan

    def list_ilanlar(self) -> list[dict[str, Any]]:
        """Sahibin tüm ilanları, aday sayısıyla; en yeni başta."""
        q = f"""
        MATCH (i:{NODE_ILAN} {{sahip: $owner}})
        OPTIONAL MATCH (i)-[r:{REL_ICERIR}]->(:Aday)
        WITH i, count(r) AS aday_sayisi
        RETURN i.id AS id, i.ad AS ad, coalesce(i.departman, '') AS departman,
               i.olusturuldu AS olusturuldu, aday_sayisi
        ORDER BY i.olusturuldu DESC
        """
        with self._driver.session() as s:
            return [dict(r) for r in s.run(q, owner=self.owner)]

    def create_ilan(self, ad: str, departman: str = "") -> dict[str, Any]:
        ad = (ad or "").strip()
        if not ad:
            raise ValueError("İlan adı boş olamaz.")
        departman = _dogrula_departman(departman)
        ilan_id = f"ilan_{slugify(ad)}_{uuid.uuid4().hex[:6]}"
        q = f"""
        CREATE (i:{NODE_ILAN} {{id: $id, ad: $ad, departman: $dep,
                                sahip: $owner, olusturuldu: $ts}})
        RETURN i.id AS id, i.ad AS ad, i.departman AS departman,
               i.olusturuldu AS olusturuldu
        """
        with self._driver.session() as s:
            rec = s.run(q, id=ilan_id, ad=ad, dep=departman,
                        owner=self.owner, ts=_now()).single()
        return {**dict(rec), "aday_sayisi": 0}

    def update_ilan(self, ilan_id: str, ad: str | None = None,
                    departman: str | None = None) -> bool:
        """İlanın adını ve/veya departmanını günceller. departman="" etiketi kaldırır."""
        sets, params = [], {"id": ilan_id, "owner": self.owner}
        if ad is not None:
            ad = ad.strip()
            if not ad:
                raise ValueError("İlan adı boş olamaz.")
            sets.append("i.ad = $ad")
            params["ad"] = ad
        if departman is not None:
            sets.append("i.departman = $dep")
            params["dep"] = _dogrula_departman(departman)
        if not sets:
            return False
        q = f"""
        MATCH (i:{NODE_ILAN} {{id: $id, sahip: $owner}})
        SET {', '.join(sets)}
        RETURN count(i) AS c
        """
        with self._driver.session() as s:
            return (s.run(q, **params).single()["c"]) > 0

    def delete_ilan(self, ilan_id: str) -> bool:
        q = f"""
        MATCH (i:{NODE_ILAN} {{id: $id, sahip: $owner}})
        DETACH DELETE i
        RETURN 1 AS c
        """
        with self._driver.session() as s:
            rec = s.run(q, id=ilan_id, owner=self.owner).single()
        return bool(rec and rec["c"])

    def get_ilan(self, ilan_id: str) -> dict[str, Any] | None:
        """İlan + adayları (sıraya göre). Aday grafta yoksa anlık görüntü adı kullanılır."""
        head_q = f"""
        MATCH (i:{NODE_ILAN} {{id: $id, sahip: $owner}})
        RETURN i.id AS id, i.ad AS ad, coalesce(i.departman, '') AS departman,
               i.olusturuldu AS olusturuldu
        """
        items_q = f"""
        MATCH (i:{NODE_ILAN} {{id: $id, sahip: $owner}})-[r:{REL_ICERIR}]->(a:Aday)
        RETURN a.id AS aday_id,
               coalesce(a.name, r.aday_ad, a.id) AS aday_ad,
               r.sira AS sira, r.durum AS durum, r.notu AS notu, r.eklendi AS eklendi,
               size([(a)-[:SAHIP]->(:Yetenek) | 1]) AS yetenek_sayisi
        ORDER BY r.sira
        """
        with self._driver.session() as s:
            head = s.run(head_q, id=ilan_id, owner=self.owner).single()
            if not head:
                return None
            items = [dict(r) for r in s.run(items_q, id=ilan_id, owner=self.owner)]
        return {**dict(head), "adaylar": items}

    # ----------------------------------------------------------------- aday

    def add_aday(self, ilan_id: str, aday_id: str) -> dict[str, str]:
        """Adayı ilanın SONUNA ekler. Zaten varsa tekrar eklemez (idempotent)."""
        q = f"""
        MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}})
        MATCH (a:Aday {{id: $aday}})
        OPTIONAL MATCH (i)-[mevcut_r:{REL_ICERIR}]->(:Aday)
        WITH i, a, count(mevcut_r) AS mevcut
        OPTIONAL MATCH (i)-[var:{REL_ICERIR}]->(a)
        WITH i, a, mevcut, var
        WHERE var IS NULL
        CREATE (i)-[:{REL_ICERIR} {{
            sira: mevcut, durum: $durum, notu: '',
            eklendi: $ts, aday_ad: coalesce(a.name, a.id)
        }}]->(a)
        RETURN a.id AS aday_id
        """
        with self._driver.session() as s:
            # İlan ve aday var mı? (hata mesajını netleştirmek için ayrı kontrol)
            exists = s.run(
                f"OPTIONAL MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}}) "
                f"OPTIONAL MATCH (a:Aday {{id: $aday}}) "
                f"RETURN i IS NOT NULL AS ilan_var, a IS NOT NULL AS aday_var",
                ilan=ilan_id, aday=aday_id, owner=self.owner,
            ).single()
            if not exists["ilan_var"]:
                raise LookupError("İlan bulunamadı")
            if not exists["aday_var"]:
                raise LookupError("Aday bulunamadı")

            rec = s.run(q, ilan=ilan_id, aday=aday_id, owner=self.owner,
                        durum=_DEFAULT_DURUM, ts=_now()).single()
        return {"aday_id": aday_id, "eklendi": bool(rec)}

    def remove_aday(self, ilan_id: str, aday_id: str) -> bool:
        q = f"""
        MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}})-[r:{REL_ICERIR}]->(a:Aday {{id: $aday}})
        DELETE r
        RETURN count(r) AS c
        """
        with self._driver.session() as s:
            removed = (s.run(q, ilan=ilan_id, aday=aday_id, owner=self.owner).single()["c"]) > 0
        if removed:
            self._compact_sira(ilan_id)
        return removed

    def update_aday(
        self,
        ilan_id: str,
        aday_id: str,
        not_: str | None = None,
        durum: str | None = None,
    ) -> bool:
        """Adayın notunu ve/veya durumunu günceller. Verilmeyen alana dokunulmaz.
        (Departman adayın değil İLANIN özelliğidir — bkz. update_ilan.)"""
        if durum is not None and durum not in ILAN_DURUMLARI:
            raise ValueError(f"Geçersiz durum: {durum}. Geçerliler: {ILAN_DURUMLARI}")

        sets, params = [], {"ilan": ilan_id, "aday": aday_id, "owner": self.owner}
        if not_ is not None:
            sets.append("r.notu = $notu")
            params["notu"] = not_
        if durum is not None:
            sets.append("r.durum = $durum")
            params["durum"] = durum
        if not sets:
            return False

        q = f"""
        MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}})-[r:{REL_ICERIR}]->(:Aday {{id: $aday}})
        SET {', '.join(sets)}
        RETURN count(r) AS c
        """
        with self._driver.session() as s:
            return (s.run(q, **params).single()["c"]) > 0

    def reorder(self, ilan_id: str, aday_ids: list[str]) -> bool:
        """Verilen sıraya göre `sira` alanlarını yazar. Listede olmayan adaylar
        sona, mevcut sıralarını koruyarak alınır."""
        q = f"""
        UNWIND range(0, size($ids) - 1) AS idx
        MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}})-[r:{REL_ICERIR}]->(a:Aday)
        WHERE a.id = $ids[idx]
        SET r.sira = idx
        RETURN count(r) AS c
        """
        with self._driver.session() as s:
            updated = s.run(q, ilan=ilan_id, ids=aday_ids, owner=self.owner).single()["c"]
        self._compact_sira(ilan_id)
        return updated > 0

    def _compact_sira(self, ilan_id: str) -> None:
        """Silme/yeniden sıralama sonrası boşlukları kapatır: 0,1,2,..."""
        with self._driver.session() as s:
            rows = s.run(
                f"MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}})-[r:{REL_ICERIR}]->(a:Aday) "
                f"RETURN a.id AS id ORDER BY r.sira, r.eklendi",
                ilan=ilan_id, owner=self.owner,
            ).data()
            for idx, row in enumerate(rows):
                s.run(
                    f"MATCH (i:{NODE_ILAN} {{id: $ilan, sahip: $owner}})"
                    f"-[r:{REL_ICERIR}]->(a:Aday {{id: $aday}}) SET r.sira = $idx",
                    ilan=ilan_id, aday=row["id"], owner=self.owner, idx=idx,
                )

    def ilanlar_of_aday(self, aday_id: str) -> list[str]:
        """Bu adayın hangi ilanlarda olduğunu döner (UI'da 'kaydedildi' işareti için)."""
        q = f"""
        MATCH (i:{NODE_ILAN} {{sahip: $owner}})-[:{REL_ICERIR}]->(:Aday {{id: $aday}})
        RETURN i.id AS id
        """
        with self._driver.session() as s:
            return [r["id"] for r in s.run(q, aday=aday_id, owner=self.owner)]
