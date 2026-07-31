"""Merkezi model yapılandırması.

Tüm LLM (chat) çağrıları buradan model adını alır — böylece model tek bir
yerden, .env üzerinden değiştirilebilir (kod düzenlemeye gerek yok):

    OPENAI_CHAT_MODEL=gpt-4o-mini      # varsayılan

Embedding modeli (text-embedding-3-large, 3072-dim) BİLEREK sabittir:
tüm graph bu boyutta embed edildi ve vector index'ler buna göre kuruldu;
değiştirmek tüm veriyi yeniden embed etmeyi ve index'leri yeniden kurmayı gerektirir.
"""
from __future__ import annotations

import os

_DEFAULT_CHAT_MODEL = "gpt-4o-mini"


def get_chat_model() -> str:
    """Aktif chat/LLM modelini döner (env: OPENAI_CHAT_MODEL)."""
    return os.getenv("OPENAI_CHAT_MODEL", _DEFAULT_CHAT_MODEL).strip() or _DEFAULT_CHAT_MODEL
