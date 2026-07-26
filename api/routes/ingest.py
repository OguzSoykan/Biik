from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

UPLOADS_DIR = Path("uploads")
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".json"}

router = APIRouter()


@router.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Desteklenmeyen dosya türü: '{suffix}'. Kabul edilenler: .pdf, .json",
        )
    dest = UPLOADS_DIR / file.filename
    try:
        content = await file.read()
        dest.write_bytes(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dosya kaydedilemedi: {e}")
    return {"filename": file.filename, "status": "uploaded"}


@router.post("/ingest/batch")
async def ingest_batch(files: List[UploadFile] = File(...)):
    filenames = []
    skipped = []
    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            skipped.append(file.filename)
            continue
        dest = UPLOADS_DIR / file.filename
        try:
            content = await file.read()
            dest.write_bytes(content)
            filenames.append(file.filename)
        except Exception:
            skipped.append(file.filename)
    return {"filenames": filenames, "skipped": skipped}
