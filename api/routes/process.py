from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import uuid
from pathlib import Path

import fitz
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from api.routes.embed import _already_embedded, get_embedder
from api.routes.extract import get_extractor
from api.routes.write import get_writer
from src.schema import GraphData

logger = logging.getLogger(__name__)

UPLOADS_DIR = Path("uploads")
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")

# Per-step timeout in seconds.
# Timeout on attempt 1 triggers one retry from scratch.
# Any failure on attempt 2 → log + skip to next CV.
STEP_TIMEOUTS = {
    "convert": 60,
    "extract": 300,
    "embed": 180,
    "write": 120,
}

router = APIRouter()


# ---------------------------------------------------------------------------
# Step implementations (sync — run via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _do_convert(upload_filename: str) -> str:
    """Convert uploaded file → data/{stem}.json. Returns data filename."""
    src = UPLOADS_DIR / upload_filename
    stem = src.stem
    suffix = src.suffix.lower()

    if suffix == ".json":
        dest = DATA_DIR / src.name
        shutil.copy2(src, dest)
        return src.name

    if suffix == ".pdf":
        doc = fitz.open(str(src))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        dest_name = f"{stem}.json"
        (DATA_DIR / dest_name).write_text(
            json.dumps({"text": text, "annotations": []}, ensure_ascii=False),
            encoding="utf-8",
        )
        return dest_name

    raise ValueError(f"Desteklenmeyen dosya türü: '{suffix}'")


def _do_extract(data_filename: str) -> str:
    """Extract graph from data JSON → output/{stem}_graph.json. Returns output filename."""
    src = DATA_DIR / data_filename
    stem = Path(data_filename).stem
    output_path = OUTPUT_DIR / f"{stem}_graph.json"

    if output_path.exists():
        return output_path.name

    with open(src, encoding="utf-8") as f:
        data = json.load(f)

    text = data.get("text", "")
    if not text.strip():
        raise ValueError("CV metni boş.")

    extractor = get_extractor()
    graph_data: GraphData = extractor.extract(text, data.get("annotations", []))

    output_path.write_text(
        json.dumps(graph_data.model_dump(), indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path.name


def _do_embed(output_filename: str) -> None:
    """Add embeddings to graph JSON in-place."""
    src = OUTPUT_DIR / output_filename
    graph_data = GraphData.model_validate_json(src.read_text(encoding="utf-8"))

    if _already_embedded(graph_data):
        return

    embedder = get_embedder()
    graph_data = embedder.embed(graph_data)

    src.write_text(
        json.dumps(graph_data.model_dump(), indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


def _do_write(output_filename: str) -> None:
    """Write graph to Memgraph and create sentinel file."""
    src = OUTPUT_DIR / output_filename
    sentinel = OUTPUT_DIR / (Path(output_filename).stem + ".written")

    if sentinel.exists():
        return

    graph_data = GraphData.model_validate_json(src.read_text(encoding="utf-8"))
    writer = get_writer()
    writer.write(graph_data, output_filename)
    sentinel.touch()


def _cleanup_for_retry(upload_filename: str) -> None:
    """Remove partial output files before retrying a CV from scratch."""
    stem = Path(upload_filename).stem
    # Remove extract output so the step runs fresh; convert is fast and has no cache.
    for path in [DATA_DIR / f"{stem}.json", OUTPUT_DIR / f"{stem}_graph.json"]:
        try:
            if path.exists():
                path.unlink()
                logger.info("Retry için temizlendi: %s", path)
        except Exception as exc:
            logger.warning("Temizleme başarısız %s: %s", path, exc)


# ---------------------------------------------------------------------------
# SSE helper
# ---------------------------------------------------------------------------

def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# Pipeline async generator
# ---------------------------------------------------------------------------

async def _iter_process(filenames: list[str]):
    """
    Async generator that yields event dicts (job store'a yazılır).

    Retry policy:
    - Timeout on attempt 1  → clean up partial files, retry from scratch once.
    - Any failure on attempt 2 (or non-timeout error on attempt 1) → log + skip CV.
    """
    success_count = 0
    failed_count = 0

    for upload_filename in filenames:
        cv_success = False
        retry = False  # becomes True when a timeout is detected on attempt 1

        for attempt in range(1, 3):
            # Only run attempt 2 if attempt 1 timed out
            if attempt == 2 and not retry:
                break

            if attempt == 1:
                yield ({"type": "cv_start", "filename": upload_filename})
            else:
                yield ({"type": "cv_retry", "filename": upload_filename})
                _cleanup_for_retry(upload_filename)

            data_filename: str | None = None
            output_filename: str | None = None
            failed_step: str | None = None
            step_error: str | None = None
            attempt_timed_out = False

            # ---- convert ----
            if failed_step is None:
                yield ({"type": "step_start", "filename": upload_filename, "step": "convert"})
                try:
                    data_filename = await asyncio.wait_for(
                        asyncio.to_thread(_do_convert, upload_filename),
                        timeout=STEP_TIMEOUTS["convert"],
                    )
                    yield ({"type": "step_done", "filename": upload_filename, "step": "convert"})
                except asyncio.TimeoutError:
                    attempt_timed_out = True
                    step_error = "Zaman aşımı"
                    failed_step = "convert"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "convert", "error": step_error, "is_timeout": True})
                    logger.warning("[%s] deneme %d convert: zaman aşımı", upload_filename, attempt)
                except Exception as exc:
                    step_error = str(exc)
                    failed_step = "convert"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "convert", "error": step_error, "is_timeout": False})
                    logger.error("[%s] deneme %d convert: %s", upload_filename, attempt, exc)

            # ---- extract ----
            if failed_step is None:
                yield ({"type": "step_start", "filename": upload_filename, "step": "extract"})
                try:
                    output_filename = await asyncio.wait_for(
                        asyncio.to_thread(_do_extract, data_filename),
                        timeout=STEP_TIMEOUTS["extract"],
                    )
                    yield ({"type": "step_done", "filename": upload_filename, "step": "extract"})
                except asyncio.TimeoutError:
                    attempt_timed_out = True
                    step_error = "Zaman aşımı"
                    failed_step = "extract"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "extract", "error": step_error, "is_timeout": True})
                    logger.warning("[%s] deneme %d extract: zaman aşımı", upload_filename, attempt)
                except Exception as exc:
                    step_error = str(exc)
                    failed_step = "extract"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "extract", "error": step_error, "is_timeout": False})
                    logger.error("[%s] deneme %d extract: %s", upload_filename, attempt, exc)

            # ---- embed ----
            if failed_step is None:
                yield ({"type": "step_start", "filename": upload_filename, "step": "embed"})
                try:
                    await asyncio.wait_for(
                        asyncio.to_thread(_do_embed, output_filename),
                        timeout=STEP_TIMEOUTS["embed"],
                    )
                    yield ({"type": "step_done", "filename": upload_filename, "step": "embed"})
                except asyncio.TimeoutError:
                    attempt_timed_out = True
                    step_error = "Zaman aşımı"
                    failed_step = "embed"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "embed", "error": step_error, "is_timeout": True})
                    logger.warning("[%s] deneme %d embed: zaman aşımı", upload_filename, attempt)
                except Exception as exc:
                    step_error = str(exc)
                    failed_step = "embed"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "embed", "error": step_error, "is_timeout": False})
                    logger.error("[%s] deneme %d embed: %s", upload_filename, attempt, exc)

            # ---- write ----
            if failed_step is None:
                yield ({"type": "step_start", "filename": upload_filename, "step": "write"})
                try:
                    await asyncio.wait_for(
                        asyncio.to_thread(_do_write, output_filename),
                        timeout=STEP_TIMEOUTS["write"],
                    )
                    yield ({"type": "step_done", "filename": upload_filename, "step": "write"})
                except asyncio.TimeoutError:
                    attempt_timed_out = True
                    step_error = "Zaman aşımı"
                    failed_step = "write"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "write", "error": step_error, "is_timeout": True})
                    logger.warning("[%s] deneme %d write: zaman aşımı", upload_filename, attempt)
                except Exception as exc:
                    step_error = str(exc)
                    failed_step = "write"
                    yield ({"type": "step_error", "filename": upload_filename,
                                "step": "write", "error": step_error, "is_timeout": False})
                    logger.error("[%s] deneme %d write: %s", upload_filename, attempt, exc)

            # ---- end of attempt ----
            if failed_step is None:
                cv_success = True
                yield ({"type": "cv_done", "filename": upload_filename, "attempts": attempt})
                logger.info("[%s] Tamamlandı (deneme %d)", upload_filename, attempt)
                success_count += 1
                break
            elif attempt_timed_out and attempt == 1:
                # Timeout on first attempt → grant one retry
                retry = True
                # Loop continues to attempt 2
            else:
                # Non-timeout error OR second attempt failed → skip CV
                yield ({"type": "cv_failed", "filename": upload_filename,
                            "failed_step": failed_step, "error": step_error})
                logger.error("[%s] Başarısız (deneme %d, adım: %s). Atlanıyor.",
                             upload_filename, attempt, failed_step)
                failed_count += 1
                break

    yield ({
        "type": "complete",
        "total": len(filenames),
        "success": success_count,
        "failed": failed_count,
    })


# ---------------------------------------------------------------------------
# Job store — sunucu-sahipli kuyruk
# ---------------------------------------------------------------------------
# İşleme artık istemci bağlantısına BAĞLI DEĞİLDİR: POST /bulk-process job_id
# döner, pipeline arka planda koşar; istemci /process/events/{job_id} SSE'sine
# istediği zaman (yeniden) bağlanıp olayları ?since=N'den itibaren replay eder.
#
# Store in-memory'dir: API yeniden başlarsa job kayıtları gider ama adım
# sonuçları diskte durur (data/, output/, .written sentinel'ları) — aynı
# dosyalar yeniden gönderilirse tamamlanan adımlar önbellekten atlanır.

_MAX_FINISHED_JOBS = 20
_EVENT_WAIT_TIMEOUT = 25  # saniye — SSE keepalive aralığı


class Job:
    def __init__(self, filenames: list[str]):
        self.id = f"job_{uuid.uuid4().hex[:12]}"
        self.filenames = filenames
        self.status = "queued"  # queued | running | done
        self.events: list[dict] = []
        self.created_at = time.time()
        self._cond = asyncio.Condition()

    async def add_event(self, event: dict) -> None:
        async with self._cond:
            self.events.append(event)
            self._cond.notify_all()

    async def mark_done(self) -> None:
        async with self._cond:
            self.status = "done"
            self._cond.notify_all()

    async def wait_for_events(self, after_index: int) -> None:
        """Yeni olay gelene, iş bitene ya da keepalive süresine kadar bekler."""
        async with self._cond:
            try:
                await asyncio.wait_for(
                    self._cond.wait_for(
                        lambda: len(self.events) > after_index or self.status == "done"
                    ),
                    timeout=_EVENT_WAIT_TIMEOUT,
                )
            except asyncio.TimeoutError:
                pass  # keepalive turu

    def summary(self) -> dict:
        return {
            "job_id": self.id,
            "status": self.status,
            "filenames": self.filenames,
            "event_count": len(self.events),
            "created_at": self.created_at,
        }


_JOBS: dict[str, Job] = {}
# Aynı anda tek pipeline koşar: singleton extractor/embedder rate-limit'leri
# paralel job'larda çakışmasın diye job'lar bu lock ile SIRAYLA işlenir.
_process_lock = asyncio.Lock()


def _evict_old_jobs() -> None:
    finished = sorted(
        (j for j in _JOBS.values() if j.status == "done"),
        key=lambda j: j.created_at,
    )
    while len(finished) > _MAX_FINISHED_JOBS:
        oldest = finished.pop(0)
        _JOBS.pop(oldest.id, None)


async def _run_job(job: Job) -> None:
    async with _process_lock:
        job.status = "running"
        await job.add_event({"type": "job_start", "job_id": job.id})
        try:
            async for event in _iter_process(job.filenames):
                await job.add_event(event)
        except Exception as exc:  # pipeline'ın kendisi çökerse job asılı kalmasın
            logger.exception("[JOB %s] beklenmeyen hata", job.id)
            await job.add_event({"type": "complete", "total": len(job.filenames),
                                 "success": 0, "failed": len(job.filenames),
                                 "error": str(exc)})
        finally:
            await job.mark_done()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

class BulkProcessRequest(BaseModel):
    filenames: list[str]


@router.post("/bulk-process")
async def bulk_process(body: BulkProcessRequest):
    """
    Yüklenmiş CV'leri tam pipeline'dan (convert → extract → embed → write)
    geçirecek bir job başlatır ve HEMEN job_id döner. İşleme sunucuda, istemci
    bağlantısından bağımsız sürer. İlerleme: GET /process/events/{job_id}
    """
    filenames = [f for f in body.filenames if f.strip()]
    if not filenames:
        raise HTTPException(status_code=422, detail="filenames boş olamaz.")

    job = Job(filenames)
    _JOBS[job.id] = job
    _evict_old_jobs()
    asyncio.create_task(_run_job(job))

    queued_ahead = sum(
        1 for j in _JOBS.values()
        if j.status in ("queued", "running") and j.created_at < job.created_at
    )
    return {"job_id": job.id, "status": "queued", "queued_ahead": queued_ahead}


@router.get("/process/jobs")
async def list_jobs():
    """Bilinen job'lar (yeniden bağlanma/hydration için) — en yenisi başta."""
    jobs = sorted(_JOBS.values(), key=lambda j: j.created_at, reverse=True)
    return {"jobs": [j.summary() for j in jobs]}


@router.get("/process/status/{job_id}")
async def job_status(job_id: str):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job bulunamadı: {job_id}")
    return job.summary()


@router.get("/process/events/{job_id}")
async def job_events(job_id: str, since: int = Query(0, ge=0)):
    """
    Job olaylarını SSE olarak akıtır. ?since=N ile N'inci olaydan itibaren
    replay eder — bağlantı kopunca istemci kaldığı index'ten yeniden bağlanır.
    Job bitince akış kapanır; boşta kalınca keepalive yorumu gönderilir.
    """
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job bulunamadı: {job_id}")

    async def stream():
        index = since
        while True:
            while index < len(job.events):
                yield _sse(job.events[index])
                index += 1
            if job.status == "done":
                break
            await job.wait_for_events(index)
            if index >= len(job.events) and job.status != "done":
                yield ": keepalive\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
