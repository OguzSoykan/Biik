"""
Sunucu-sahipli job kuyruğu testleri — pipeline adımları mock'lu,
LLM/Memgraph/dosya sistemi çağrısı yapılmaz.
"""
import asyncio
from unittest.mock import patch

import api.routes.process as process_mod
from api.routes.process import Job, _run_job


async def _fake_iter_ok(filenames):
    for f in filenames:
        yield {"type": "cv_start", "filename": f}
        yield {"type": "cv_done", "filename": f, "attempts": 1}
    yield {"type": "complete", "total": len(filenames),
           "success": len(filenames), "failed": 0}


def test_job_runs_in_background_and_collects_events():
    async def main():
        job = Job(["a.pdf", "b.pdf"])
        with patch.object(process_mod, "_iter_process", _fake_iter_ok):
            await _run_job(job)
        return job

    job = asyncio.run(main())
    assert job.status == "done"
    types = [e["type"] for e in job.events]
    assert types[0] == "job_start"
    assert types[-1] == "complete"
    assert types.count("cv_done") == 2


def test_jobs_are_serialized_by_lock():
    """İki job aynı anda başlatılsa da pipeline'lar sırayla koşar."""
    order = []

    async def _slow_iter(filenames):
        order.append(f"start-{filenames[0]}")
        await asyncio.sleep(0.01)
        order.append(f"end-{filenames[0]}")
        yield {"type": "complete", "total": 1, "success": 1, "failed": 0}

    async def main():
        j1, j2 = Job(["a.pdf"]), Job(["b.pdf"])
        with patch.object(process_mod, "_iter_process", _slow_iter):
            await asyncio.gather(_run_job(j1), _run_job(j2))
        return j1, j2

    j1, j2 = asyncio.run(main())
    assert j1.status == j2.status == "done"
    # start/end çiftleri iç içe geçmemeli: [start-x, end-x, start-y, end-y]
    assert order[0].startswith("start") and order[1].startswith("end")
    assert order[0][6:] == order[1][4:]


def test_pipeline_crash_still_completes_job():
    async def _broken_iter(filenames):
        yield {"type": "cv_start", "filename": filenames[0]}
        raise RuntimeError("pipeline patladı")

    async def main():
        job = Job(["a.pdf"])
        with patch.object(process_mod, "_iter_process", _broken_iter):
            await _run_job(job)
        return job

    job = asyncio.run(main())
    assert job.status == "done"  # asılı kalmadı
    last = job.events[-1]
    assert last["type"] == "complete"
    assert last["failed"] == 1
    assert "patladı" in last["error"]


def test_event_replay_from_since_index():
    """SSE yeniden bağlanma senaryosu: olaylar since index'inden okunabilir."""
    async def main():
        job = Job(["a.pdf"])
        with patch.object(process_mod, "_iter_process", _fake_iter_ok):
            await _run_job(job)
        # istemci ilk 2 olayı almıştı, 2'den devam ediyor
        return job.events[2:], job.events

    replayed, all_events = asyncio.run(main())
    assert len(replayed) == len(all_events) - 2
    assert replayed[-1]["type"] == "complete"


def test_wait_for_events_returns_when_done():
    """Bekleyen SSE okuyucusu job bitince sonsuza kadar takılı kalmaz."""
    async def main():
        job = Job(["a.pdf"])

        async def finisher():
            await asyncio.sleep(0.01)
            await job.mark_done()

        waiter = asyncio.create_task(job.wait_for_events(after_index=0))
        await asyncio.gather(waiter, finisher())
        return job

    job = asyncio.run(main())
    assert job.status == "done"


def test_evict_keeps_recent_jobs():
    async def main():
        process_mod._JOBS.clear()
        for i in range(process_mod._MAX_FINISHED_JOBS + 5):
            job = Job([f"cv{i}.pdf"])
            job.status = "done"
            job.created_at = float(i)
            process_mod._JOBS[job.id] = job
        process_mod._evict_old_jobs()
        return list(process_mod._JOBS.values())

    remaining = asyncio.run(main())
    assert len(remaining) == process_mod._MAX_FINISHED_JOBS
    # en eskiler atıldı
    assert min(j.created_at for j in remaining) == 5.0
