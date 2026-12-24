import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from service.pipeline import probe, process

VERSION = "1.0"
WORK = Path("/tmp/tracker-jobs")
WORK.mkdir(exist_ok=True)

app = FastAPI()
jobs = {}
worker = ThreadPoolExecutor(max_workers=1)     # one clip at a time


def run_job(job_id, src, fps, frames):
    job = jobs[job_id]
    job["status"] = "processing"
    try:
        out = WORK / f"{job_id}.webm"
        job["tracks"] = process(src, out, fps, frames,
                                lambda p: job.update(progress=round(p, 3)))
        job.update(status="done", progress=1.0, video=f"/results/{job_id}")
    except Exception as e:
        job.update(status="failed", error=str(e))
    finally:
        src.unlink(missing_ok=True)


@app.get("/health")
def health():
    return {"version": VERSION, "ready": True}


@app.post("/track")
def track(file: UploadFile):
    job_id = uuid.uuid4().hex
    src = WORK / f"{job_id}_input{Path(file.filename or '').suffix}"
    with src.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        fps, frames = probe(src)
    except ValueError as e:
        src.unlink(missing_ok=True)
        raise HTTPException(400, str(e))
    jobs[job_id] = {"status": "queued", "progress": 0.0}
    worker.submit(run_job, job_id, src, fps, frames)
    return {"job_id": job_id}


@app.get("/track/{job_id}")
def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job ID.")
    return jobs[job_id]


@app.get("/results/{job_id}")
def result(job_id: str):
    if jobs.get(job_id, {}).get("status") != "done":
        raise HTTPException(404, "Result not ready.")
    return FileResponse(WORK / f"{job_id}.webm", media_type="video/webm")