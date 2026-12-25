#!/usr/bin/env python3
"""genmypic Web UI server.

Serves a small chat-style web page for creating images (text-to-image) and
editing uploaded images (image-to-image) with stable-diffusion.cpp (`sd-cli`).

Generation is queued and executed by a single background worker because the
GitHub Actions runner is CPU-only. HTTP requests return immediately (202 +
job id) so the browser can poll over a Cloudflare Quick Tunnel without hitting
Cloudflare's 100-second origin read timeout.
"""

from __future__ import annotations

import io
import os
import random
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue

from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Configuration (set by .github/workflows/web_ui.yml, with local defaults)
# ---------------------------------------------------------------------------
PORT = int(os.environ.get("WEB_UI_PORT", "7860"))
MODEL_NAME = os.environ.get("MODEL_NAME", "realistic-vision-5.1").strip()
MODEL_LABELS = {
    "realistic-vision-5.1": "Realistic Vision V5.1 (SD 1.5)",
    "sdxl-turbo": "SDXL-Turbo",
    "hyper-sdxl": "Hyper-SDXL (8-step)",
    "sdxl-1.0": "Stable Diffusion XL 1.0",
}
MODEL_LABEL = os.environ.get("MODEL_LABEL", MODEL_LABELS.get(MODEL_NAME, MODEL_NAME))

SD_CLI = Path(os.environ.get("SD_CLI", str(BASE_DIR / "bin" / "sd-cli")))
MODEL_PATH = Path(
    os.environ.get(
        "SD_MODEL_PATH",
        str(BASE_DIR / "models" / "Realistic_Vision_V5.1_fp16-no-ema.safetensors"),
    )
)
MODEL_TYPE = os.environ.get("SD_MODEL_TYPE", "q8_0").strip()
CFG_SCALE = os.environ.get("SD_CFG_SCALE", "5.0").strip()
SAMPLER = os.environ.get("SD_SAMPLER", "dpm++2m").strip()
SCHEDULER = os.environ.get("SD_SCHEDULER", "karras").strip()
LORA_DIR = os.environ.get("SD_LORA_MODEL_DIR", "").strip()
PROMPT_SUFFIX = os.environ.get("SD_PROMPT_SUFFIX", "")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "50"))
DEFAULT_STEPS = int(os.environ.get("DEFAULT_STEPS", "20"))
DEFAULT_WIDTH = int(os.environ.get("DEFAULT_WIDTH", "512"))
DEFAULT_HEIGHT = int(os.environ.get("DEFAULT_HEIGHT", "512"))
THREADS = int(os.environ.get("SD_THREADS", "0")) or (os.cpu_count() or 4)
GEN_TIMEOUT_SECONDS = int(os.environ.get("GEN_TIMEOUT_SECONDS", "3600"))

MIN_STEPS = 1
ALLOWED_SIZES = (512, 768, 1024)
DEFAULT_STRENGTH = 0.65
MIN_STRENGTH = 0.10
MAX_STRENGTH = 1.00
MAX_PROMPT_CHARS = 2000
MAX_QUEUE = 8
MAX_JOBS = 100
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

WORK_DIR = Path(
    os.environ.get(
        "WEBUI_WORK_DIR",
        str(Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "genmypic-webui"),
    )
)
JOBS_DIR = WORK_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

# ---------------------------------------------------------------------------
# Job queue / worker
# ---------------------------------------------------------------------------
jobs: "OrderedDict[str, dict]" = OrderedDict()
jobs_lock = threading.Lock()
job_queue: "Queue[str]" = Queue()
worker_started = False
worker_lock = threading.Lock()

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*-\s*[\d.]+s/it")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def tail_log(path: str | Path, max_chars: int = 1200) -> str:
    try:
        p = Path(path)
        size = p.stat().st_size
        with p.open("rb") as f:
            if size > max_chars * 4:
                f.seek(-max_chars * 4, os.SEEK_END)
            data = f.read().decode("utf-8", "replace")
        text = ANSI_RE.sub("", data).replace("\r", "\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = "\n".join(lines)[-max_chars:]
        return text
    except Exception:
        return ""


def read_progress(log_path: str | Path) -> dict | None:
    try:
        p = Path(log_path)
        size = p.stat().st_size
        with p.open("rb") as f:
            if size > 8192:
                f.seek(-8192, os.SEEK_END)
            data = f.read().decode("utf-8", "replace")
        matches = PROGRESS_RE.findall(data)
        if matches:
            cur, total = matches[-1]
            return {"current": int(cur), "total": int(total)}
    except Exception:
        pass
    return None


def build_command(job_dir: Path, params: dict) -> list[str]:
    cmd = [str(SD_CLI), "-m", str(MODEL_PATH)]
    if MODEL_TYPE:
        cmd += ["--type", MODEL_TYPE]
    if LORA_DIR:
        cmd += ["--lora-model-dir", LORA_DIR]
    if params.get("has_image"):
        cmd += [
            "-i",
            str(job_dir / "input.png"),
            "--strength",
            f"{params['strength']:.2f}",
        ]
    full_prompt = params["prompt"] + PROMPT_SUFFIX
    cmd += [
        "-p",
        full_prompt,
        "--steps",
        str(params["steps"]),
        "--cfg-scale",
        CFG_SCALE,
        "--sampling-method",
        SAMPLER,
    ]
    if SCHEDULER:
        cmd += ["--scheduler", SCHEDULER]
    cmd += [
        "-W",
        str(params["width"]),
        "-H",
        str(params["height"]),
        "-s",
        str(params["seed"]),
        "-t",
        str(THREADS),
        "-o",
        str(job_dir / "output.png"),
    ]
    return cmd


def run_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "queued":
            return
        job["status"] = "running"
        job["started_at"] = utc_now()
        job["started_ts"] = time.time()
        job_dir = Path(job["job_dir"])
        log_path = Path(job["log_path"])
        params = dict(job["params"])

    cmd = build_command(job_dir, params)
    print(f"[job {job_id}] starting: {' '.join(cmd)}", flush=True)

    error: str | None = None
    try:
        with log_path.open("wb") as log_file:
            proc = subprocess.run(
                cmd,
                cwd=str(BASE_DIR),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=GEN_TIMEOUT_SECONDS,
                check=False,
            )
        output_path = job_dir / "output.png"
        if proc.returncode != 0:
            tail = tail_log(log_path, 900)
            error = f"sd-cli exited with code {proc.returncode}."
            if tail:
                error += f"\n{tail}"
        elif not output_path.is_file() or output_path.stat().st_size == 0:
            tail = tail_log(log_path, 900)
            error = "sd-cli finished without producing an image."
            if tail:
                error += f"\n{tail}"
    except subprocess.TimeoutExpired:
        error = f"Generation timed out after {GEN_TIMEOUT_SECONDS} seconds."
    except FileNotFoundError as exc:
        error = f"Executable not found: {exc}"
    except Exception as exc:  # pragma: no cover - defensive
        error = f"Unexpected server error: {exc}"

    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        finished_ts = time.time()
        job["finished_at"] = utc_now()
        job["elapsed_seconds"] = round(finished_ts - (job.get("started_ts") or finished_ts), 1)
        if error:
            job["status"] = "error"
            job["error"] = error
            print(f"[job {job_id}] failed: {error[:300]}", flush=True)
        else:
            job["status"] = "done"
            job["image_path"] = str(job_dir / "output.png")
            print(
                f"[job {job_id}] done in {job['elapsed_seconds']}s "
                f"({(job_dir / 'output.png').stat().st_size} bytes)",
                flush=True,
            )


def worker_loop() -> None:
    while True:
        job_id = job_queue.get()
        try:
            run_job(job_id)
        except Exception as exc:  # pragma: no cover - keep worker alive
            with jobs_lock:
                job = jobs.get(job_id)
                if job:
                    job["status"] = "error"
                    job["error"] = f"Unexpected server error: {exc}"
                    job["finished_at"] = utc_now()
            print(f"[worker] error running {job_id}: {exc}", flush=True)
        finally:
            job_queue.task_done()


def ensure_worker() -> None:
    global worker_started
    with worker_lock:
        if not worker_started:
            t = threading.Thread(target=worker_loop, name="sd-worker", daemon=True)
            t.start()
            worker_started = True


def prune_old_jobs_locked() -> None:
    removable = [
        job_id
        for job_id, job in jobs.items()
        if job["status"] in ("done", "error")
    ]
    while len(jobs) > MAX_JOBS and removable:
        old_id = removable.pop(0)
        old_job = jobs.pop(old_id, None)
        if old_job:
            shutil.rmtree(old_job["job_dir"], ignore_errors=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def error_json(message: str, status: int = 400):
    return jsonify({"error": message}), status


def parse_int(value, default: int | None = None) -> int | None:
    if value is None or str(value).strip() == "":
        return default
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def parse_float(value, default: float) -> float | None:
    if value is None or str(value).strip() == "":
        return default
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def prepare_upload(stream, width: int, height: int, dest: Path) -> None:
    """Validate and center-crop an uploaded image to the requested size."""
    img = Image.open(io.BytesIO(stream.read()))
    img.load()
    img = ImageOps.exif_transpose(img)
    if img.mode == "RGBA":
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        img = background
    else:
        img = img.convert("RGB")
    img = ImageOps.fit(
        img,
        (width, height),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )
    img.save(dest, format="PNG")


def serialize_job(job: dict) -> dict:
    now = time.time()
    status = job["status"]
    if status == "running":
        elapsed = now - (job.get("started_ts") or now)
    elif status == "done" or status == "error":
        elapsed = job.get("elapsed_seconds", 0)
    else:
        elapsed = 0

    data = {
        "id": job["id"],
        "status": status,
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "elapsed_seconds": round(elapsed, 1),
        "prompt": job["prompt"],
        "params": job["params"],
        "has_image": job["has_image"],
        "model": MODEL_LABEL,
        "error": job.get("error"),
        "progress": None,
        "queue_position": None,
        "image_url": None,
    }
    if status == "queued":
        queued_ids = [jid for jid, j in jobs.items() if j["status"] == "queued"]
        if job["id"] in queued_ids:
            data["queue_position"] = queued_ids.index(job["id"]) + 1
    if status == "running":
        data["progress"] = read_progress(job["log_path"])
    if status == "done":
        data["image_url"] = f"/api/jobs/{job['id']}/image"
    return data


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.after_request
def add_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return send_from_directory(str(WEB_DIR), "index.html")


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/api/health")
def health():
    cli_ready = SD_CLI.is_file() and os.access(SD_CLI, os.X_OK)
    model_ready = MODEL_PATH.is_file()
    with jobs_lock:
        queued = sum(1 for j in jobs.values() if j["status"] == "queued")
        running = sum(1 for j in jobs.values() if j["status"] == "running")
    ok = cli_ready and model_ready
    payload = {
        "ok": ok,
        "model": MODEL_NAME,
        "cli_ready": cli_ready,
        "model_ready": model_ready,
        "queued": queued,
        "running": running,
    }
    return jsonify(payload), (200 if ok else 503)


@app.get("/api/config")
def config():
    return jsonify(
        {
            "model": MODEL_NAME,
            "model_label": MODEL_LABEL,
            "default_steps": DEFAULT_STEPS,
            "min_steps": MIN_STEPS,
            "max_steps": MAX_STEPS,
            "default_width": DEFAULT_WIDTH,
            "default_height": DEFAULT_HEIGHT,
            "sizes": list(ALLOWED_SIZES),
            "default_strength": DEFAULT_STRENGTH,
            "min_strength": MIN_STRENGTH,
            "max_strength": MAX_STRENGTH,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "supports_edit": True,
        }
    )


@app.post("/api/generate")
def generate():
    ensure_worker()

    prompt = (request.form.get("prompt") or "").strip()
    if not prompt:
        return error_json("Prompt is required.")
    if len(prompt) > MAX_PROMPT_CHARS:
        return error_json(f"Prompt is too long (max {MAX_PROMPT_CHARS} characters).")

    steps = parse_int(request.form.get("steps"), DEFAULT_STEPS)
    if steps is None or steps < MIN_STEPS or steps > MAX_STEPS:
        return error_json(f"steps must be an integer between {MIN_STEPS} and {MAX_STEPS}.")

    width = parse_int(request.form.get("width"), DEFAULT_WIDTH)
    height = parse_int(request.form.get("height"), DEFAULT_HEIGHT)
    if width not in ALLOWED_SIZES or height not in ALLOWED_SIZES:
        allowed = ", ".join(str(s) for s in ALLOWED_SIZES)
        return error_json(f"width/height must each be one of: {allowed}.")

    seed_raw = request.form.get("seed")
    seed = parse_int(seed_raw, -1)
    if seed is None:
        return error_json("seed must be an integer (-1 for random).")
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    elif seed > 2**31 - 1:
        return error_json("seed must be <= 2147483647.")

    upload = request.files.get("image")
    has_image = bool(upload and upload.filename)
    strength = parse_float(request.form.get("strength"), DEFAULT_STRENGTH)
    if strength is None:
        return error_json("strength must be a number between 0.10 and 1.00.")
    if has_image:
        if strength < MIN_STRENGTH or strength > MAX_STRENGTH:
            return error_json(
                f"strength must be between {MIN_STRENGTH:.2f} and {MAX_STRENGTH:.2f}."
            )
    else:
        strength = DEFAULT_STRENGTH

    with jobs_lock:
        queued_count = sum(1 for j in jobs.values() if j["status"] == "queued")
        if queued_count >= MAX_QUEUE:
            return error_json("The generation queue is full. Please try again shortly.", 429)

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        if has_image:
            raw = upload.stream.read()
            if not raw:
                shutil.rmtree(job_dir, ignore_errors=True)
                return error_json("Uploaded image is empty.")
            prepare_upload(io.BytesIO(raw), width, height, job_dir / "input.png")
    except (UnidentifiedImageError, OSError, ValueError):
        shutil.rmtree(job_dir, ignore_errors=True)
        return error_json("Uploaded file is not a valid image (use PNG, JPEG, or WebP).")
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    params = {
        "prompt": prompt,
        "steps": steps,
        "width": width,
        "height": height,
        "seed": seed,
        "strength": round(strength, 2) if has_image else None,
        "has_image": has_image,
    }
    job = {
        "id": job_id,
        "status": "queued",
        "created_at": utc_now(),
        "created_ts": time.time(),
        "started_at": None,
        "started_ts": None,
        "finished_at": None,
        "elapsed_seconds": 0.0,
        "prompt": prompt,
        "params": params,
        "has_image": has_image,
        "input_path": str(job_dir / "input.png") if has_image else None,
        "image_path": None,
        "log_path": str(job_dir / "sd-cli.log"),
        "job_dir": str(job_dir),
        "error": None,
    }
    with jobs_lock:
        jobs[job_id] = job
        prune_old_jobs_locked()
    job_queue.put(job_id)
    print(
        f"[job {job_id}] queued mode={'edit' if has_image else 'create'} "
        f"size={width}x{height} steps={steps} seed={seed} "
        f"strength={params['strength']}",
        flush=True,
    )
    return jsonify({"job_id": job_id, "status": "queued", "seed": seed}), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return error_json("Job not found.", 404)
        snapshot = dict(job)
        snapshot["params"] = dict(job["params"])
        # queue_position/progress need jobs dict; compute under lock for position
        data = serialize_job(job)
    return jsonify(data)


@app.get("/api/jobs/<job_id>/image")
def job_image(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return error_json("Job not found.", 404)
        status = job["status"]
        image_path = job.get("image_path")
    if status != "done" or not image_path:
        return error_json("Image is not ready.", 404)
    path = Path(image_path)
    if not path.is_file():
        return error_json("Image file is missing.", 404)
    return send_file(
        path,
        mimetype="image/png",
        as_attachment=False,
        download_name=f"genmypic_{job_id}.png",
        max_age=0,
    )


@app.get("/api/jobs/<job_id>/input")
def job_input_image(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or not job.get("input_path"):
            return error_json("Input image not found.", 404)
        input_path = job["input_path"]
    path = Path(input_path)
    if not path.is_file():
        return error_json("Input image not found.", 404)
    return send_file(path, mimetype="image/png", max_age=0)


@app.errorhandler(413)
def file_too_large(_err):
    return error_json(
        f"Uploaded file is too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        413,
    )


@app.errorhandler(404)
def not_found(_err):
    if request.path.startswith("/api/"):
        return error_json("Not found.", 404)
    return "Not found", 404


def main() -> None:
    ensure_worker()
    print("genmypic web UI starting", flush=True)
    print(f"  model: {MODEL_NAME} ({MODEL_LABEL})", flush=True)
    print(f"  model path: {MODEL_PATH} (exists={MODEL_PATH.is_file()})", flush=True)
    print(f"  sd-cli: {SD_CLI} (exists={SD_CLI.is_file()})", flush=True)
    print(
        f"  type={MODEL_TYPE!r} cfg={CFG_SCALE} sampler={SAMPLER} "
        f"scheduler={SCHEDULER!r} steps={DEFAULT_STEPS} "
        f"size={DEFAULT_WIDTH}x{DEFAULT_HEIGHT} threads={THREADS}",
        flush=True,
    )
    print(f"  work dir: {WORK_DIR}", flush=True)
    app.run(host="0.0.0.0", port=PORT, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
