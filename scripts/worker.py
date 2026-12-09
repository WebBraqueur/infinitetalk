#!/usr/bin/env python3
"""
Worker de la machine GPU : réclame des travaux à MassContent, génère la vidéo (generate.py), la dépose, rend compte.

Variables reçues (aucune clé RunPod, aucun identifiant AWS sur la machine) :
- MASSCONTENT_BASE_URL : adresse publique du serveur MassContent.
- WORKER_SECRET        : le SEUL secret de la machine (en-tête x-pipeline-secret).
- IDLE_EXIT_SECONDS    : sans travail depuis ce temps → demande d'arrêt puis sortie (défaut 600).
- HEARTBEAT_SECONDS    : battement de progression pendant une génération (défaut 45).
- POLL_EMPTY_SECONDS   : attente quand il n'y a rien à faire (défaut 10).
- RUNPOD_POD_ID (RunPod) ou NOVITA_WORKER_NAME (Novita) : identifiant de la machine.

Routes du serveur : POST /api/workers/runpod/{claim, progress, complete, terminate}.
Délais étagés : generate.py attend ComfyUI 5 400 s au plus ; le worker le tue au-delà de 7 200 s.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque

BASE_URL = os.environ.get("MASSCONTENT_BASE_URL", "").rstrip("/")
SECRET = os.environ.get("WORKER_SECRET", "")
IDLE_EXIT_SECONDS = int(os.environ.get("IDLE_EXIT_SECONDS", "600"))
HEARTBEAT_SECONDS = int(os.environ.get("HEARTBEAT_SECONDS", "45"))
POLL_EMPTY_SECONDS = int(os.environ.get("POLL_EMPTY_SECONDS", "10"))
MACHINE_ID = os.environ.get("RUNPOD_POD_ID") or os.environ.get("NOVITA_WORKER_NAME") or "inconnu"
GENERATE_KILL_SECONDS = 7200  # > 5 400 s d'attente de ComfyUI dans generate.py
UPLOAD_ATTEMPTS = 4
UPLOAD_BUDGET_SECONDS = 960
HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.environ.get("WORKER_PYTHON", "/workspace/venv/bin/python")


def log(message: str) -> None:
    print(f"[worker {time.strftime('%H:%M:%S', time.gmtime())}] {message}", flush=True)


# ---------------------------------------------------------------------------
# Serveur MassContent
# ---------------------------------------------------------------------------

def api(path: str, body: dict, timeout: int = 30) -> dict | None:
    req = urllib.request.Request(
        f"{BASE_URL}{path}", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-pipeline-secret": SECRET},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw) if raw.strip() else None


def memory_status() -> dict:
    """Mémoire disponible envoyée au serveur (GPU libre et totale, RAM disponible), en mégaoctets."""
    status: dict = {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip().splitlines()[0]
        free, total = [int(x.strip()) for x in out.split(",")]
        status.update(gpuFreeMb=free, gpuTotalMb=total)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    status["ramAvailableMb"] = int(line.split()[1]) // 1024
    except OSError:
        pass
    return status


# ---------------------------------------------------------------------------
# Transferts
# ---------------------------------------------------------------------------

def download(url: str, dest: str) -> None:
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "600", "-o", dest, url], check=True)


def upload_should_retry(http_code: int, curl_exit: int) -> bool:
    """Rejouer sur erreur réseau (pas de code HTTP), 408, 429 et 5xx ; jamais sur un refus net (autre 4xx)."""
    if curl_exit != 0 and http_code == 0:
        return True
    return http_code in (408, 429) or 500 <= http_code <= 599


def upload_with_retry(path: str, url: str, run=subprocess.run, sleep=time.sleep, clock=time.monotonic) -> int:
    """Dépôt du MP4 par curl PUT sur l'URL présignée : 4 essais en 960 s au plus. Rend le code HTTP final."""
    started = clock()
    delays = [30, 90, 240]
    last = 0
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):
        remaining = UPLOAD_BUDGET_SECONDS - (clock() - started)
        if remaining <= 5:
            break
        result = run(
            ["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT", "-T", path,
             "-H", "Content-Type: video/mp4", "--max-time", str(int(min(600, remaining))), url],
            capture_output=True, text=True,
        )
        try:
            last = int((result.stdout or "0").strip() or 0)
        except ValueError:
            last = 0
        if 200 <= last < 300:
            return last
        if not upload_should_retry(last, result.returncode) or attempt == UPLOAD_ATTEMPTS:
            break
        wait = min(delays[attempt - 1], max(0, UPLOAD_BUDGET_SECONDS - (clock() - started) - 5))
        log(f"dépôt : essai {attempt} raté (HTTP {last or 'réseau'}), nouvel essai dans {wait:.0f} s")
        sleep(wait)
    raise RuntimeError(f"dépôt du MP4 refusé (HTTP {last or 'réseau'})")


def mp4_seconds(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
                         capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    return float(out)


def free_comfy_memory() -> None:
    """Après CHAQUE travail : ComfyUI décharge ses modèles et libère la mémoire."""
    try:
        req = urllib.request.Request("http://127.0.0.1:8188/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as error:
        log(f"libération de la mémoire de ComfyUI impossible : {error}")


# ---------------------------------------------------------------------------
# Un travail
# ---------------------------------------------------------------------------

def run_job(job: dict) -> None:
    job_id = job["jobId"]
    started = time.time()
    lines: deque[str] = deque(maxlen=50)
    progress = {"done": 0, "total": 0}
    stop = threading.Event()

    def heartbeat() -> None:
        last_done, last_time = 0, time.time()
        while not stop.wait(HEARTBEAT_SECONDS):
            now = time.time()
            rate = (progress["done"] - last_done) / max(1.0, now - last_time)
            last_done, last_time = progress["done"], now
            try:
                api("/api/workers/runpod/progress", {
                    "jobId": job_id, "machineId": MACHINE_ID, "framesDone": progress["done"], "framesTotal": progress["total"],
                    "framesPerSecond": round(rate, 3), "logTail": list(lines)})
            except Exception as error:
                log(f"battement non envoyé : {error}")

    with tempfile.TemporaryDirectory(prefix="job_") as tmp:
        image, audio, video = (os.path.join(tmp, n) for n in ("image.png", "audio.mp3", "video.mp4"))
        try:
            download(job["imageUrl"], image)
            download(job["audioUrl"], audio)
            beat = threading.Thread(target=heartbeat, daemon=True)
            beat.start()
            proc = subprocess.Popen(
                [PYTHON, os.path.join(HERE, "generate.py"), "--image", image, "--audio", audio, "--out", video,
                 "--width", str(job.get("width", 720)), "--height", str(job.get("height", 1280)),
                 *(["--smooth"] if job.get("smooth") else [])],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            killer = threading.Timer(GENERATE_KILL_SECONDS, proc.kill)
            killer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.rstrip()
                    lines.append(line)
                    print(line, flush=True)
                    if line.startswith("gen PROGRESSION images="):
                        done, total = line.split("=", 1)[1].split("/")
                        progress.update(done=int(done), total=int(total))
                code = proc.wait()
            finally:
                killer.cancel()
                stop.set()
            if code != 0:
                raise RuntimeError(f"generate.py en échec (code {code}) : {lines[-1] if lines else 'sans message'}")
            upload_with_retry(video, job["uploadUrl"])
            api("/api/workers/runpod/complete", {
                "jobId": job_id, "machineId": MACHINE_ID, "ok": True,
                "durationMs": int((time.time() - started) * 1000), "videoSeconds": mp4_seconds(video)})
            log(f"travail {job_id} : terminé en {time.time() - started:.0f} s")
        except Exception as error:
            stop.set()
            log(f"travail {job_id} : ÉCHEC {error}")
            try:
                api("/api/workers/runpod/complete", {
                    "jobId": job_id, "machineId": MACHINE_ID, "ok": False,
                    "durationMs": int((time.time() - started) * 1000), "error": str(error)[:2000], "logTail": list(lines)})
            except Exception as report_error:
                log(f"compte rendu d'échec non envoyé : {report_error}")
        finally:
            free_comfy_memory()


def idle_limit(answer: dict | None, worked: bool) -> int:
    """Délai d'inactivité avant l'arrêt : 10 min, ou moins (2 min) quand le serveur n'a plus rien en vue
    et que la machine a déjà fini un travail."""
    hint = (answer or {}).get("idleExitSeconds")
    if worked and isinstance(hint, (int, float)) and hint > 0:
        return min(IDLE_EXIT_SECONDS, int(hint))
    return IDLE_EXIT_SECONDS


def main() -> int:
    if not BASE_URL or not SECRET:
        log("MASSCONTENT_BASE_URL ou WORKER_SECRET absent : arrêt")
        return 2
    last_work = time.time()
    worked = False
    log(f"démarrage (machine {MACHINE_ID})")
    while True:
        try:
            job = api("/api/workers/runpod/claim", {"machineId": MACHINE_ID, **memory_status()})
        except Exception as error:
            log(f"réclamation impossible : {error}")
            job = None
        if job and job.get("jobId"):
            run_job(job)
            last_work = time.time()
            worked = True
            continue
        limit = idle_limit(job, worked)
        if time.time() - last_work >= limit:
            log(f"aucun travail depuis {limit} s : demande d'arrêt de la machine")
            try:
                api("/api/workers/runpod/terminate", {"machineId": MACHINE_ID, "reason": "inactive"})
            except Exception as error:
                log(f"demande d'arrêt non envoyée : {error}")
            return 0
        time.sleep(POLL_EMPTY_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
