#!/usr/bin/env python3
"""
Génère UNE vidéo InfiniteTalk (une image + un audio → un MP4 qui parle) en soumettant un graphe à ComfyUI (127.0.0.1:8188).

Usage : generate.py --image IMG --audio AUDIO --out OUT.mp4 [--width 720] [--height 1280] [--smooth]

Graphe « InfiniteTalk Single » construit avec les nœuds de kijai/ComfyUI-WanVideoWrapper, d'après l'exemple officiel
example_workflows/wanvideo_2_1_14B_I2V_InfiniteTalk_example_03.json et les INPUT_TYPES des nœuds (lus le 2026-12-08).

Réglages FIXES (ne pas changer sans essai) :
- modèle Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ + LoRA lightx2v ; steps 4 (moins casse la synchronisation des lèvres) ;
  scheduler euler ; shift 3 ; audio_scale 1.0 ; colormatch mkl ; blockswap 10 (20 sur une carte de 24 Go) ;
  attention sageattn sur Blackwell, sdpa ailleurs (jamais SageAttention 3 ni torch.compile).
- nombre d'images aligné sur une fin de fenêtre (81 + 72k à 25 images/s), audio complété de silence jusque-là.
- interpolation RIFE x2 (25 → 50 images/s) seulement si le profil la demande (--smooth) et si la mémoire libre couvre 3 fois les images (marge 1,6) ;
  si le moteur tombe pendant l'interpolation, le même travail est rejoué sans elle.
Journal : « gen PROGRESSION images=<faites>/<total> » toutes les 30 s ; « gen DONE in Xs -> <chemin> » à la fin.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

COMFY = "http://127.0.0.1:8188"
WORKSPACE = os.environ.get("WORKSPACE", "/workspace")
COMFY_DIR = os.path.join(WORKSPACE, "ComfyUI")
FPS = 25
FIRST_WINDOW = 81
WINDOW_STEP = 72
COMFY_WAIT_SECONDS = 5400  # < 7 200 s, délai après lequel worker.py tue ce processus
PROGRESS_EVERY = 30
MIN_VRAM_GB = 20  # plancher physique : en dessous, le travail est refusé tout de suite
PROMPT = "a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp"
NEGATIVE = "bright tones, overexposed, static, blurred details, subtitles, worst quality, low quality, ugly, deformed"


def log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Calculs purs (testés par tests/test_scripts.py)
# ---------------------------------------------------------------------------

def aligned_frames(audio_seconds: float, fps: int = FPS) -> int:
    """Nombre d'images aligné sur une fin de fenêtre : 81 + 72k, au moins la durée de l'audio."""
    needed = max(1, math.ceil(audio_seconds * fps))
    if needed <= FIRST_WINDOW:
        return FIRST_WINDOW
    return FIRST_WINDOW + WINDOW_STEP * math.ceil((needed - FIRST_WINDOW) / WINDOW_STEP)


def windows_for(frames: int) -> int:
    return 1 + (frames - FIRST_WINDOW) // WINDOW_STEP


def frames_after_windows(done_windows: int, total_frames: int) -> int:
    if done_windows <= 0:
        return 0
    return min(total_frames, FIRST_WINDOW + WINDOW_STEP * (done_windows - 1))


def interpolation_fits(frames: int, width: int, height: int, free_bytes: int) -> bool:
    """RIFE x2 seulement si la mémoire libre couvre 3 fois les images du travail, avec une marge de 1,6."""
    frames_bytes = frames * width * height * 3 * 4  # images RVB en float32
    return free_bytes >= 3 * frames_bytes * 1.6


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------

def gpu_info() -> tuple[float, float]:
    """(mémoire GPU totale en Go, capacité de calcul ex. 12.0)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True,
    ).stdout.strip().splitlines()[0]
    total_mb, cap = [x.strip() for x in out.split(",")]
    return float(total_mb) / 1024, float(cap)


def available_ram_bytes() -> int:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def audio_seconds(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, timeout=60, check=True,
    ).stdout.strip()
    return float(out)


def pad_audio(src: str, dest: str, seconds: float) -> None:
    """Complète l'audio de silence jusqu'à `seconds` (sinon les lèvres décrochent à la fin).
    Garde la pleine qualité (48 kHz) : c'est la voix de la vidéo finale ; wav2vec rééchantillonne lui-même à 16 kHz."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", src, "-af", "apad", "-t", f"{seconds:.3f}", "-ar", "48000", "-ac", "1", dest],
        check=True, timeout=300,
    )


# ---------------------------------------------------------------------------
# ComfyUI
# ---------------------------------------------------------------------------

def http_json(method: str, path: str, body: dict | None = None, timeout: int = 30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{COMFY}{path}", data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw) if raw else None


def comfy_up() -> bool:
    try:
        http_json("GET", "/system_stats", timeout=5)
        return True
    except Exception:
        return False


def ensure_comfy(wait_seconds: int = 600) -> None:
    """ComfyUI répond, sinon on le relance (même commande que setup-prod.sh) et on attend."""
    if comfy_up():
        return
    log("gen ComfyUI ne répond pas : relance")
    py = os.path.join(WORKSPACE, "venv", "bin", "python")
    with open(os.path.join(WORKSPACE, "logs", "comfyui.log"), "ab") as out:
        subprocess.Popen([py, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--use-sage-attention"],
                         cwd=COMFY_DIR, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if comfy_up():
            return
        time.sleep(5)
    raise RuntimeError("ComfyUI ne redémarre pas")


def build_graph(image_name: str, audio_name: str, frames: int, width: int, height: int,
                attention: str, blocks_to_swap: int, interpolate: bool, prefix: str) -> dict:
    """Graphe ComfyUI au format API (identifiants de nœuds en chaînes, liens = [id, sortie])."""
    g: dict[str, dict] = {
        "vae": {"class_type": "WanVideoVAELoader", "inputs": {"model_name": "Wan2_1_VAE_bf16.safetensors", "precision": "bf16"}},
        "clipv": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "lora": {"class_type": "WanVideoLoraSelect", "inputs": {
            "lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "strength": 1.0,
            "low_mem_load": False, "merge_loras": False}},
        "swap": {"class_type": "WanVideoBlockSwap", "inputs": {
            "blocks_to_swap": blocks_to_swap, "offload_img_emb": False, "offload_txt_emb": False, "use_non_blocking": True,
            "vace_blocks_to_swap": 0, "prefetch_blocks": 1, "block_swap_debug": False}},
        "talk": {"class_type": "MultiTalkModelLoader", "inputs": {
            "model": "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"}},
        # Modèle déjà en fp8 « scaled » (KJ) : quantization laissée à « disabled », le chargeur reconnaît les poids.
        "model": {"class_type": "WanVideoModelLoader", "inputs": {
            "model": "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors", "base_precision": "fp16_fast",
            "quantization": "disabled", "load_device": "offload_device", "attention_mode": attention,
            "block_swap_args": ["swap", 0], "lora": ["lora", 0], "multitalk_model": ["talk", 0]}},
        "w2v": {"class_type": "Wav2VecModelLoader", "inputs": {
            "model": "wav2vec2-chinese-base_fp16.safetensors", "base_precision": "fp16", "load_device": "main_device"}},
        "audio": {"class_type": "LoadAudio", "inputs": {"audio": audio_name}},
        "embeds": {"class_type": "MultiTalkWav2VecEmbeds", "inputs": {
            "wav2vec_model": ["w2v", 0], "audio_1": ["audio", 0], "normalize_loudness": True, "num_frames": frames,
            "fps": float(FPS), "audio_scale": 1.0, "audio_cfg_scale": 1.0, "multi_audio_type": "para"}},
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "resize": {"class_type": "ImageResizeKJv2", "inputs": {
            "image": ["img", 0], "width": width, "height": height, "upscale_method": "lanczos", "keep_proportion": "crop",
            "pad_color": "0, 0, 0", "crop_position": "center", "divisible_by": 16, "device": "cpu"}},
        "clipenc": {"class_type": "WanVideoClipVisionEncode", "inputs": {
            "clip_vision": ["clipv", 0], "image_1": ["resize", 0], "strength_1": 1.0, "strength_2": 1.0, "crop": "center",
            "combine_embeds": "average", "force_offload": True, "tiles": 0, "ratio": 0.5}},
        "text": {"class_type": "WanVideoTextEncodeCached", "inputs": {
            "model_name": "umt5-xxl-enc-bf16.safetensors", "precision": "bf16", "positive_prompt": PROMPT,
            "negative_prompt": NEGATIVE, "quantization": "disabled", "use_disk_cache": False, "device": "gpu"}},
        "i2v": {"class_type": "WanVideoImageToVideoMultiTalk", "inputs": {
            "vae": ["vae", 0], "width": width, "height": height, "frame_window_size": FIRST_WINDOW, "motion_frame": 9,
            "force_offload": False, "colormatch": "mkl", "start_image": ["resize", 0], "tiled_vae": False,
            "clip_embeds": ["clipenc", 0], "mode": "infinitetalk", "output_path": ""}},
        "sampler": {"class_type": "WanVideoSampler", "inputs": {
            "model": ["model", 0], "image_embeds": ["i2v", 0], "text_embeds": ["text", 0], "multitalk_embeds": ["embeds", 0],
            "steps": 4, "cfg": 1.0, "shift": 3.0, "seed": 42, "force_offload": True, "scheduler": "euler",
            "riflex_freq_index": 0}},
        "frames": {"class_type": "WanVideoPassImagesFromSamples", "inputs": {"samples": ["sampler", 0]}},
    }
    images = ["frames", 0]
    rate = FPS
    if interpolate:
        g["rife"] = {"class_type": "RIFE VFI", "inputs": {
            "ckpt_name": "rife47.pth", "frames": images, "clear_cache_after_n_frames": 10, "multiplier": 2,
            "fast_mode": True, "ensemble": True, "scale_factor": 1.0,
            "dtype": "float32", "torch_compile": False, "batch_size": 1}}
        images = ["rife", 0]
        rate = FPS * 2
    g["save"] = {"class_type": "VHS_VideoCombine", "inputs": {
        "images": images, "audio": ["audio", 0], "frame_rate": rate, "loop_count": 0, "filename_prefix": prefix,
        "format": "video/h264-mp4", "pingpong": False, "save_output": True, "pix_fmt": "yuv420p", "crf": 19,
        "save_metadata": False, "trim_to_audio": False}}
    return g


def numeric_ids(graph: dict) -> tuple[dict, dict]:
    """Noms lisibles → identifiants numériques (ceux qu'utilise l'interface de ComfyUI, par prudence pour les nœuds)."""
    ids = {name: str(i + 1) for i, name in enumerate(graph)}
    out = {}
    for name, node in graph.items():
        inputs = {k: ([ids[v[0]], v[1]] if isinstance(v, list) and len(v) == 2 and v[0] in ids else v) for k, v in node["inputs"].items()}
        out[ids[name]] = {"class_type": node["class_type"], "inputs": inputs}
    return out, ids


async def run_graph(named_graph: dict, total_frames: int) -> dict:
    """Soumet le graphe, suit la progression par le websocket de ComfyUI, rend l'entrée d'historique."""
    import aiohttp  # fourni par les dépendances de ComfyUI

    graph, ids = numeric_ids(named_graph)
    sampler_id = ids["sampler"]
    client_id = uuid.uuid4().hex
    windows_done = 0
    last_report = 0.0
    error: str | None = None
    prompt_id = None
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(f"ws://127.0.0.1:8188/ws?clientId={client_id}", heartbeat=30) as ws:
            async with session.post(f"{COMFY}/prompt", json={"prompt": graph, "client_id": client_id}) as resp:
                body = await resp.json()
                if resp.status != 200 or "prompt_id" not in body:
                    raise RuntimeError(f"ComfyUI refuse le graphe : {json.dumps(body)[:1500]}")
                prompt_id = body["prompt_id"]
            deadline = time.time() + COMFY_WAIT_SECONDS
            while time.time() < deadline:
                try:
                    msg = await ws.receive(timeout=PROGRESS_EVERY)
                except asyncio.TimeoutError:
                    msg = None
                if msg is not None:
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        raise ConnectionError("connexion à ComfyUI perdue")
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        kind, d = data.get("type"), data.get("data", {})
                        if d.get("prompt_id") not in (None, prompt_id):
                            continue
                        if kind == "progress" and d.get("node") == sampler_id and d.get("value") == d.get("max"):
                            windows_done += 1  # une fenêtre d'échantillonnage terminée
                        elif kind == "execution_error":
                            error = f"{d.get('node_type')} : {d.get('exception_message', '')}".strip()
                            break
                        elif kind == "executing" and d.get("node") is None:
                            break  # fin du graphe
                if time.time() - last_report >= PROGRESS_EVERY:
                    last_report = time.time()
                    log(f"gen PROGRESSION images={frames_after_windows(windows_done, total_frames)}/{total_frames}")
            else:
                raise TimeoutError(f"ComfyUI n'a pas fini en {COMFY_WAIT_SECONDS} s")
    if error:
        raise RuntimeError(error)
    history = http_json("GET", f"/history/{prompt_id}")
    return history[prompt_id]


def output_file(entry: dict) -> str:
    for node_out in entry.get("outputs", {}).values():
        for item in node_out.get("gifs", []) + node_out.get("videos", []):
            if item.get("filename", "").endswith(".mp4"):
                return os.path.join(COMFY_DIR, item.get("type", "output"), item.get("subfolder", ""), item["filename"])
    raise RuntimeError("ComfyUI n'a rendu aucun MP4")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    # Réglage du profil : 50 images/s par interpolation RIFE. Sans lui, 25 images/s d'origine (plus rapide).
    parser.add_argument("--smooth", action="store_true")
    args = parser.parse_args()
    started = time.time()

    # Refus en 10 s si la carte est sous le plancher physique.
    vram_gb, compute_cap = gpu_info()
    if vram_gb < MIN_VRAM_GB:
        log(f"gen REFUS mémoire GPU {vram_gb:.1f} Go < plancher {MIN_VRAM_GB} Go")
        return 3
    attention = "sageattn" if compute_cap >= 12.0 else "sdpa"
    blocks_to_swap = 20 if vram_gb <= 25 else 10

    ensure_comfy()
    seconds = audio_seconds(args.audio)
    frames = aligned_frames(seconds)
    job = uuid.uuid4().hex[:12]
    input_dir = os.path.join(COMFY_DIR, "input")
    os.makedirs(input_dir, exist_ok=True)
    image_name = f"it_{job}{os.path.splitext(args.image)[1] or '.png'}"
    audio_name = f"it_{job}.wav"
    shutil.copyfile(args.image, os.path.join(input_dir, image_name))
    pad_audio(args.audio, os.path.join(input_dir, audio_name), frames / FPS)
    interpolate = args.smooth and interpolation_fits(frames, args.width, args.height, available_ram_bytes())
    log(f"gen START audio={seconds:.2f}s images={frames} fenetres={windows_for(frames)} attention={attention} "
        f"blockswap={blocks_to_swap} interpolation={'oui' if interpolate else 'non'}")

    try:
        try:
            entry = asyncio.run(run_graph(build_graph(image_name, audio_name, frames, args.width, args.height, attention,
                                                      blocks_to_swap, interpolate, f"it_{job}"), frames))
        except Exception as error:
            if not interpolate:
                raise
            # Le moteur est tombé (souvent pendant l'interpolation) : le même travail est rejoué SANS elle.
            log(f"gen REJEU sans interpolation après : {error}")
            ensure_comfy()
            entry = asyncio.run(run_graph(build_graph(image_name, audio_name, frames, args.width, args.height, attention,
                                                      blocks_to_swap, False, f"it_{job}_n"), frames))
        result = output_file(entry)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        shutil.move(result, args.out)
    finally:
        for name in (image_name, audio_name):
            try:
                os.remove(os.path.join(input_dir, name))
            except OSError:
                pass

    log(f"gen PROGRESSION images={frames}/{frames}")
    log(f"gen DONE in {time.time() - started:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # message court et lisible dans le journal du worker
        log(f"gen ERREUR {type(exc).__name__}: {exc}")
        sys.exit(1)
