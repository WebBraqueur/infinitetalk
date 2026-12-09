#!/usr/bin/env bash
# Préparation de la machine GPU InfiniteTalk. IDEMPOTENT : tout ce qui est déjà là est sauté.
#
#   IT_ENV_ONLY=1  → environnement seulement (utilisé au build de l'image) : ComfyUI, venv, nœuds, SageAttention,
#                    huggingface_hub. Aucun modèle, ComfyUI n'est pas démarré.
#   sinon          → environnement (vérifié), puis les 7 modèles (33 Go), puis ComfyUI sur 127.0.0.1:8188.
#
# Variables : HF_TOKEN (facultatif, repli huggingface_hub authentifié), WORKSPACE (défaut /workspace).
# Aucun secret n'est écrit dans ce fichier ni dans les journaux.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
COMFY="$WORKSPACE/ComfyUI"
VENV="$WORKSPACE/venv"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
LOGS="$WORKSPACE/logs"
mkdir -p "$LOGS"

log() { echo "[setup $(date -u +%H:%M:%S)] $*"; }

########## Environnement ##########
setup_env() {
  if [ ! -d "$COMFY/.git" ]; then
    log "ComfyUI : clonage"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY"
  else
    log "ComfyUI : déjà là"
  fi

  if [ ! -x "$PY" ]; then
    log "venv : création (--system-site-packages : réutilise le PyTorch de l'image)"
    python -m venv --system-site-packages "$VENV"
    "$PIP" install --upgrade pip wheel setuptools
  else
    log "venv : déjà là"
  fi

  if [ ! -f "$VENV/.comfy-requirements-ok" ]; then
    log "ComfyUI : dépendances"
    "$PIP" install -r "$COMFY/requirements.txt"
    touch "$VENV/.comfy-requirements-ok"
  fi

  local node dir
  for node in kijai/ComfyUI-WanVideoWrapper kijai/ComfyUI-KJNodes Kosinkadink/ComfyUI-VideoHelperSuite Fannovel16/ComfyUI-Frame-Interpolation; do
    dir="$COMFY/custom_nodes/${node#*/}"
    if [ ! -d "$dir/.git" ]; then
      log "nœud $node : clonage"
      git clone --depth 1 "https://github.com/$node" "$dir"
    fi
    if [ ! -f "$dir/.requirements-ok" ]; then
      # Frame-Interpolation : la version sans cupy (cupy dépend de la carte, inutile ici).
      if [ -f "$dir/requirements-no-cupy.txt" ]; then
        log "nœud $node : dépendances (sans cupy)"
        "$PIP" install -r "$dir/requirements-no-cupy.txt"
      elif [ -f "$dir/requirements.txt" ]; then
        log "nœud $node : dépendances"
        "$PIP" install -r "$dir/requirements.txt"
      fi
      touch "$dir/.requirements-ok"
    fi
  done

  if ! "$PY" -c "import huggingface_hub, hf_xet" 2>/dev/null; then
    log "huggingface_hub[cli,hf_xet] >= 0.32"
    "$PIP" install "huggingface_hub[cli,hf_xet]>=0.32"
  fi

  if ! "$PY" -c "import sageattention" 2>/dev/null; then
    log "SageAttention 2 : compilation pour l'architecture ${TORCH_CUDA_ARCH_LIST:-12.0}"
    local build="${WORKSPACE:?}/build"
    mkdir -p "$build"
    if [ ! -d "$build/SageAttention/.git" ]; then
      git clone --depth 1 https://github.com/thu-ml/SageAttention "$build/SageAttention"
    fi
    # Compilation sobre en mémoire : la machine de construction GitHub n'a que 16 Go (au-delà, elle s'effondre).
    (cd "$build/SageAttention" && TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" EXT_PARALLEL=1 \
      NVCC_APPEND_FLAGS="--threads 1" MAX_JOBS="${SAGE_MAX_JOBS:-2}" "$PIP" install --no-build-isolation .)
    rm -rf "${WORKSPACE:?}/build"
  fi

  # transformers 5 ne rend plus les couches intermédiaires de wav2vec2 que lit WanVideoWrapper (MultiTalk) :
  # l'audio n'est plus compris. On reste sur transformers 4.57.6, qui impose huggingface_hub < 1 ;
  # diffusers 0.37.1 est la dernière version compatible avec ce huggingface_hub (les suivantes exigent >= 1.32).
  if ! "$PY" -c "import transformers, diffusers, sys; sys.exit(0 if transformers.__version__ == '4.57.6' and diffusers.__version__ == '0.37.1' else 1)" 2>/dev/null; then
    log "transformers 4.57.6 + diffusers 0.37.1 (compatibles MultiTalk)"
    "$PIP" install "transformers==4.57.6" "diffusers==0.37.1"
  fi
  log "environnement : prêt"
}

########## Modèles ##########
# Un fichier est « présent » seulement s'il n'a pas de .aria2 à côté ET dépasse sa taille plancher
# (aria2c réserve la taille finale dès le début : la taille seule ne prouve rien).
present() {
  local file="$1" min_bytes="$2"
  [ -f "$file" ] && [ ! -f "$file.aria2" ] && [ "$(stat -c %s "$file")" -ge "$min_bytes" ]
}

GB=$((1024 * 1024 * 1024))
MB=$((1024 * 1024))

fetch() {
  local repo="$1" path="$2" dest_dir="$3" min_bytes="$4"
  local name="${path##*/}"
  local target="$COMFY/models/$dest_dir"
  mkdir -p "$target"
  if present "$target/$name" "$min_bytes"; then
    log "modèle $name : déjà là"
    return 0
  fi
  log "modèle $name : téléchargement (aria2c)"
  local auth=()
  if [ -n "${HF_TOKEN:-}" ]; then auth=(--header="Authorization: Bearer $HF_TOKEN"); fi
  if aria2c -x16 -s16 -c --console-log-level=warn --summary-interval=60 "${auth[@]}" \
       -d "$target" -o "$name" "https://huggingface.co/$repo/resolve/main/$path" \
     && present "$target/$name" "$min_bytes"; then
    log "modèle $name : OK"
    return 0
  fi
  log "modèle $name : repli huggingface_hub"
  rm -f "${target:?}/${name:?}" "${target:?}/${name:?}.aria2"
  REPO="$repo" FILE="$path" TARGET="$target" "$PY" - <<'PYEOF'
import os, shutil
from huggingface_hub import hf_hub_download
src = hf_hub_download(repo_id=os.environ["REPO"], filename=os.environ["FILE"], token=os.environ.get("HF_TOKEN") or None)
shutil.copyfile(src, os.path.join(os.environ["TARGET"], os.path.basename(os.environ["FILE"])))
PYEOF
  if ! present "$target/$name" "$min_bytes"; then
    log "modèle $name : ÉCHEC"
    return 1
  fi
  log "modèle $name : OK (repli)"
}

fetch_models() {
  fetch Kijai/WanVideo_comfy_fp8_scaled I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models $((14 * GB))
  fetch Kijai/WanVideo_comfy_fp8_scaled InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models/InfiniteTalk $((1 * GB))
  fetch Kijai/wav2vec2_safetensors wav2vec2-chinese-base_fp16.safetensors wav2vec2 $((100 * MB))
  fetch Kijai/WanVideo_comfy umt5-xxl-enc-bf16.safetensors text_encoders $((5 * GB))
  fetch Kijai/WanVideo_comfy Wan2_1_VAE_bf16.safetensors vae $((100 * MB))
  fetch Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/clip_vision/clip_vision_h.safetensors clip_vision $((1 * GB))
  fetch Kijai/WanVideo_comfy Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors loras $((100 * MB))
}

########## ComfyUI (local seulement, jamais exposé) ##########
start_comfy() {
  if curl -fs http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
    log "ComfyUI : déjà démarré"
    return 0
  fi
  log "ComfyUI : démarrage sur 127.0.0.1:8188"
  local pid i
  pushd "$COMFY" >/dev/null
  nohup "$PY" main.py --listen 127.0.0.1 --port 8188 --use-sage-attention >>"$LOGS/comfyui.log" 2>&1 &
  pid=$!
  popd >/dev/null
  for i in $(seq 1 120); do
    if curl -fs http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
      log "ComfyUI : prêt"
      return 0
    fi
    # ComfyUI planté : inutile d'attendre 10 minutes sur une machine payée à la minute.
    if ! kill -0 "$pid" 2>/dev/null; then
      log "ComfyUI : arrêté au démarrage (voir comfyui.log)"
      return 1
    fi
    sleep 5
  done
  log "ComfyUI : ne répond pas après 10 minutes"
  return 1
}

setup_env
if [ "${IT_ENV_ONLY:-0}" = "1" ]; then
  log "IT_ENV_ONLY=1 : environnement seulement, terminé"
  exit 0
fi
fetch_models
start_comfy
