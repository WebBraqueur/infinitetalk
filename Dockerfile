# syntax=docker/dockerfile:1
# Image GPU d'InfiniteTalk (ComfyUI + WanVideo) pour MassContent.
# AUCUN secret ni modèle dans l'image : les modèles (33 Go) sont téléchargés au démarrage de la machine
# par scripts/setup-prod.sh, et tout réglage arrive par variables d'environnement.

########## Étage 1 : construction (compilateur CUDA disponible) ##########
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="12.0" \
    PIP_NO_CACHE_DIR=1
# TORCH_CUDA_ARCH_LIST=12.0 : SageAttention 2 compilée pour les cartes Blackwell (RTX 5090, RTX PRO).

RUN apt-get update \
 && apt-get install -y --no-install-recommends git build-essential ninja-build \
 && rm -rf /var/lib/apt/lists/*

COPY scripts/setup-prod.sh /opt/infinitetalk/scripts/setup-prod.sh
# Mode « environnement seulement » : ComfyUI, venv, nœuds, SageAttention, huggingface_hub. Aucun modèle.
RUN IT_ENV_ONLY=1 bash /opt/infinitetalk/scripts/setup-prod.sh

# Vérification au build : l'image n'est jamais publiée sans ces deux bibliothèques.
RUN /workspace/venv/bin/python -c "import sageattention, hf_xet; print('sageattention et hf_xet : OK')"

########## Étage 2 : image finale (plus légère, sans compilateur) ##########
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ffmpeg aria2 wget curl libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
      gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /workspace /workspace
COPY scripts /opt/infinitetalk/scripts

# Si une bibliothèque système manque (OpenCV), le build échoue au lieu de publier une image cassée.
RUN /workspace/venv/bin/python -c "import cv2; print('cv2', cv2.__version__)"
# Triton (utilisé par ComfyUI) compile un petit module C au démarrage : sans compilateur, ComfyUI plante.
RUN gcc --version | head -1
# Les bibliothèques importées par WanVideoWrapper doivent se charger ensemble (sinon ses nœuds manquent dans ComfyUI).
RUN /workspace/venv/bin/python -c "import diffusers.configuration_utils, transformers, peft, accelerate; print('transformers', transformers.__version__)"

EXPOSE 8189
ENTRYPOINT ["bash", "/opt/infinitetalk/scripts/boot.sh"]
