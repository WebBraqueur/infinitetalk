# infinitetalk

Image GPU d'InfiniteTalk (ComfyUI + WanVideo + SageAttention 2 pour cartes Blackwell) utilisée par MassContent.

- `Dockerfile` : deux étages (construction avec compilateur CUDA, puis image finale légère). Aucun modèle ni secret dans l'image.
- `scripts/setup-prod.sh` : environnement, puis les 7 modèles (33 Go) depuis Hugging Face, puis ComfyUI sur `127.0.0.1:8188` (jamais exposé). Idempotent.
- `scripts/boot.sh` : point d'entrée ; journaux lisibles sur le port 8189 (uniquement `/workspace/logs`).
- `.github/workflows/build-image.yml` : construit et pousse `ghcr.io/webbraqueur/infinitetalk-comfy:latest`.

Variables d'environnement de la machine : `APP_URL`, `WORKER_SECRET`, `HF_TOKEN` (facultatif). Rien d'autre.
