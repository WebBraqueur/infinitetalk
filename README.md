# infinitetalk

Image GPU d'InfiniteTalk (ComfyUI + WanVideo + SageAttention 2 pour cartes Blackwell) utilisée par MassContent.

- `Dockerfile` : deux étages (construction avec compilateur CUDA, puis image finale légère). Aucun modèle ni secret dans l'image.
- `scripts/setup-prod.sh` : environnement, puis les 7 modèles (33 Go) depuis Hugging Face, puis ComfyUI sur `127.0.0.1:8188` (jamais exposé). Idempotent.
- `scripts/boot.sh` : point d'entrée ; journaux lisibles sur le port 8189 (uniquement `/workspace/logs`).
- `scripts/worker.py` : réclame les travaux à MassContent, lance `generate.py`, dépose le MP4 sur l'URL présignée, rend compte, demande l'arrêt de la machine après 10 min sans travail.
- `scripts/generate.py` : graphe InfiniteTalk Single soumis à ComfyUI (réglages fixes, fenêtres 81 + 72k, interpolation RIFE si la mémoire le permet).
- `tests/` : tests des calculs purs (`python -m unittest discover tests`).
- `.github/workflows/build-image.yml` : construit et pousse `ghcr.io/webbraqueur/infinitetalk-comfy:latest`.

Variables d'environnement de la machine : `MASSCONTENT_BASE_URL`, `WORKER_SECRET`, `HF_TOKEN` (facultatif), et facultativement
`IDLE_EXIT_SECONDS`, `HEARTBEAT_SECONDS`, `POLL_EMPTY_SECONDS`. Aucune clé RunPod ni identifiant AWS sur la machine.
