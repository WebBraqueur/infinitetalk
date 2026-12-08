#!/usr/bin/env bash
# Point d'entrée de la machine GPU.
# 1. Petit serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (lecture des journaux à distance).
# 2. setup-prod.sh (environnement, modèles, ComfyUI local).
# 3. Boucle du worker (scripts Python : prochaine étape).
# Si ComfyUI ne démarre pas, la machine demande son propre arrêt au serveur MassContent (machine payée à la minute).
#
# Variables : APP_URL (adresse de MassContent), WORKER_SECRET (le seul secret donné à la machine),
# RUNPOD_POD_ID (posée par Runpod), HF_TOKEN (facultatif). Jamais écrites dans les journaux.
set -uo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
LOGS="$WORKSPACE/logs"
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$LOGS"

log() { echo "[boot $(date -u +%H:%M:%S)] $*" | tee -a "$LOGS/boot.log"; }

# Serveur de journaux : ne sert QUE /workspace/logs.
python3 -m http.server 8189 --bind 0.0.0.0 --directory "$LOGS" >>"$LOGS/http.log" 2>&1 &
log "journaux servis sur le port 8189"

request_stop() {
  local reason="$1"
  log "ARRÊT demandé : $reason"
  if [ -n "${APP_URL:-}" ] && [ -n "${WORKER_SECRET:-}" ]; then
    curl -fsS -m 20 -X POST "$APP_URL/api/gpu/stop-request" \
      -H "Content-Type: application/json" \
      -H "x-worker-secret: $WORKER_SECRET" \
      -d "{\"podId\":\"${RUNPOD_POD_ID:-inconnu}\",\"reason\":\"$reason\"}" >>"$LOGS/boot.log" 2>&1 \
      || log "demande d'arrêt non envoyée (serveur injoignable)"
  else
    log "APP_URL ou WORKER_SECRET absent : demande d'arrêt impossible"
  fi
}

if ! bash "$SCRIPTS/setup-prod.sh" >>"$LOGS/setup.log" 2>&1; then
  request_stop "setup-prod.sh en échec (ComfyUI ne démarre pas ou modèle manquant) : voir setup.log"
  sleep infinity
fi

WORKER="$SCRIPTS/../worker/worker.py"
while true; do
  if [ -f "$WORKER" ]; then
    log "worker : démarrage"
    /workspace/venv/bin/python "$WORKER" >>"$LOGS/worker.log" 2>&1
    log "worker : arrêté (code $?), relance dans 10 s"
  else
    log "worker : pas encore installé (worker/worker.py), nouvelle vérification dans 60 s"
    sleep 50
  fi
  sleep 10
done
