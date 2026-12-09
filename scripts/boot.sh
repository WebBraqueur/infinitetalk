#!/usr/bin/env bash
# Point d'entrée de la machine GPU.
# 1. Petit serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (lecture des journaux à distance).
# 2. setup-prod.sh (environnement, modèles, ComfyUI local).
# 3. Boucle du worker (scripts/worker.py).
# Si ComfyUI ne démarre pas, la machine demande son propre arrêt au serveur MassContent (machine payée à la minute).
#
# Variables : MASSCONTENT_BASE_URL (adresse de MassContent), WORKER_SECRET (le seul secret donné à la machine),
# RUNPOD_POD_ID (RunPod) ou NOVITA_WORKER_NAME (Novita), HF_TOKEN (facultatif). Jamais écrites dans les journaux.
set -uo pipefail

# RunPod passe la commande de démarrage en ARGUMENTS de ce point d'entrée : on l'exécute (elle récupère les scripts
# les plus récents puis relance ce fichier sans argument). Sans ça, l'image tournerait toujours avec ses anciens scripts.
if [ "$#" -gt 0 ]; then
  exec "$@"
fi

WORKSPACE="${WORKSPACE:-/workspace}"
LOGS="$WORKSPACE/logs"
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
MACHINE_ID="${RUNPOD_POD_ID:-${NOVITA_WORKER_NAME:-inconnu}}"
mkdir -p "$LOGS"

log() { echo "[boot $(date -u +%H:%M:%S)] $*" | tee -a "$LOGS/boot.log"; }

# Serveur de journaux : ne sert QUE /workspace/logs.
python3 -m http.server 8189 --bind 0.0.0.0 --directory "$LOGS" >>"$LOGS/http.log" 2>&1 &
log "journaux servis sur le port 8189"

request_stop() {
  local reason="$1"
  log "ARRÊT demandé : $reason"
  if [ -n "${MASSCONTENT_BASE_URL:-}" ] && [ -n "${WORKER_SECRET:-}" ]; then
    curl -fsS -m 20 -X POST "${MASSCONTENT_BASE_URL%/}/api/workers/runpod/terminate" \
      -H "Content-Type: application/json" \
      -H "x-pipeline-secret: $WORKER_SECRET" \
      -d "{\"machineId\":\"$MACHINE_ID\",\"reason\":\"$reason\"}" >>"$LOGS/boot.log" 2>&1 \
      || log "demande d'arrêt non envoyée (serveur injoignable)"
  else
    log "MASSCONTENT_BASE_URL ou WORKER_SECRET absent : demande d'arrêt impossible"
  fi
}

if ! bash "$SCRIPTS/setup-prod.sh" >>"$LOGS/setup.log" 2>&1; then
  request_stop "setup-prod.sh en échec (ComfyUI ne démarre pas ou modèle manquant) : voir setup.log"
  sleep infinity
fi

WORKER="$SCRIPTS/worker.py"
while true; do
  /workspace/venv/bin/python "$WORKER" >>"$LOGS/worker.log" 2>&1
  code=$?
  # Code 0 = le worker a demandé l'arrêt de la machine (inactivité) : on n'insiste pas.
  if [ "$code" -eq 0 ]; then
    log "worker : arrêt demandé, en attente de l'extinction de la machine"
    sleep infinity
  fi
  log "worker : arrêté (code $code), relance dans 10 s"
  sleep 10
done
