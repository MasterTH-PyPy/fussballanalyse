#!/usr/bin/env bash
#
# run_match.sh — ein Spiel in einem Befehl analysieren.
#
# Beide Halbzeiten parallel (je eine GPU), danach Highlights je Halbzeit.
# Marken (ht_start/ht_end) müssen vorher gesetzt sein — einmalig z. B. mit:
#   python tracker_core.py --video spiel.mp4 --pick-marks --no-out
#
# Nutzung:
#   ./run_match.sh spiel.mp4 [spieler_pro_team] [gpu_hz1] [gpu_hz2]
# Beispiel:
#   ./run_match.sh spiel.mp4 9          # 9er-Jugend, GPU 0 + GPU 1
#   ./run_match.sh spiel.mp4 11 0 0     # nur eine GPU (beide Hälften nacheinander-artig)
#
set -euo pipefail

VIDEO="${1:?Nutzung: ./run_match.sh <video.mp4> [spieler_pro_team] [gpu_hz1] [gpu_hz2]}"
PPT="${2:-9}"
GPU1="${3:-0}"
GPU2="${4:-1}"
STEM="${VIDEO%.*}"

if [[ ! -f "$VIDEO" ]]; then echo "[Fehler] Video nicht gefunden: $VIDEO"; exit 1; fi

echo "[run_match] Analysiere '$VIDEO' (Format ${PPT}er) — HZ1 auf GPU ${GPU1}, HZ2 auf GPU ${GPU2}"
echo "[run_match] Fortschritt pro Halbzeit in ${STEM}_h1.log / ${STEM}_h2.log"

# Beide Halbzeiten parallel; Ausgabe je in ein Log (saubere Konsole statt vermischter Balken)
python tracker_core.py --video "$VIDEO" --half 1 --gpu-id "$GPU1" \
    --players-per-team "$PPT" --progress --no-preview > "${STEM}_h1.log" 2>&1 &
PID1=$!
python tracker_core.py --video "$VIDEO" --half 2 --gpu-id "$GPU2" \
    --players-per-team "$PPT" --progress --no-preview > "${STEM}_h2.log" 2>&1 &
PID2=$!

FAIL=0
wait "$PID1" || { echo "[Fehler] 1. Halbzeit fehlgeschlagen — siehe ${STEM}_h1.log"; FAIL=1; }
wait "$PID2" || { echo "[Fehler] 2. Halbzeit fehlgeschlagen — siehe ${STEM}_h2.log"; FAIL=1; }
[[ "$FAIL" -eq 1 ]] && exit 1

echo "[run_match] Analyse fertig. Filtere Highlights ..."
echo; echo "================= 1. HALBZEIT ================="
python events.py "${STEM}_h1_analysis.jsonl"
echo; echo "================= 2. HALBZEIT ================="
python events.py "${STEM}_h2_analysis.jsonl"

echo; echo "[run_match] Fertig."
echo "  Highlights: ${STEM}_h1_analysis_events.txt , ${STEM}_h2_analysis_events.txt"
