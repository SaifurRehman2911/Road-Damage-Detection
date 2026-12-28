#!/usr/bin/env bash
# run_all.sh — End-to-end reproducible runner for Pakistani Road Damage Detection
# Usage:
#   ./run_all.sh phase1      # Collect, clean, deduplicate, anonymize, report
#   ./run_all.sh phase2      # Leak-free split, pseudo-label train, CVAT/Label Studio export, spot-check sheet
#   ./run_all.sh phase3      # After human label verification: E1 domain gap, E2 multi-seed fine-tune, optional E4
#   ./run_all.sh phase4      # Full evaluation, ONNX/TFLite benchmark, confusion matrix, FP/FN galleries, Grad-CAM
#   ./run_all.sh all         # Runs phase1 -> phase2 (pauses for human review if REVIEW_PENDING.txt exists) -> phase3 -> phase4

set -euo pipefail

STAGE="${1:-all}"
PY=".venv/Scripts/python.exe"
if [ ! -f "$PY" ]; then
  PY=".venv/bin/python"
fi

run_phase1() {
  echo "=== PHASE 1: DATA COLLECTION, CLEANING, DEDUP & PRIVACY ==="
  "$PY" scripts/01_collect_kartaview.py
  "$PY" scripts/02_collect_wikimedia.py
  "$PY" scripts/03_collect_open_datasets.py
  "$PY" scripts/04_extract_video_frames.py
  "$PY" scripts/05_clean_and_dedup.py
  "$PY" scripts/06_anonymize_privacy.py
  "$PY" scripts/07_dataset_stats.py
}

run_phase2() {
  echo "=== PHASE 2: GROUP SPLIT, PSEUDO-LABELING & MANUAL REVIEW PACKAGES ==="
  "$PY" scripts/00_setup_check.py
  "$PY" scripts/08_split_and_annotate.py
}

run_phase3() {
  echo "=== PHASE 3: MODEL DEVELOPMENT (E1, E2, E4) ==="
  "$PY" scripts/09_eval_e1_domain_gap.py
  "$PY" scripts/10_train_e2_finetune.py
  # Optional E4 lightweight comparison:
  "$PY" scripts/11_train_e4_lightweight.py
}

run_phase4() {
  echo "=== PHASE 4: EVALUATION, BENCHMARKING & ERROR ANALYSIS ==="
  "$PY" scripts/12_evaluate_and_analyze.py
}

case "$STAGE" in
  phase1) run_phase1 ;;
  phase2) run_phase2 ;;
  phase3) run_phase3 ;;
  phase4) run_phase4 ;;
  all)
    run_phase1
    run_phase2
    if [ -f "data/manual_review/REVIEW_PENDING.txt" ]; then
      echo ""
      echo "[STOP] Human manual review of val & test labels is required before Phase 3 & 4."
      echo "Review data/manual_review/, then run scripts/08b_import_verified_labels.py and ./run_all.sh phase3 && ./run_all.sh phase4"
      exit 0
    fi
    run_phase3
    run_phase4
    ;;
  *)
    echo "Unknown stage: $STAGE. Use phase1 | phase2 | phase3 | phase4 | all"
    exit 1
    ;;
esac
