#!/usr/bin/env bash
set -euo pipefail
cd "/scratch/earasteh/MCICA/Step 2"
ROOT="/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556"
FULL="$ROOT/full"
REPORT_DIR="/scratch/earasteh/MCICA/Step 2/Report"
TS="$(date +%Y%m%d_%H%M%S)"
PYTHONPATH=Code .venv/bin/python -u Code/rebuild_v2_report.py \
  --config "$ROOT/configs/liao_full_low_motion.json" \
  --output-root "$FULL" \
  --clean-derived
(
  cd "$FULL"
  pdflatex -interaction=nonstopmode -halt-on-error mcica_multisubject_v2_report.tex
  pdflatex -interaction=nonstopmode -halt-on-error mcica_multisubject_v2_report.tex
)
cp "$FULL/mcica_multisubject_v2_report.pdf" "$REPORT_DIR/MCICA_Step2_liao_faithful_baseline_full_10subjects_${TS}.pdf"
cp "$FULL/mcica_multisubject_v2_report.tex" "$REPORT_DIR/MCICA_Step2_liao_faithful_baseline_full_10subjects_${TS}.tex"
cp "$FULL/mcica_multisubject_v2_report.pdf" "$REPORT_DIR/MCICA_Step2_liao_faithful_baseline_full_10subjects_latest.pdf"
cp "$FULL/mcica_multisubject_v2_report.tex" "$REPORT_DIR/MCICA_Step2_liao_faithful_baseline_full_10subjects_latest.tex"
python - <<'PY'
import json, pathlib
p=pathlib.Path('/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/full/mcica_multisubject_v2_summary.json')
d=json.loads(p.read_text())
print('FINAL_N_SUBJECTS', d.get('n_subjects'))
print('FINAL_SUBJECTS', ','.join(d.get('subjects') or []))
PY
