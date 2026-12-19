#!/usr/bin/env bash
# Usage: bash scripts/audit_dof_functionality.sh <run_dir> <step>
set -euo pipefail
run=${1:?Supply checkpoint directory}
step=${2:?Supply checkpoint step}
out="$run/dof_probes_s$step"
mkdir -p "$out"
runs=()
for probe in full zero_id shuffle_id base_half base_off attr_half attr_off; do
    python -m scripts.editing_curves --checkpoint_dir "$run" --step "$step" \
        --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \
        --method model --face_set consensus --sample_offset 0 --num_samples 200 --batch 4 \
        --scales 0.2 0.4 0.6 0.8 1.0 1.25 1.5 --dof_probe "$probe" --out_csv "$out/$probe.csv"
    runs+=(--run "$probe=$out/$probe.csv")
done
for judge in r50 r18; do
    python -m scripts.accuracy_ladder "${runs[@]}" --judge "$judge" --compact --out_dir "$out"
done
