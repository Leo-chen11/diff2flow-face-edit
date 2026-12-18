#!/usr/bin/env bash
# The no-retraining checks on one trained run, one after the other on one GPU. Waits first until no
# training or curve scoring is running (another queue's scoring included), then:
#
#   1. handoff  flow alone (--bank_mode prior) at the saved steps of the handoff window and the end,
#               development faces (offset 0, 200), one strength: how fast each attribute's flow learns
#               while the bank hands over. Decides, with nohandoff, whether an adaptive handoff can help.
#   2. replace  the whole run at 130k with --bank_mode replace (bank directions + orthogonal flow
#               residual) instead of the flow alone: does keeping the decomposition at inference help?
#   3. idp      the run at 130k with the identity-gradient projection (--id_project_gamma $GAMMA),
#               after a 50-face timing check against gamma 0 (docs/id_gradient_projection.md).
#
# 2 and 3 use the held-out consensus faces and the strengths of the run's own curve
# (curves_model_s130000_off500_crnone_consensus.csv, made by scripts/launch_stage2_ablation.sh), so
# each is compared with that curve at matched accuracy: same checkpoint, faces and strengths.
#
#   nohup bash scripts/queue_inference_checks.sh > inference_checks.log 2>&1 &
# Environment:
#   RUN    the run (default: final256)        STEPS  handoff steps (default "55000 60000 65000 70000 130000")
#   GAMMA  projection strength (default 0.5)  CHECKS which of handoff replace idp (default all three)
#   OUT    default output/inference_checks
set -u
cd "$(dirname "$0")/.."
RUN=${RUN:-output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256}
STEPS=${STEPS:-55000 60000 65000 70000 130000}
GAMMA=${GAMMA:-0.5}
CHECKS=${CHECKS:-handoff replace idp}
OUT=${OUT:-output/inference_checks}
SCALES="0.2 0.4 0.6 0.8 1.0 1.25 1.5"
J="--independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --method model"
H="--face_set consensus --sample_offset 500 --num_samples 500 --scales $SCALES"
mkdir -p "$OUT"
REF=$RUN/curves_model_s130000_off500_crnone_consensus.csv
[ -f "$REF" ] || echo "note: no $REF -- the run's own curve, the reference for replace / idp"

while pgrep -f "train_sdflow" > /dev/null || pgrep -f "scripts.editing_curves" > /dev/null; do
    echo "$(date '+%F %T') waiting: a training or curve scoring is running"; sleep 300
done
echo "$(date '+%F %T') GPU free: starting ($CHECKS)"

for c in $CHECKS; do
    case $c in
        handoff)
            for S in $STEPS; do
                f=$(printf '%s/save_models/prior-%07d' "$RUN" "$S")
                [ -e "$f" ] || { echo "-- handoff: no checkpoint $f, skipped"; continue; }
                echo "== handoff step $S  $(date '+%T')"
                python -u -m scripts.editing_curves --checkpoint_dir "$RUN" --step "$S" $J --bank_mode prior \
                    --face_set consensus --sample_offset 0 --num_samples 200 --scales 1.0 \
                    --out_csv "$OUT/handoff_flowonly_s$S.csv" > "$OUT/handoff_flowonly_s$S.log" 2>&1 \
                    || echo "!! handoff step $S failed: $OUT/handoff_flowonly_s$S.log"
            done
            python - "$OUT" <<'EOF'
import csv, glob, os, sys
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'handoff_flowonly_s*.csv')),
                key=lambda p: int(p.rsplit('_s', 1)[1][:-4])):
    r = {x['attribute']: x for x in csv.DictReader(open(f))}
    rows.append((f.rsplit('_s', 1)[1][:-4], r))
attrs = ['Eyeglasses', 'Male', 'Young', 'Smiling', 'Bangs']
lines = ['# Flow alone (--bank_mode prior), development faces, strength 1.0', '',
         'R50 success % / ArcFace per attribute at each saved step.', '',
         '| step | ' + ' | '.join(attrs) + ' |', '|---|' + '---|' * len(attrs)]
for step, r in rows:
    cells = [f"{float(r[a]['target_success']) * 100:.1f} / {float(r[a]['id_arc']):.3f}" if a in r else '--'
             for a in attrs]
    lines.append(f'| {step} | ' + ' | '.join(cells) + ' |')
open(os.path.join(sys.argv[1], 'handoff_flowonly.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
EOF
            ;;
        replace)
            echo "== replace  $(date '+%T')"
            python -u -m scripts.editing_curves --checkpoint_dir "$RUN" --step 130000 $J $H --bank_mode replace \
                --out_csv "$OUT/replace_consensus.csv" > "$OUT/replace_consensus.log" 2>&1 \
                || echo "!! replace failed: $OUT/replace_consensus.log"
            ;;
        idp)
            for g in 0 "$GAMMA"; do      # timing: 50 faces, one strength
                s0=$(date +%s)
                python -u -m scripts.editing_curves --checkpoint_dir "$RUN" --step 130000 $J --face_set consensus \
                    --sample_offset 500 --num_samples 50 --scales 1.0 --id_project_gamma "$g" \
                    --out_csv "$OUT/idp_timing_g$g.csv" > "$OUT/idp_timing_g$g.log" 2>&1 \
                    || echo "!! idp timing gamma $g failed: $OUT/idp_timing_g$g.log"
                echo "   timing gamma $g: $(( $(date +%s) - s0 )) s for 50 faces x 1 strength" | tee -a "$OUT/idp_timing.txt"
            done
            echo "== idp gamma $GAMMA  $(date '+%T')"
            python -u -m scripts.editing_curves --checkpoint_dir "$RUN" --step 130000 $J $H --id_project_gamma "$GAMMA" \
                --out_csv "$OUT/idp${GAMMA}_consensus.csv" > "$OUT/idp${GAMMA}_consensus.log" 2>&1 \
                || echo "!! idp failed: $OUT/idp${GAMMA}_consensus.log"
            ;;
        *) echo "!! unknown check $c" ;;
    esac
done

# every curve made here against the run's own, at matched R50 and r18 accuracy
RUNS=(--run "Run=$REF")
[ -f "$OUT/replace_consensus.csv" ] && RUNS+=(--run "replace=$OUT/replace_consensus.csv")
[ -f "$OUT/idp${GAMMA}_consensus.csv" ] && RUNS+=(--run "IDP$GAMMA=$OUT/idp${GAMMA}_consensus.csv")
if [ -f "$REF" ] && [ ${#RUNS[@]} -gt 2 ]; then
    for j in r50 r18; do
        python -m scripts.accuracy_ladder "${RUNS[@]}" --judge $j --targets 40 50 60 70 80 90 95 --compact \
            --out_dir "$OUT/ladder" > /dev/null 2>&1 && echo "ladder: $OUT/ladder/ladder_${j}_all_arcface.md"
    done
fi
echo "$(date '+%F %T') done: $OUT"
