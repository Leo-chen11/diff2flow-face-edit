#!/usr/bin/env bash
# The whole AttDiff-GAN reproduction in one command, with every decision taken by rules fixed in advance
# (scripts/attdiff_gan_report.py; docs/attdiff_gan_reproduction.md, section 9). Resumable: run it again after any
# stop and it continues; finished steps are skipped.
#
#   A  criteria   <root>/criteria.json written once, before any result
#   B  prepare + judge + check                        (run_attdiff_gan.sh, steps 1-3)
#   C  DiffAE calibration: scales extended automatically when the paper's accuracy is outside them (at most
#      2 extensions); both FID reference sets scored; the one matching the paper's DiffAE row is fixed in
#      <root>/protocol.json BEFORE AttDiff-GAN is scored. Gate: the judge must read real images well.
#   D  AttDiff-GAN: train + smoke edit; gate: the smoke edits must reach the target attribute (else stop:
#      training failed, nothing is tuned automatically); then the full edit and the scores
#   E  sensitivity (latent-guided, inference only): alpha 1.0, no mask, raw weights
#   F  EXTRA=1 only: retrained variants (target flip, seed 1)
#   G  <root>/REPORT.md (also written whenever the run stops at a gate)
#
#   CELEBAMASK="<CelebAMask-HQ>" PARTITION="<list_eval_partition.txt>" nohup bash scripts/run_attdiff_all.sh > attdiff_all.log 2>&1 &
# Environment: as run_attdiff_gan.sh (DIFFAE_DIR, DATA, JUDGE, EDIT_ARGS ...), SCALES (0.2 0.3 0.4 0.5), EXTRA (0)
# Progress: logs/attdiff_all/status.txt
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=./output/attdiff_gan
RUN=$ROOT/paper
BOUT=$ROOT/diffae_baseline
DATA=${DATA:-./data/attdiff_celebahq}
JUDGE=${JUDGE:-./data/attdiff_r18_judge.pth}
SCALES=${SCALES:-0.2 0.3 0.4 0.5}
LOG=logs/attdiff_all
mkdir -p "$LOG" "$ROOT"
exec 8> "$LOG/.lock"
flock -n 8 || { echo "another run_attdiff_all.sh is running"; exit 1; }
status() { echo "$(date '+%F %T') $*" | tee -a "$LOG/status.txt"; }
report() { python -m scripts.attdiff_gan_report report --root "$ROOT" > "$LOG/report.log" 2>&1; }
stop() { status "STOPPED: $*"; report; status "see $ROOT/REPORT.md and the logs named above"; exit 1; }
pipe() { env "$@" bash scripts/run_attdiff_gan.sh; }       # pipe VAR=value ... : one run_attdiff_gan.sh call
gpu_wait() {
    while pgrep -f "train_sdflow|scripts/hedit_run.py|run_hedit_pipeline.sh" > /dev/null; do
        status "another training / h-Edit run is going: waiting"; sleep 600
    done
    command -v nvidia-smi > /dev/null || return 0
    local idx=${CUDA_VISIBLE_DEVICES:-0}; idx=${idx%%,*}
    while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$idx" | tr -d ' ') \
          && [ "${used:-0}" -gt "${MAX_USED_MB:-3000}" ]; do
        status "GPU $idx has $used MiB in use: waiting"; sleep 600
    done
}

# A
python -m scripts.attdiff_gan_report init_criteria --root "$ROOT" | tee -a "$LOG/status.txt"

# B
status "B prepare / judge / check"
pipe STOP_AFTER=3 || stop "prepare / judge / check failed (logs/attdiff_gan/status.txt says which; e.g. a missing file or a DiffAE check warning)"

# C
for round in 0 1 2; do
    status "C DiffAE calibration, scales $SCALES"
    pipe BASELINE=diffae SCALES="$SCALES" FID_REFS="target_test all_test" \
        || stop "DiffAE baseline failed (logs/attdiff_gan/B*_*.log)"
    if [ "$round" = 0 ]; then
        first="$BOUT/s$(LC_NUMERIC=C printf '%g' "${SCALES%% *}")/scores_target_test.json"
        python -m scripts.attdiff_gan_report judge_gate --root "$ROOT" --scores "$first" | tee -a "$LOG/status.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || stop "the ResNet-18 judge reads real test images too poorly (logs/attdiff_gan/2_judge.log): Acc would not be comparable"
    fi
    more=$(python -m scripts.attdiff_gan_report extend_scales --root "$ROOT" --scales $SCALES)
    [ -z "$more" ] && break
    [ "$round" = 2 ] && { status "C the paper's accuracy is still outside our scales for some task: kept as reported"; break; }
    status "C the paper's accuracy lies outside the scales for some task: adding scales -> $more"
    SCALES=$more
done
REF=$(python -m scripts.attdiff_gan_report choose_ref --root "$ROOT")
[ -n "$REF" ] || stop "could not fix the FID reference set (calibration files in $BOUT)"
status "C FID reference set fixed: $REF ($(python -c "import json;print(json.load(open('$ROOT/protocol.json'))['why'])"))"

# D
status "D AttDiff-GAN: train + smoke"
pipe STOP_AFTER=5 FID_REF="$REF" RUN="$RUN" || stop "training or the smoke edit failed (logs/attdiff_gan/4_train.log, 5_smoke.log)"
SMOKE=$(grep '^done: ' logs/attdiff_gan/5_smoke.log | tail -n 1 | cut -d' ' -f2)
python -m scripts.attdiff_gan_eval --edits "$SMOKE" --data_root "$DATA" --judge "$JUDGE" --fid_ref "$REF" \
    --suffix _smoke > "$LOG/D_smoke_score.log" 2>&1 || stop "scoring the smoke edits failed ($LOG/D_smoke_score.log)"
python -m scripts.attdiff_gan_report smoke_gate --root "$ROOT" --scores "$SMOKE/scores_${REF}_smoke.json" | tee -a "$LOG/status.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop "the trained model does not reach the target attribute on the smoke edits: training failed (look at acc_trg in logs/attdiff_gan/4_train.log and the images in $SMOKE)"
status "D AttDiff-GAN: full edit + scores"
pipe FID_REF="$REF" RUN="$RUN" || stop "editing or scoring failed (logs/attdiff_gan/6_edit.log, 7_score.log)"
report; status "D main result in $ROOT/REPORT.md"

# E
for v in "a1:--alpha 1.0" "nomask:--no_mask" "raw:--which raw"; do
    name=${v%%:*}; flags=${v#*:}
    gpu_wait
    status "E sensitivity $name ($flags, latent-guided)"
    python -u -m scripts.attdiff_gan_edit --run "$RUN" --modes latent $flags ${EDIT_ARGS:-} >> "$LOG/E_$name.log" 2>&1 \
        || stop "sensitivity edit $name failed ($LOG/E_$name.log)"
    d=$(grep '^done: ' "$LOG/E_$name.log" | tail -n 1 | cut -d' ' -f2)
    python -m scripts.attdiff_gan_eval --edits "$d" --data_root "$DATA" --judge "$JUDGE" --fid_ref "$REF" \
        > "$LOG/E_${name}_score.log" 2>&1 || stop "scoring $d failed"
    report
done

# F
if [ "${EXTRA:-0}" = 1 ]; then
    for v in "flip:--target flip" "seed1:--seed 1"; do
        name=${v%%:*}; flags=${v#*:}
        status "F retrained variant $name ($flags)"
        pipe RUN="$ROOT/$name" TRAIN_ARGS="$flags" FID_REF="$REF" || stop "variant $name failed (logs/attdiff_gan/)"
        report
    done
fi

# G
report
status "ALL DONE: $ROOT/REPORT.md"
