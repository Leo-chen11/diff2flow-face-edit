#!/usr/bin/env bash
# The whole AttDiff-GAN reproduction on one GPU (docs/attdiff_gan_reproduction.md), resumable: a rerun skips the
# finished steps and continues training / editing where it stopped.
#   1. prepare   CelebA-HQ 27,176 / 2,824 split, labels, test parsing masks        (scripts/attdiff_gan_prepare.py)
#   2. judge     ResNet-18 attribute classifier on the train split (the paper's Acc)  (scripts/train_attr_classifier.py)
#   3. check     DiffAE weights, encoder split, DiffAE classifier, split sizes     (train_attdiff_gan.py --check)
#   4. train     60 epochs, batch 16                                                (training/train_attdiff_gan.py)
#   5. smoke     16 test images per task, both guidance modes                       (scripts/attdiff_gan_edit.py)
#   6. edit      the whole test split
#   7. score     Tables II and III next to the paper's numbers                      (scripts/attdiff_gan_eval.py)
#
#   CELEBAMASK=~/data/CelebAMask-HQ PARTITION=~/data/list_eval_partition.txt nohup bash scripts/run_attdiff_gan.sh > attdiff_gan.log 2>&1 &
# Environment: CELEBAMASK, PARTITION (needed for step 1 only), DIFFAE_DIR (~/diffae, with checkpoints/),
#   DATA (./data/attdiff_celebahq), JUDGE (./data/attdiff_r18_judge.pth), RUN (./output/attdiff_gan/paper),
#   TRAIN_ARGS (extra training flags), EDIT_ARGS (extra editing flags, e.g. "--fp16"), STOP_AFTER (a step number),
#   WAIT (1: first wait until no other training / h-Edit run is going and the GPU is nearly empty)
#
# BASELINE=diffae: steps 1-3, then DiffAE's own editing on the same protocol at several scales (SCALES, default
#   "0.2 0.3 0.4 0.5"), scored (FID_REFS, default target_test) and compared with the DiffAE row of the paper's Table II at the paper's accuracy
#   (scripts/diffae_baseline_edit.py): the check that our split, judge and FID measure like the paper's.
#   Two launches (e.g. the baseline, then the main run) run one after the other (a lock file).
# Run it in this project's Python environment (e.g. conda activate sdflow).
set -uo pipefail
cd "$(dirname "$0")/.."
DIFFAE_DIR=${DIFFAE_DIR:-$HOME/diffae}
DATA=${DATA:-./data/attdiff_celebahq}
JUDGE=${JUDGE:-./data/attdiff_r18_judge.pth}
RUN=${RUN:-./output/attdiff_gan/paper}
TRAIN_ARGS=${TRAIN_ARGS:-}
EDIT_ARGS=${EDIT_ARGS:-}
STOP_AFTER=${STOP_AFTER:-7}
LOG=logs/attdiff_gan
mkdir -p "$LOG" "$RUN"
exec 9> "$LOG/.lock"
if ! flock -n 9; then
    echo "$(date '+%F %T') another run_attdiff_gan.sh is running: waiting for it" | tee -a "$LOG/status.txt"
    flock 9
fi
status() { echo "$(date '+%F %T') $*" | tee -a "$LOG/status.txt"; }
stop_if() { [ "$1" -ge "$STOP_AFTER" ] && { status "stopping after step $1 (STOP_AFTER=$STOP_AFTER)"; exit 0; }; return 0; }

# what can be checked without the GPU
fail=0
[ -f "$DIFFAE_DIR/model/unet_autoenc.py" ] || { echo "!! no DiffAE clone at $DIFFAE_DIR (git clone https://github.com/phizaz/diffae $DIFFAE_DIR)"; fail=1; }
for f in ffhq256_autoenc/last.ckpt ffhq256_autoenc_cls/last.ckpt; do
    [ -f "$DIFFAE_DIR/checkpoints/$f" ] || { echo "!! no $DIFFAE_DIR/checkpoints/$f (DiffAE README, Checkpoints)"; fail=1; }
done
if [ ! -f "$DATA/split.json" ]; then
    [ -n "${CELEBAMASK:-}" ] && [ -d "${CELEBAMASK:-/nonexistent}" ] || { echo "!! set CELEBAMASK to the CelebAMask-HQ folder"; fail=1; }
    [ -n "${PARTITION:-}" ] && [ -f "${PARTITION:-/nonexistent}" ] || { echo "!! set PARTITION to CelebA's list_eval_partition.txt (or .csv)"; fail=1; }
fi
python -c "import torchmetrics, torch_fidelity, scipy" 2>/dev/null || { echo "!! pip install torchmetrics torch-fidelity scipy"; fail=1; }
[ "$fail" = 1 ] && exit 1

if [ "${WAIT:-1}" = 1 ]; then
    while pgrep -f "train_sdflow|scripts/hedit_run.py|run_hedit_pipeline.sh" > /dev/null; do
        status "another training / h-Edit run is going: waiting"; sleep 600
    done
    if command -v nvidia-smi > /dev/null; then
        GPU_IDX=${CUDA_VISIBLE_DEVICES:-0}; GPU_IDX=${GPU_IDX%%,*}
        while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDX" | tr -d ' ') \
              && [ "${used:-0}" -gt "${MAX_USED_MB:-3000}" ]; do
            status "GPU $GPU_IDX has $used MiB in use: waiting"; sleep 600
        done
    fi
fi

if [ ! -f "$DATA/split.json" ]; then
    status "1/7 prepare the split"
    python -u -m scripts.attdiff_gan_prepare --celebamask_hq "$CELEBAMASK" --partition "$PARTITION" --out "$DATA" \
        > "$LOG/1_prepare.log" 2>&1 || { status "!! prepare failed, see $LOG/1_prepare.log"; exit 1; }
    status "   $(grep '^train' "$LOG/1_prepare.log")"
fi
stop_if 1

if [ ! -f "$JUDGE" ]; then
    status "2/7 ResNet-18 judge on the train split"
    python -u -m scripts.train_attr_classifier --backbone r18 --train_dir "$DATA/train" --val_dir "$DATA/test" \
        --out "$JUDGE" > "$LOG/2_judge.log" 2>&1 || { status "!! judge training failed, see $LOG/2_judge.log"; exit 1; }
    status "   $(grep -i 'acc' "$LOG/2_judge.log" | tail -n 1)"
fi
stop_if 2

COMMON="--data_root $DATA --diffae_dir $DIFFAE_DIR --out $RUN"
status "3/7 check"
python -u -m training.train_attdiff_gan $COMMON --check > "$LOG/3_check.log" 2>&1 \
    || { status "!! check failed, see $LOG/3_check.log"; exit 1; }
grep -q "check done (with a warning)" "$LOG/3_check.log" && { status "!! check warns, see $LOG/3_check.log"; exit 1; }
status "   $(grep 'DiffAE classifier' "$LOG/3_check.log")"
stop_if 3

if [ "${BASELINE:-}" = diffae ]; then
    SCALES=${SCALES:-0.2 0.3 0.4 0.5}
    BOUT=./output/attdiff_gan/diffae_baseline
    status "B1 DiffAE baseline edits, scales $SCALES (resumable)"
    python -u -m scripts.diffae_baseline_edit --data_root "$DATA" --diffae_dir "$DIFFAE_DIR" --scales $SCALES \
        --out "$BOUT" $EDIT_ARGS >> "$LOG/B1_diffae_edit.log" 2>&1 \
        || { status "!! DiffAE baseline editing stopped, see $LOG/B1_diffae_edit.log (rerun to continue)"; exit 1; }
    for ref in ${FID_REFS:-target_test}; do
        for s in $SCALES; do
            sd="$BOUT/s$(LC_NUMERIC=C printf '%g' "$s")"
            [ -f "$sd/scores_$ref.json" ] && [ "$sd/scores_$ref.json" -nt "$sd/latent" ] && continue
            status "B2 score $sd ($ref)"
            python -u -m scripts.attdiff_gan_eval --edits "$sd" --data_root "$DATA" --judge "$JUDGE" --method diffae \
                --fid_ref "$ref" > "$LOG/B2_score_$(basename "$sd")_$ref.log" 2>&1 || { status "!! scoring $sd failed"; exit 1; }
        done
        python -u -m scripts.diffae_baseline_edit --summarize --scales $SCALES --out "$BOUT" --fid_ref "$ref" \
            > "$LOG/B3_calibration_$ref.log" 2>&1 \
            && status "calibration: $BOUT/calibration_$ref.md" || { status "!! summary failed, see $LOG/B3_calibration_$ref.log"; exit 1; }
    done
    exit 0
fi

status "4/7 train (resumes from $RUN/last.pt)"
python -u -m training.train_attdiff_gan $COMMON $TRAIN_ARGS >> "$LOG/4_train.log" 2>&1 \
    || { status "!! training stopped, see $LOG/4_train.log (rerun this script to continue)"; exit 1; }
status "   $(tail -n 1 "$LOG/4_train.log")"
stop_if 4

status "5/7 smoke edit (16 images per task)"
python -u -m scripts.attdiff_gan_edit --run "$RUN" --limit 16 $EDIT_ARGS > "$LOG/5_smoke.log" 2>&1 \
    || { status "!! smoke edit failed, see $LOG/5_smoke.log"; exit 1; }
status "   $(grep 's per image' "$LOG/5_smoke.log" | tail -n 1)"
stop_if 5

status "6/7 edit the test split (resumable)"
python -u -m scripts.attdiff_gan_edit --run "$RUN" $EDIT_ARGS >> "$LOG/6_edit.log" 2>&1 \
    || { status "!! editing stopped, see $LOG/6_edit.log (rerun this script to continue)"; exit 1; }
EDITS=$(grep '^done: ' "$LOG/6_edit.log" | tail -n 1 | cut -d' ' -f2)
stop_if 6

status "7/7 score $EDITS"
FID_REF=${FID_REF:-target_test}
python -u -m scripts.attdiff_gan_eval --edits "$EDITS" --data_root "$DATA" --judge "$JUDGE" --fid_ref "$FID_REF" \
    > "$LOG/7_score.log" 2>&1 || { status "!! scoring failed, see $LOG/7_score.log"; exit 1; }
status "done: $EDITS/scores_$FID_REF.md"
