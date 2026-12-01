#!/usr/bin/env bash
# The whole h-Edit comparison on one machine, started now and run by itself once the GPU is free:
#   0. wait   until the stage-2 queue logs/stage2_ablation_<WAIT_TAG> (training + its curves) and any other
#             training have ended
#   1. export the scored faces (this project's environment): editing_curves --method images --images_export
#   2. smoke  h-Edit on the first entry of each attribute, the time per edit printed (h-Edit's environment)
#   3. full   h-Edit on every entry (resumable: a rerun of this script continues where it stopped)
#   4. score  h-Edit and our final model on the same faces (run_heldout_curves.sh, FACE_SET=consensus,
#             MAX_PER_ATTR=<CAP>): output/curves_consensus_cap<CAP>/{hedit,ours_nocr}_off500.csv
# The other methods' curves on the same subset are made where their files are (scripts/run_heldout_curves.sh
# with MAX_PER_ATTR=<CAP>); put all the CSVs in one folder and scripts/accuracy_ladder.py draws them together.
#
#   DRY_RUN=1 bash scripts/run_hedit_pipeline.sh          # the commands only
#   nohup bash scripts/run_hedit_pipeline.sh > hedit_pipeline.log 2>&1 &
# Environment: RUN STEP (our final model; default the final256 run at 130000), WAIT_TAG (final256; empty = no
#   wait), HEDIT_DIR (~/h-edit), IMAGES (./output/hedit), CAP (100), SENV (sdflow), HENV (edit_p2p),
#   STRENGTHS (the w_edit values, default hedit_run.py's), SCORE ("hedit ours_nocr")
#
# SOURCE=photo: the end-to-end check (docs/hedit_baseline.md, section 6) -- h-Edit gets the ORIGINAL photo
#   (same faces and directions) at a weak, the default and a strong strength (STRENGTHS default 3.5 7.5 15:
#   the input check and the end-to-end reading at three accuracies), into ./output/hedit_photo;
#   h-Edit and our model are scored against the photo (ID_REF=photo: output/curves_consensus_cap<CAP>_e2e/);
#   then scripts/e2e_table.py, when the main run's curves are there. It first waits for any other h-Edit
#   pipeline to end, so it can be queued behind the main one:
#     SOURCE=photo WAIT_TAG= nohup bash scripts/run_hedit_pipeline.sh > hedit_photo.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256}
STEP=${STEP:-130000}
WAIT_TAG=${WAIT_TAG-final256}
HEDIT_DIR=${HEDIT_DIR:-$HOME/h-edit}
SOURCE=${SOURCE:-recon}
CAP=${CAP:-100}
SENV=${SENV:-sdflow}
HENV=${HENV:-edit_p2p}
SCORE=${SCORE:-hedit ours_nocr}
if [ "$SOURCE" = photo ]; then
    IMAGES=${IMAGES:-./output/hedit_photo}; STRENGTHS=${STRENGTHS:-3.5 7.5 15}; LOG=logs/hedit_pipeline_photo; ID_REF=photo
else
    IMAGES=${IMAGES:-./output/hedit}; STRENGTHS=${STRENGTHS:-1.5 2.5 3.5 5 7.5 10 12.5 15}; LOG=logs/hedit_pipeline
    ID_REF=recon
fi
mkdir -p "$LOG"
status() {   # a dry run prints only: status.txt is the real run's record
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "$(date '+%F %T') $*"; else echo "$(date '+%F %T') $*" | tee -a "$LOG/status.txt"; fi
}

CONDA_SH="$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh"
[ -f "$CONDA_SH" ] || [ "${DRY_RUN:-0}" = 1 ] \
    || { echo "conda not found (no $CONDA_SH): run this from a shell where conda works"; exit 1; }
inenv() {   # inenv <env> <command...>: run in that conda environment
    local env=$1; shift
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "   [$env] $*"; return 0; fi
    # set +u: conda's activate / deactivate hooks read unset variables (e.g. CONDA_BACKUP_CXX of gxx_linux-64)
    ( set +u; source "$CONDA_SH" && conda activate "$env" && "$@" )
}

# checks that do not need the GPU, so a missing piece is found now and not after the wait
fail=0
[ -f "$RUN/save_models/prior-$(printf '%07d' "$STEP")" ] || [ -n "$WAIT_TAG" ] \
    || { echo "!! no checkpoint $RUN/save_models/prior-$(printf '%07d' "$STEP")"; fail=1; }
[ -f "$HEDIT_DIR/text-guided/inversion/p2p_h_edit.py" ] \
    || { echo "!! no h-Edit clone at $HEDIT_DIR (git clone https://github.com/nktoan/h-edit $HEDIT_DIR)"; fail=1; }
( set +u; source "$CONDA_SH" 2>/dev/null && conda env list | awk '{print $1}' | grep -qx "$HENV" ) \
    || { echo "!! no conda environment $HENV (h-Edit's text-guided/environment_p2p.yaml)"; fail=1; }
[ "$fail" = 1 ] && [ "${DRY_RUN:-0}" != 1 ] && exit 1

if [ -n "$WAIT_TAG" ] && [ "${DRY_RUN:-0}" != 1 ]; then
    status "waiting for logs/stage2_ablation_$WAIT_TAG and any training to end"
    while pgrep -f "logs/stage2_ablation_$WAIT_TAG" > /dev/null || pgrep -f "train_sdflow" > /dev/null; do
        sleep 600
    done
fi
if [ "${DRY_RUN:-0}" != 1 ]; then
    # another h-Edit pipeline (the main one, when this is the photo check) runs first
    while pgrep -f "scripts/run_hedit_pipeline.sh" | grep -vx "$$" > /dev/null || pgrep -f "scripts/hedit_run.py" > /dev/null; do
        status "another h-Edit pipeline is running: waiting"
        sleep 600
    done
fi
if [ "${DRY_RUN:-0}" != 1 ] && command -v nvidia-smi > /dev/null; then
    # and until the GPU is (nearly) empty: h-Edit holds SD v1.4 in fp32 and full 64x64 attention maps,
    # about 10-13 GB at its peak; anything else still on the card (an eval, another user) could make it run out
    GPU_IDX=${CUDA_VISIBLE_DEVICES:-0}; GPU_IDX=${GPU_IDX%%,*}
    while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_IDX" | tr -d ' ') \
          && [ "${used:-0}" -gt "${MAX_USED_MB:-3000}" ]; do
        status "GPU $GPU_IDX has $used MiB in use (> ${MAX_USED_MB:-3000}): waiting"
        sleep 600
    done
fi
if [ -n "$WAIT_TAG" ] && [ "${DRY_RUN:-0}" != 1 ]; then
    [ -f "$RUN/save_models/prior-$(printf '%07d' "$STEP")" ] \
        || { status "!! the queue ended but $RUN has no step $STEP checkpoint (training failed?): stopped"; exit 1; }
    grep -q "failed" "logs/stage2_ablation_$WAIT_TAG/status.txt" 2>/dev/null \
        && status "note: logs/stage2_ablation_$WAIT_TAG/status.txt reports a failure (continuing: the checkpoint exists)"
fi

status "1/4 export the faces ($CAP per attribute, consensus, held-out)"
inenv "$SENV" python -u -m scripts.editing_curves --checkpoint_dir "$RUN" --step "$STEP" \
    --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \
    --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr "$CAP" \
    --method images --images_export --images_source "$SOURCE" --images_dir "$IMAGES" > "$LOG/1_export.log" 2>&1 \
    || { status "!! export failed, see $LOG/1_export.log"; exit 1; }
[ "${DRY_RUN:-0}" = 1 ] || status "   $(grep '^exported' "$LOG/1_export.log")"

status "2/4 h-Edit smoke test (1 entry per attribute)"
inenv "$HENV" python -u scripts/hedit_run.py --hedit_dir "$HEDIT_DIR" --images_dir "$IMAGES" --save_recon \
    --strengths $STRENGTHS --per_attr 1 > "$LOG/2_smoke.log" 2>&1 \
    || { status "!! h-Edit smoke test failed, see $LOG/2_smoke.log"; exit 1; }
[ "${DRY_RUN:-0}" = 1 ] || status "   $(grep 's per edit' "$LOG/2_smoke.log" | tail -n 1)"

status "3/4 h-Edit on every entry"
inenv "$HENV" python -u scripts/hedit_run.py --hedit_dir "$HEDIT_DIR" --images_dir "$IMAGES" --save_recon \
    --strengths $STRENGTHS > "$LOG/3_full.log" 2>&1 \
    || { status "!! h-Edit failed, see $LOG/3_full.log (rerun this script to continue)"; exit 1; }
[ "${DRY_RUN:-0}" = 1 ] || status "   $(tail -n 1 "$LOG/3_full.log")"

status "4/4 score: $SCORE (consensus, first $CAP faces per attribute)"
inenv "$SENV" env RUN="$RUN" STEP="$STEP" FACE_SET=consensus MAX_PER_ATTR="$CAP" METHODS="$SCORE" ID_REF="$ID_REF" \
    HEDIT_DIR="$IMAGES" HEDIT_SCALES="0 $STRENGTHS" bash scripts/run_heldout_curves.sh > "$LOG/4_score.log" 2>&1 \
    || status "note: run_heldout_curves.sh returned an error, see $LOG/4_score.log"
A=output/curves_consensus_cap$CAP
if [ "$SOURCE" = photo ]; then
    if [ -f "$A/hedit_off500.csv" ]; then
        inenv "$SENV" python -m scripts.e2e_table --a "$A" --b "${A}_e2e" --strength $STRENGTHS > "$LOG/5_table.log" 2>&1 \
            && status "end-to-end table: ${A}_e2e/e2e_table.md" || status "note: e2e_table failed, see $LOG/5_table.log"
    else
        status "note: no $A/hedit_off500.csv yet (the main run): python -m scripts.e2e_table --a $A --b ${A}_e2e later"
    fi
    status "done: curves in ${A}_e2e/ (the other methods: run_heldout_curves.sh with MAX_PER_ATTR=$CAP ID_REF=photo)"
else
    status "done: curves in $A/ (the other methods: run_heldout_curves.sh with MAX_PER_ATTR=$CAP where their files are)"
fi
