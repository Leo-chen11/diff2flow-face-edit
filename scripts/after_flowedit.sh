#!/usr/bin/env bash
# Queue on the 3090: wait for the running Li et al. FlowEdit job (scripts/flowedit_run.py) to finish, resuming it if
# it stopped unfinished, then run MagicFace (scripts/magicface_run.py), then score both. Start it once, in the
# background, from the repository:
#
#   nohup bash scripts/after_flowedit.sh > after_flowedit.log 2>&1 &
#
# "Finished" is decided by flowedit_run.py itself: run with the same arguments, it reports
# "<n> face x attribute entries, 0 with images still to make" and exits without loading a model. While any
# flowedit_run.py process is alive (including its restart loop) this script only waits.
# Environment (defaults in brackets):
#   FE_ENV     conda env of flowedit_run.py [edit_p2p]
#   FE_ARGS    its arguments [the run's: --flowedit_dir ~/flow_edit --images_dir ./output/flowedit --save_recon
#              --strengths 1.5 2.5 3.5 5 7.5]
#   MF_ENV     conda env of magicface_run.py [magicface]
#   MF_DIR     the MagicFace clone with its downloaded files [~/MagicFace]
#   MF_IMAGES  MagicFace's images dir [./output/magicface]
#   MF_FACES   all: every Smiling face of the consensus set, exported here (the faces the main-table methods are
#              scored on, so the Smiling table compares everyone on the same faces) [all];
#              cap100: output/flowedit's 100 per attribute (the faces h-Edit / FlowEdit are scored on)
#   SCORE      1: score both afterwards with run_heldout_curves.sh in SCORE_ENV [1]
#   SCORE_ENV  env of the export and the scoring [sdflow]; RUN [output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_
#              from50k_long], STEP [130000]
#   POLL       seconds between checks [600]
set -u
cd "$(dirname "$0")/.."
FE_ENV=${FE_ENV:-edit_p2p}
FE_ARGS=${FE_ARGS:-"--flowedit_dir $HOME/flow_edit --images_dir ./output/flowedit --save_recon --strengths 1.5 2.5 3.5 5 7.5"}
MF_ENV=${MF_ENV:-magicface}
MF_DIR=${MF_DIR:-$HOME/MagicFace}
MF_IMAGES=${MF_IMAGES:-./output/magicface}
MF_FACES=${MF_FACES:-all}
RUN=${RUN:-output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long}
STEP=${STEP:-130000}
SCORE=${SCORE:-1}
SCORE_ENV=${SCORE_ENV:-sdflow}
POLL=${POLL:-600}
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
source "$(conda info --base)/etc/profile.d/conda.sh" || { log "no conda"; exit 1; }
# an environment's activate.d scripts may read unset variables (conda's binutils / compiler packages do): run
# activate and deactivate without set -u, and fail loudly if the environment did not activate
act() { set +u; conda activate "$1"; local rc=$?; set -u
        [ "$rc" = 0 ] && [ "${CONDA_DEFAULT_ENV:-}" = "$1" ] || { log "could not activate conda env $1"; exit 1; }; }
deact() { set +u; conda deactivate; set -u; }

# 1. FlowEdit: wait while it runs; when nothing runs, ask flowedit_run.py whether images are missing (it resumes
#    them if so), until it reports none
for attempt in 1 2 3 4 5 6; do
    while pgrep -f "python[0-9.]* .*scripts/flowedit_run\.py" > /dev/null; do
        log "FlowEdit still running ($(ls ./output/flowedit/edits/*/s*/*.png 2>/dev/null | wc -l) images so far)"
        sleep "$POLL"
    done
    sleep 60                                   # the GPU frees up
    log "FlowEdit not running: checking it (attempt $attempt)"
    act "$FE_ENV"
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 python -u scripts/flowedit_run.py $FE_ARGS 2>&1 \
        | tee -a flowedit_run.log | tee /tmp/after_flowedit_attempt.log | grep -v "^\s*$" | tail -3
    deact
    if grep -q ", 0 with images still to make" /tmp/after_flowedit_attempt.log; then
        log "FlowEdit complete"
        FE_DONE=1
        break
    fi
done
if [ -z "${FE_DONE:-}" ]; then
    log "FlowEdit still incomplete after 6 attempts: stopping here (MagicFace not started)"
    exit 1
fi

# 1b. score FlowEdit now, whatever happens to MagicFace (a CSV already there is kept)
if [ "$SCORE" = 1 ]; then
    act "$SCORE_ENV"
    log "scoring FlowEdit"
    RUN=$RUN STEP=$STEP FACE_SET=consensus MAX_PER_ATTR=100 METHODS="flowedit" \
        FLOWEDIT_SCALES="0 1.5 2.5 3.5 5 7.5" bash scripts/run_heldout_curves.sh
    deact
fi

# 2. MagicFace (Smiling entries only; resumable). Its faces: exported now (all), or output/flowedit's (cap100)
mkdir -p "$MF_IMAGES"
if [ ! -f "$MF_IMAGES/manifest.json" ]; then
    if [ "$MF_FACES" = cap100 ]; then
        cp ./output/flowedit/manifest.json "$MF_IMAGES/" && cp -r ./output/flowedit/sources "$MF_IMAGES/"
    else
        log "exporting every Smiling face of the consensus set"
        act "$SCORE_ENV"
        python -m scripts.editing_curves --checkpoint_dir "$RUN" --step "$STEP" \
            --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \
            --face_set consensus --sample_offset 500 --num_samples 500 --only_attrs 31 \
            --method images --images_export --images_dir "$MF_IMAGES" 2>&1 | tail -2
        deact
        [ -f "$MF_IMAGES/manifest.json" ] || { log "export failed"; exit 1; }
    fi
fi
log "MagicFace starting"
act "$MF_ENV"
python -u scripts/magicface_run.py --magicface_dir "$MF_DIR" --weights "$MF_DIR" --images_dir "$MF_IMAGES" --save_recon 2>&1 \
    | tee -a magicface_run.log | tee /tmp/after_magicface.log | grep -E "^done|entries|Error|error"
rc=${PIPESTATUS[0]}
deact
if [ "$rc" != 0 ] || ! grep -q "^done:" /tmp/after_magicface.log; then
    log "MagicFace failed (exit $rc): the end of magicface_run.log:"
    tail -5 /tmp/after_magicface.log
    exit 1
fi
log "MagicFace complete"

# 3. score MagicFace
if [ "$SCORE" = 1 ]; then
    act "$SCORE_ENV"
    log "scoring MagicFace"
    # all faces: the CSV lands in output/curves_consensus beside the main-table methods'; cap100: in _cap100
    if [ "$MF_FACES" = cap100 ]; then CAP=100; else CAP=; fi
    RUN=$RUN STEP=$STEP FACE_SET=consensus MAX_PER_ATTR=$CAP METHODS="magicface" MAGICFACE_DIR="$MF_IMAGES" \
        bash scripts/run_heldout_curves.sh
    deact
fi
log "all done"
