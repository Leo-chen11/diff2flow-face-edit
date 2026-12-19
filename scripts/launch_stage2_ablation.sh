#!/usr/bin/env bash
# Stage-2 ablations of the final model. Each arm re-runs STAGE 2 -- resumed from the same stage-1
# checkpoint, with exactly the final run's flags (its config.json) -- with ONE thing removed, then
# scores it on the held-out faces with scripts/editing_curves.py (the protocol of the paper's tables).
#
#   ctrl      the final run's own flags: the control, or with SEED=<n> a seed repeat of stage 2
#             (stage 1 is not repeated)
#   nodds     --no-use_diffusion_guidance        (frozen Stable Diffusion DDS: Young and Male)
#   noclip    --no-use_clip_prompt_loss          (CLIP directional prompt loss)
#   noloc     --local_region_loss_weight 0 and --no-local_region_head (both locality losses)
#   nohead    --no-local_region_head only        (the head locality, added on top of the eyeglasses one)
#   oneteach  r34 alone: no ConvNeXt second teacher, teacher_combine mean
#   idcont    continuous ID loss (1 - cos) instead of the hinge
#   orth      --lag_reg_weight 20: turns on the dof field's orthogonality penalty between its attribute
#             and base velocities (lag_reg = 0.005 * mean|cos(v_attr, v_base)| for dof, so 0.1 * that);
#             the final run has it at 0, i.e. the two velocity nets are only summed (only via ARMS)
#   nomakeup  --coupled_targets 20-:36-,18-,34- --coupled_target_weight 0.6: a male->female edit must
#             keep Wearing_Lipstick (36), Heavy_Makeup (18) and Wearing_Earrings (34) below 0.3 on the
#             r34 teacher. The renders of the final run show male->female done mostly as red lipstick,
#             pale skin and earrings -- which R50 accepts and the CelebA r18 often does not (only via ARMS)
#   ot        transport regularizer of the CNF (RNODE): --transport_kinetic_weight 0.01
#             --transport_jacobian_weight 0.01 -- straighter, smoother conditional transport; logs
#             transport_kinetic / transport_jacobian / nfe_encode / nfe_decode (only via ARMS)
#   ot_hi     the same at 0.1 / 0.1                                         (only via ARMS)
#   ot_attr   the transport regularizer on the ATTRIBUTE part of the dof field only
#             (--transport_target attr, 0.01 / 0.01): the part an edit comes from, with the base part
#             (the density model) left free -- against ot, the same terms on the whole field (only via ARMS)
#   ot_attr_hi  the same at 0.1 / 0.1                                       (only via ARMS)
#   nopres    --preserve_attr_weight 0: the attribute-preservation loss (the other 4 attributes, read by
#             the teachers on y vs on the reconstruction) is gone; the target loss stays
#   noid      --id_loss_weight 0: no identity loss at all (idcont only swaps the hinge for 1 - cos)
#   randsample  --attribute_sampling random: each step's attribute drawn at random instead of the
#             round-robin; this also turns off the score-balanced sampler (it needs cycle)
#   noprior   --bank_prior_weight 0: the bank still hands the edit over to the flow (the output
#             anneal), but the cosine-hinge prior that pulls the flow's edit toward the bank's
#             directions is gone -- separates the two halves of the annealed linear teacher
# and, not removals but the fixes the final run left off (train_sdflow.py prints them at startup
# under KNOWN ISSUES LEFT ON; only via ARMS):
#   bangsclip   --clip_prompt_bangs: Bangs gets its own CLIP prompt pair instead of the generic one,
#               whose sign pushes a Bangs REMOVAL toward "a distorted face photo"
#   dircond     --target_direction_from_cond: the target / CLIP / DDS losses follow the direction
#               the flow was given
#   truedilate  --local_region_true_dilate: the add-eyeglasses mask grown, not blurred
#   fixes       the three together
# and the improvement candidates that add no loss term (only via ARMS):
#   teachdir    --train_edit_direction teacher: each training edit goes the way the r34 teacher reads
#               the photo, not the way the flow's own conditioner reads it (the control of trcr)
#   trcr        teachdir + --train_consistent_reading 0.1: the inference reading rule in training, so
#               the flow learns the edits whose source its conditioner misreads instead of only being
#               corrected at inference; score it with and without CR (CR= for none)
#   vercr       --train_edit_direction verified --train_consistent_reading 0.1: the conditioner keeps
#               deciding each edit's direction; only where it is SHOWN wrong (both teachers read the photo
#               clearly on one side, the precomputed r34 agrees, the conditioner is on the other side) the
#               edit takes the teachers' direction and the reading rule. Its control is dircond (the
#               losses follow the edit's direction, nothing corrected)
#   recon       --conditioner_input recon --target_src_from_recon: the conditioner reads the attributes off
#               the reconstruction G(latent) (the face the flow edits), distilled from the r34 teacher's
#               reading of that reconstruction; the target loss also starts from the reconstruction
#   layeremb    --velocity_layer_embed: the W+ row index enters the velocity nets' hyper-network like t
#               does (a learned per-row offset on every layer's gate logit and bias, zero at init, so the
#               resumed model is bit-identical at its first step). Check first that the edits really are
#               row-blind: scripts/layer_profile.py
#   nodds_noclip / nodds_noloc / nodds_noprior   the frozen-Stable-Diffusion term removed AND one more
#               (CLIP prompt / both locality losses / the bank prior): for a machine where the control
#               does not fit, the pruning goes one term at a time on top of nodds
#   nodds_none  all four candidate terms removed at once (nodds + noclip + noloc + noprior)
#   custom      any combination: CUSTOM_SETS="key=value key=value" (only via ARMS). The check that
#               terms which each showed no effect alone can ALL go at once, e.g.
#               ARMS=custom CUSTOM_SETS="use_diffusion_guidance=false use_clip_prompt_loss=false local_region_head=false"
#               (give each combination its own TAG: the run is named <run>_abl_custom<TAG>)
#
# The term is removed from the resume step on: the first stage's steps still had it. Stage 2 is where
# the edit moves from the direction bank to the flow, so it is the phase these terms shape the flow in;
# a full-chain ablation (stage 1 too) is scripts/launch_chain_fix.sh with S1_SETS / S2_SETS.
# velocity_field (dof -> original) is NOT an arm here: the checkpoints do not load into the other
# architecture, so it needs the full chain.
#
#   bash scripts/launch_stage2_ablation.sh <final stage-2 run dir> "<gpu ids>"
#   bash scripts/launch_stage2_ablation.sh output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long "0 1"
#
# ARM@SEED runs that arm with its own seed (nodds@2: run nodds_s2), so one call can queue the same arm
# under two seeds; plain ARM keeps the run's seed (or SEED=).
#
# Arms are dealt round-robin to the GPUs; arms sharing a GPU run one after the other (the next one
# starts when the previous finished, or failed). Everything runs
# in the background; logs in logs/stage2_ablation<TAG>/, runs named <run>_abl_<arm><TAG>.
# Environment:
#   ARMS="<arm> ..."     pick the arms (default: all but ctrl)
#   TAG=<suffix>         appended to every run name and the log directory
#   EXTRA_SETS="k=v ..." set these keys in EVERY arm, e.g. EXTRA_SETS="batch=16" (also in the control: a
#                        run with another batch size is not comparable with one trained with the
#                        config's; give it its own TAG)
#   SEED=<n>             overrides the run's --seed
#   RESUME_DIR=<dir>     the stage-1 run dir to resume from, when the config.json's own resume_dir
#                        (an absolute path of the machine it was trained on) does not exist here
#   R50=<path>           the R50 judge (default ./data/r50_celebahq_eval.pth)
#   SCALES="..."         edit strengths of the curves (default 0.2 0.4 0.6 0.8 1.0 1.25 1.5)
#   OFFSET / NUM         held-out faces: skip the first OFFSET (default 500), score NUM (default 500)
#   CR=<margin>          --consistent_reading of the curves (default none: the evaluation uses no reading
#                        rule; CR=0.1 for the old curves). The CSV name ends in _cr<margin> (_crnone without), so
#                        curves made with and without it never overwrite each other -- compare an arm only with
#                        a control scored the same way
#   FACE_SETS="..."      the face sets the curves are scored on (default "direction consensus": both; the
#                        consensus CSV ends in _consensus)
#   WAIT_TAG=<tag>       start only once the queue logs/stage2_ablation_<tag> (its training and curves) and any
#                        other train_sdflow / editing_curves process on this machine have ended (checked every
#                        WAIT_POLL seconds, default 300); run the launcher itself under nohup ... & then
#   DRY_RUN=1            print the commands only
set -uo pipefail

RUN=${1:?usage: bash scripts/launch_stage2_ablation.sh <final stage-2 run dir> "<gpu ids>"}
read -r -a GPUS <<< "${2:?gpu ids missing, e.g. \"0 1\"}"
RUN=$(cd "$RUN" && pwd) || exit 1
cd "$(dirname "$0")/.."

CFG="$RUN/config.json"
[ -f "$CFG" ] || { echo "no config.json in $RUN"; exit 1; }
cfg() { python -c "import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2]); print('' if v is None else v)" "$CFG" "$1"; }
[ -n "$(cfg resume_dir)" ] && [ -n "$(cfg resume_step)" ] \
    || { echo "$RUN is not a stage-2 run (its config has no resume_dir / resume_step)"; exit 1; }
[ -n "$(cfg max_steps)" ] || { echo "$RUN has no max_steps"; exit 1; }
MODEL=$(cfg model_name); MODEL=${MODEL:-SDFlow}
BASE=$(basename "$RUN")
END=$(( $(cfg resume_step) + $(cfg max_steps) ))
[ -f "$RUN/save_models/prior-$(printf '%07d' "$END")" ] \
    || echo "note: $RUN has no checkpoint at step $END (the control is still scored from the arms' own runs)"
TAG=${TAG:+_$TAG}
LOG=logs/stage2_ablation$TAG
mkdir -p "$LOG"
R50=${R50:-./data/r50_celebahq_eval.pth}
SCALES=${SCALES:-0.2 0.4 0.6 0.8 1.0 1.25 1.5}
OFFSET=${OFFSET:-500}
NUM=${NUM:-500}
CR=${CR-}
CRTAG=_cr${CR:-none}
read -r -a FACE_SETS <<< "${FACE_SETS:-direction consensus}"

if [ -n "${ARMS:-}" ]; then read -r -a ARMS <<< "$ARMS"; else ARMS=(nodds noclip noloc nohead oneteach idcont noprior); fi

arm_sets() {   # the --set key=value pairs of an arm
    case ${1%@*} in
        ctrl)     ;;
        nodds)    echo "use_diffusion_guidance=false" ;;
        noclip)   echo "use_clip_prompt_loss=false" ;;
        noloc)    echo "local_region_loss_weight=0 local_region_head=false" ;;
        nohead)   echo "local_region_head=false" ;;
        oneteach) echo "extra_teacher_weights=none teacher_combine=mean" ;;
        idcont)   echo "id_loss_hinge=false" ;;
        noprior)  echo "bank_prior_weight=0" ;;
        nopres)   echo "preserve_attr_weight=0" ;;
        noidcond) echo "id_cond_scale=0" ;;
        noid)     echo "id_loss_weight=0" ;;
        randsample) echo "attribute_sampling=random" ;;
        nodds_noclip)  echo "use_diffusion_guidance=false use_clip_prompt_loss=false" ;;
        nodds_noloc)   echo "use_diffusion_guidance=false local_region_loss_weight=0 local_region_head=false" ;;
        nodds_noprior) echo "use_diffusion_guidance=false bank_prior_weight=0" ;;
        nodds_none)    echo "use_diffusion_guidance=false use_clip_prompt_loss=false local_region_loss_weight=0 local_region_head=false bank_prior_weight=0" ;;
        orth)     echo "lag_reg_weight=20" ;;
        nomakeup) echo "coupled_targets=20-:36-,18-,34- coupled_target_weight=0.6" ;;
        ot)       echo "transport_kinetic_weight=0.01 transport_jacobian_weight=0.01" ;;
        ot_hi)    echo "transport_kinetic_weight=0.1 transport_jacobian_weight=0.1" ;;
        ot_attr)  echo "transport_kinetic_weight=0.01 transport_jacobian_weight=0.01 transport_target=attr" ;;
        ot_attr_hi) echo "transport_kinetic_weight=0.1 transport_jacobian_weight=0.1 transport_target=attr" ;;
        bangsclip)  echo "clip_prompt_bangs=true" ;;
        dircond)    echo "target_direction_from_cond=true" ;;
        truedilate) echo "local_region_true_dilate=true" ;;
        fixes)      echo "clip_prompt_bangs=true target_direction_from_cond=true local_region_true_dilate=true" ;;
        teachdir)   echo "train_edit_direction=teacher" ;;
        trcr)       echo "train_edit_direction=teacher train_consistent_reading=0.1" ;;
        layeremb)   echo "velocity_layer_embed=true" ;;
        recon)      echo "conditioner_input=recon target_src_from_recon=true" ;;
        vercr)      echo "train_edit_direction=verified train_consistent_reading=0.1" ;;
        custom)     [ -n "${CUSTOM_SETS:-}" ] || { echo "arm custom needs CUSTOM_SETS=\"key=value ...\"" >&2; exit 1; }
                    echo "$CUSTOM_SETS" ;;
        *)        echo "unknown arm $1" >&2; exit 1 ;;
    esac
}
for arm in "${ARMS[@]}"; do arm_sets "${arm%@*}" > /dev/null; done   # an unknown arm stops here

declare -A QUEUE
for i in "${!ARMS[@]}"; do
    arm=${ARMS[$i]}                                   # ARM or ARM@SEED
    aname=${arm%@*}; aseed=""; [[ $arm == *@* ]] && aseed=${arm#*@}
    tagseed=${aseed:+_s$aseed}
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}
    name="${BASE}_abl_${aname}${tagseed}$TAG"
    sets=(--set "run_name=$name")
    if [ -n "$aseed" ]; then sets+=(--set "seed=$aseed"); elif [ -n "${SEED:-}" ]; then sets+=(--set "seed=$SEED"); fi
    [ -n "${RESUME_DIR:-}" ] && sets+=(--set "resume_dir=$RESUME_DIR")
    for kv in $(arm_sets "$aname") ${EXTRA_SETS:-}; do sets+=(--set "$kv"); done
    train=$(python -m scripts.rebuild_train_cmd --config "$CFG" "${sets[@]}" 2>>"$LOG/rebuild.log") \
        || { echo "rebuild_train_cmd failed for $arm, see $LOG/rebuild.log"; exit 1; }
    train=$(echo "$train" | tr -d '\\\n' | tr -s ' ')
    curves=""
    for fs in "${FACE_SETS[@]}"; do
        fstag=""; [ "$fs" = direction ] || fstag="_$fs"
        c="python -m scripts.editing_curves --checkpoint_dir output/$MODEL/$name --step $END"
        c+=" --independent_attr_weights $R50 --independent_attr_backbone r50 --method model --face_set $fs"
        c+=" --scales $SCALES --sample_offset $OFFSET --num_samples $NUM"
        [ -n "$CR" ] && c+=" --consistent_reading $CR"
        c+=" --out_csv output/$MODEL/$name/curves_model_s${END}_off${OFFSET}${CRTAG}${fstag}.csv"
        curves+="${curves:+ && }$c"
    done
    echo "== $aname${tagseed} on GPU $gpu =="
    echo "   $train"
    echo "   $curves"
    lname=${aname}${tagseed}
    QUEUE[$gpu]+="CUDA_VISIBLE_DEVICES=$gpu $train > $LOG/${lname}_train.log 2>&1 && (export CUDA_VISIBLE_DEVICES=$gpu; $curves) > $LOG/${lname}_curves.log 2>&1 && echo 'done $lname' >> $LOG/status.txt || echo '!! $lname failed, see $LOG/${lname}_*.log' >> $LOG/status.txt; "
done

busy() {   # the queue named by WAIT_TAG, or any training / curve scoring, still running
    pgrep -f "logs/stage2_ablation_$WAIT_TAG" > /dev/null || pgrep -f "train_sdflow" > /dev/null \
        || pgrep -f "scripts.editing_curves" > /dev/null
}
if [ "${DRY_RUN:-0}" = 1 ]; then
    [ -n "${WAIT_TAG:-}" ] && echo "(would first wait for logs/stage2_ablation_$WAIT_TAG and any training / curves to end;" \
        "running now: $(busy && echo yes || echo no))"
    echo "(DRY_RUN: nothing launched)"; exit 0
fi
if [ -n "${WAIT_TAG:-}" ]; then
    echo "$(date '+%F %T') waiting for logs/stage2_ablation_$WAIT_TAG and any training / curves to end" | tee -a "$LOG/status.txt"
    while busy; do sleep "${WAIT_POLL:-300}"; done
    echo "$(date '+%F %T') nothing running: starting" | tee -a "$LOG/status.txt"
fi
for gpu in "${!QUEUE[@]}"; do
    nohup bash -c "${QUEUE[$gpu]} echo 'GPU $gpu queue done' >> $LOG/status.txt" > /dev/null 2>&1 &
done
echo "launched. progress: tail -f $LOG/*_train.log   finished arms: cat $LOG/status.txt"
echo "curves: output/$MODEL/<run>_abl_<arm>$TAG/curves_model_s${END}_off${OFFSET}${CRTAG}{,_consensus}.csv"
