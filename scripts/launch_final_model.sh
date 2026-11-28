#!/usr/bin/env bash
# The paper's final model: the whole two-stage chain retrained from step 0 with the recipe the ablations
# settled on (docs/improvement_round2.md), one chain per seed, the seeds one after the other on one GPU.
#
#   recipe (both stages)  no Stable Diffusion terms (DDS, age DDS), no CLIP prompt loss, the conditioner
#                         reads the reconstruction G(latent) (recon); everything else as the final run:
#                         kd, nll, reg, id, counter_attr, preserve_attr, bank prior, local region (8 terms)
#   stage 2 only          batch 8 (the batch every ablation ran at; the SD terms no longer need batch 4)
#   BatchNorm / resize    as the final run (the ablations ran that way too): no other change
# Each seed: stage 1 (<stage1 run>'s steps) -> stage 2 (<stage2 run>'s steps, resumed from the new stage 1)
# -> held-out curves without CR on the direction and the consensus faces. Runs are named
# <run>_final_s<seed>; logs in logs/chain_final_s<seed>/.
#
#   DRY_RUN=1 bash scripts/launch_final_model.sh output/SDFlow/<stage1 run> output/SDFlow/<stage2 run> 0
#   nohup bash scripts/launch_final_model.sh output/SDFlow/<stage1 run> output/SDFlow/<stage2 run> 0 > final_model.log 2>&1 &
# Pass the run dirs as paths without spaces (e.g. relative to the repo through its output/ link): the
# commands are queued as one shell string.
# Environment: SEEDS (default "1 2 3"), RECIPE, S2_EXTRA (default "batch=8")
set -uo pipefail
S1=${1:?usage: bash scripts/launch_final_model.sh <stage1 run dir> <stage2 run dir> <gpu id>}
S2=${2:?stage2 run dir missing}
GPU=${3:?gpu id missing}
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-1 2 3}
RECIPE=${RECIPE:-use_diffusion_guidance=false use_clip_prompt_loss=false conditioner_input=recon target_src_from_recon=true}
S2_EXTRA=${S2_EXTRA:-batch=8}
for s in $SEEDS; do
    echo "########## seed $s  $(date '+%F %T')"
    TAG=final_s$s S1_SETS="$RECIPE seed=$s" S2_SETS="$RECIPE $S2_EXTRA seed=$s" EVAL_ORIG=0 FOREGROUND=1 \
        bash scripts/launch_chain_fix.sh "$S1" "$S2" "$GPU" \
        || { echo "!! seed $s stopped (see logs/chain_final_s$s/status.txt); the later seeds are not run"; exit 1; }
done
echo "########## all seeds done  $(date '+%F %T')"
