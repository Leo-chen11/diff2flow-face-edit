#!/usr/bin/env bash
# Every figure and table of the method comparison in one go, from the curve CSVs already made
# (scripts/editing_curves.py / run_heldout_curves.sh). No GPU, no model: it only reads CSVs.
#
#   bash scripts/plot_paper_all.sh
#
# For each face set found (each is its own comparison: methods are only compared on the same faces):
#   main   output/curves_consensus         consensus faces, held-out 500 (latent editors, MagicFace)
#   cap100 output/curves_consensus_cap100  the first 100 consensus faces per attribute (image-space
#                                          editors: h-Edit, FlowEdit, FluxSpace, FlowEdit-SD3, + ours)
# it writes to $OUT/<set>/:
#   check.md              which methods were found, and which model "Ours" was scored from
#   curves/r50/           line plots, x = R50 accuracy:  ArcFace | other attributes preserved
#   curves/r18/           line plots, x = r18 accuracy:  ArcFace | other attributes preserved
#   curves/r50_region/    line plots, x = R50 accuracy:  ArcFace | pixels outside the edit region kept
#   curves/r50_bg/        line plots, x = R50 accuracy:  ArcFace | background PSNR outside the head
#   curves/supp_facenet/  as r50, identity by the independent facenet (casia) instead of ArcFace
#   ladder/               every method at R50 (and r18) 40 50 60 70 80 90 95%, the reason for each
#                         missing point; pooled over all attributes, over the common ones, per attribute
#   tables/               per-attribute tables at R50 80% and 90% (ArcFace / R50 / r18 per cell)
# and, when both cap100 folders exist, $OUT/e2e/e2e_table.md (end to end, compared with the photo).
#
# Rules kept: no reading rule (CR) anywhere; a point a curve does not reach is left empty with the
# reason, never extrapolated; lines are drawn straight between measured points (SMOOTH=1 to smooth).
# Methods covering only some attributes (LatRef-Diff, MagicFace) are left out of the pooled "All"
# figure and the pooled ladders -- an "All" made of one attribute is not comparable -- and appear in
# the per-attribute figures, ladders and tables.
#
# Environment:
#   MAIN / CAP / E2E   the three curve folders (defaults above; E2E = output/curves_consensus_cap100_e2e)
#   OUT                default output/figures/paper
#   EXPECT             a string the model behind "Ours" must contain (default final256): checked in each
#                      CSV's .json beside it; a mismatch is reported in check.md and on screen.
#                      EXPECT="" switches the check off
#   SMOOTH=1           smooth the plotted lines (markers stay on the measured points)
set -u
cd "$(dirname "$0")/.."
MAIN=${MAIN:-output/curves_consensus}
CAP=${CAP:-output/curves_consensus_cap100}
E2E=${E2E:-output/curves_consensus_cap100_e2e}
OUT=${OUT:-output/figures/paper}
EXPECT=${EXPECT-final256}
SMOOTH_ARG=(--no_smooth); [ "${SMOOTH:-0}" = 1 ] && SMOOTH_ARG=()
ATTRS=(Eyeglasses Male Young Smiling Bangs)
TARGETS="40 50 60 70 80 90 95"

# name = CSV file. FULL: cover all five attributes (DeltaEdit has no Young, GradCtrl no Bangs: kept, the
# "common" pooling exists for them). PARTIAL: one to three attributes only.
FULL=("Ours=ours_nocr_off500.csv" "SDFlow=sdflow5_off500.csv" "StyleFlow=styleflow_off500.csv"
      "AdaTrans=adatrans_off500.csv" "DeltaEdit=deltaedit_off500.csv" "GradCtrl=gradctrl_off500.csv"
      "PluGeN=plugen_off500.csv" "LT=lt_off500.csv" "ID-Style=idstyle_learnable_off500.csv"
      "h-Edit=hedit_off500.csv" "FlowEdit=flowedit_off500.csv" "FluxSpace=fluxspace_off500.csv"
      "FlowEdit-SD3=kflowedit_off500.csv")
PARTIAL=("LatRef-Diff=latref_off500.csv" "MagicFace=magicface_off500.csv")

ours_source() {   # <csv>: the checkpoint and step its .json records
    python - "$1" <<'EOF'
import json, os, sys
j = os.path.splitext(sys.argv[1])[0] + '.json'
try:
    c = json.load(open(j))['config']
    print(f"{c.get('checkpoint_dir')} step {c.get('step')}, faces {c.get('face_set')}, "
          f"offset {c.get('sample_offset')}, CR {c.get('consistent_reading')}")
except Exception as e:
    print(f'(no readable {j}: {e.__class__.__name__})')
EOF
}

do_set() {   # <label> <curve folder> [extra method_table args]
    label=$1; dir=$2; mt_extra=${3:-}; o=$OUT/$label
    [ -d "$dir" ] || { echo "== $label: no $dir, skipped"; return; }
    mkdir -p "$o/curves" "$o/ladder" "$o/tables"
    full=(); part=(); chk="$o/check.md"
    { echo "# $label: $dir"; echo; echo "| method | CSV | found |"; echo "|---|---|---|"; } > "$chk"
    for m in "${FULL[@]}" "${PARTIAL[@]}"; do
        n=${m%%=*}; f=$dir/${m#*=}
        if [ -f "$f" ]; then
            echo "| $n | $f | yes |" >> "$chk"
            if printf '%s\n' "${PARTIAL[@]}" | grep -qx "$m"; then part+=(--run "$n=$f"); else full+=(--run "$n=$f"); fi
        else
            echo "| $n | $f | -- |" >> "$chk"
        fi
    done
    # main: h-Edit and FlowEdit exist on 100 faces per attribute only (slow image-space editors); they are
    # drawn beside the 500-face methods, labelled with their face count
    if [ "$label" = main ]; then
        for m in "h-Edit (100 faces)=$CAP/hedit_off500.csv" "FlowEdit (100 faces)=$CAP/flowedit_off500.csv"; do
            if [ -f "${m#*=}" ]; then
                full+=(--run "$m"); echo "| ${m%%=*} | ${m#*=} | yes |" >> "$chk"
            else
                echo "| ${m%%=*} | ${m#*=} | -- |" >> "$chk"
            fi
        done
    fi
    ours=$dir/ours_nocr_off500.csv
    if [ -f "$ours" ]; then
        src=$(ours_source "$ours")
        { echo; echo "Ours scored from: $src"; } >> "$chk"
        case "$src" in
            *"$EXPECT"*) echo "== $label: Ours = $src" ;;
            *) echo "!! $label: Ours was NOT scored from a '$EXPECT' model: $src" | tee -a "$chk" ;;
        esac
    else
        echo "!! $label: no Ours curve ($ours)" | tee -a "$chk"
    fi
    [ ${#full[@]} -gt 0 ] || { echo "== $label: no method CSV, skipped"; return; }
    all=("${full[@]}" "${part[@]}")
    P="python evaluation/plot_strength_curves.py"
    R="--read_at $TARGETS ${SMOOTH_ARG[*]}"
    # the full-coverage methods: every attribute, "All", and the Mean row of at_accuracy_*.csv; the
    # partial methods only in with_partial/, on the attributes they cover (its Mean row is over those
    # only: do not quote it)
    for v in "r50:" "r18:--x_metric celeb_success" "r50_region:--right_panel region" \
             "r50_bg:--right_panel bg" "supp_facenet:--id_metric indep"; do
        sub=${v%%:*}; extra=${v#*:}
        if $P "${full[@]}" $R $extra --output_dir "$o/curves/$sub" > "$o/curves/$sub.log" 2>&1; then
            echo "   curves/$sub"
        else
            echo "!! curves/$sub failed: $o/curves/$sub.log"
        fi
        if [ ${#part[@]} -gt 0 ]; then
            $P "${all[@]}" $R $extra --attributes Male Young Smiling --output_dir "$o/curves/$sub/with_partial" \
                >> "$o/curves/$sub.log" 2>&1 || echo "!! curves/$sub/with_partial failed: $o/curves/$sub.log"
        fi
    done
    for j in r50 r18; do
        for pool in all common; do
            python -m scripts.accuracy_ladder "${full[@]}" --judge $j --pool $pool --targets $TARGETS --compact \
                --out_dir "$o/ladder" > /dev/null 2>> "$o/ladder/errors.log" || echo "!! ladder $j $pool failed"
        done
        for a in "${ATTRS[@]}"; do
            python -m scripts.accuracy_ladder "${all[@]}" --judge $j --attribute "$a" --targets $TARGETS \
                --out_dir "$o/ladder" > /dev/null 2>> "$o/ladder/errors.log" || echo "!! ladder $j $a failed"
        done
        for t in 80 90; do
            python -m scripts.method_table "${all[@]}" $mt_extra --judge $j --target $t --out_dir "$o/tables/${j}_$t" \
                > "$o/tables/${j}_$t.md" 2>&1 || echo "!! table $j $t failed: $o/tables/${j}_$t.md"
        done
    done
    echo "   ladder/ tables/  -> $o"
}

do_set main "$MAIN" --allow_mixed
# cap100: h-Edit / Ours have no .json and the image-space editors record other face counts in it, so
# method_table cannot prove "same faces" from the metadata; they ARE the same 100 per attribute (n column)
do_set cap100 "$CAP" --allow_mixed
if [ -d "$CAP" ] && [ -d "$E2E" ]; then
    mkdir -p "$OUT/e2e"
    python -m scripts.e2e_table --a "$CAP" --b "$E2E" --out "$OUT/e2e/e2e_table.md" > "$OUT/e2e/e2e_table.log" 2>&1 \
        && echo "== e2e: $OUT/e2e/e2e_table.md" || echo "!! e2e failed: $OUT/e2e/e2e_table.log"
fi
echo "done: $OUT/{main,cap100}/  (read check.md first)"
