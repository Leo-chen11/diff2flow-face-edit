# ID-Style baseline: fair-comparison protocol

ID-Style (Mohammadbagheri et al., CVIU 2024, arXiv:2309.14267) is re-implemented
in `models/idstyle.py` and trained by `training/train_idstyle.py`. It is
evaluated by the **same** scripts and code paths as SDFlow / LAG-DOF.

## What is held equal

| Item | Value (both methods) |
|---|---|
| Generator | `--stygan2_weights` StyleGAN2-FFHQ-1024, frozen |
| Latent space | W+ (18x512) from the same e4e inversion (`--latent_file`) |
| Train / test split | `--index_file` split column (SDFlowDataset) |
| Source labels / edit direction | `--preds_file` (the same labels `SDFlow.transform` uses) |
| Attributes | `--attribute_index` (e.g. `15 20 39` or `15 20 31 33 39`) |
| Training attribute signal | frozen r34 teacher `--attribute_weights` |
| Training identity signal | `common/id_loss.IDLoss` |
| Evaluation | `evaluate_sdflow.py` / `eval_strength_sweep.py`: same judges, same success rule, same samples |

The released ID-Style trains against its own StarGAN-v2 discriminator and the
StyleFlow 10k-latent dataset. Both are replaced by this repo's teacher and
data, so neither method gets a different supervision signal or different data.

## What follows ID-Style's own recipe (not tuned for this repo)

From the authors' `core/solver.py`, `train.sh` and paper Sec. 3.4 / 4:

- Architecture: IAIP (LayerNorm -> row FC 1024->512 -> column FC 18->18 -> row FC 512->512, ReLU, sinusoidal PE), L1-normalised LGD, EDA.
- Loss: `2*L_cls + 0.3*L_nb + 1*L_sparsity + 1*L_direction + 5*L_id`. L_id is applied to one attribute per step, cycling, as in the release.
- AdaBelief: lr 1e-3, betas (0.98, 0.98), eps 1e-16, wd 1e-5. Warm-up 1000 steps, then cosine decay to 1e-8.
- Batch 2, 100k iterations, seed 1234.

`models/idstyle.py` has been checked numerically against the released
`core/model.py`. With identical weights the forward outputs match, the
trainable-parameter count matches (791,894), and the direction, neighbourhood
and sparsity losses match.

## Deviations from the release, and why

1. **Attribute set is configurable.** The release hard-codes Gender, Glasses, Age and Smile.
2. **Layer embedding (`--layer_embedding`).** The paper (Eq. 5) describes a learnable `sigmoid(E_m)`. The release uses frozen, hand-set layer masks: Male 0-7, Eyeglasses 2-3, Young 4-7, Smiling 4-5. The default, `hybrid`, uses the released mask where one exists and the paper's learnable embedding otherwise. For 15/20/31/39 this is exactly the released model. Wavy_Hair (33) has no released mask, so it uses Eq. 5. Report which mode you used.
3. **Classifier and ArcFace** are swapped for this repo's frozen teacher and IDLoss (see above).

## Edit strength

ID-Style has no target-strength input. Its natural output is `alpha = 1`.
In both evaluation scripts its "scale" is an intensity multiplier `alpha` on
Delta w, as in the paper's Fig. 9. This is **not** the same quantity as
SDFlow's target-interpolation scale. Compare the methods in one of two ways:

- **Headline table:** ID-Style at `alpha = 1` (its published operating point) next to SDFlow at its chosen operating scale.
- **Trade-off curves:** sweep both methods and compare identity against accuracy, i.e. the Pareto front. Also report each method at matched accuracy or matched identity, never at equal numeric scale.

## Commands

```bash
pip install adabelief-pytorch

# train (same attributes as the SDFlow run you compare against)
python training/train_idstyle.py --attribute_index 15 20 39 --run_name idstyle_3attr

# headline numbers with the independent judges (method auto-detected from config.json)
python evaluation/evaluate_sdflow.py --checkpoint_dir ./output/IDStyle/idstyle_3attr \
    --num_samples 500 [same judge flags as your SDFlow eval]

# identity / accuracy curves
python evaluation/eval_strength_sweep.py --method idstyle \
    --ckpt_dir ./output/IDStyle/idstyle_3attr --attribute_index 15 20 39 \
    --attribute_names Eyeglasses Male Young --run_name ID-Style \
    --output_dir ./output/eval_strength_sweep_idstyle
```

Pass the **same** judge flags, `--num_samples` / `--max_samples` and
`--batch` to both methods. Examples of judge flags are
`--celeba_attr_judge_weights`, `--clip_calibration`, `--success_margin`,
`--composite_face_region` and `--id_indep_pretrained`.

## Things to state in the paper

- ID-Style was retrained on our data, generator, teacher and ID network, with its published hyper-parameters. We did not use the authors' checkpoint, which was trained on different data with a different classifier.
- Which layer-embedding mode was used.
- Training budget. ID-Style uses 100k iterations x batch 2 = 200k latents, each giving M edits. Give SDFlow's budget next to it. If a reviewer may question the budget, also train ID-Style with `--total_iters` scaled to match.
