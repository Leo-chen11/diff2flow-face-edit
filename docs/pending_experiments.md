# 暫停中的實驗（2026-12-18 暫停）

三個第二階段的重訓實驗都在 cchen 上跑，都從共用的第一階段 checkpoint（50k）接續，用 final256 的配方，跑到 130k，跑完自動評分（consensus 臉、held-out 500 張、不用 CR）。只有一張 GPU，要依序跑。

基底 run：`output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long`
final256 的配方：`conditioner_input=recon target_src_from_recon=true use_diffusion_guidance=false use_clip_prompt_loss=false batch=8 img_size=256`

**重新啟動前**：先把舊的 `logs/stage2_ablation_<TAG>/` 改名或刪掉，不然排隊的等待指令會讀到舊的 `status.txt`，馬上開始下一個。

## 1. final256 seed 2（最優先）

**目的：** 量 seed 之間的差距。之後任何「提升」都要大過這個差距才算數，論文主表也需要兩個 seed。

CUSTOM_SETS 已經用 `rebuild_train_cmd` 核對過，和 seed 1 只差 run_name。

```bash
cd ~/d2f && TAG=final256 ARMS="custom@2" CUSTOM_SETS="conditioner_input=recon target_src_from_recon=true use_diffusion_guidance=false use_clip_prompt_loss=false batch=8 img_size=256" bash scripts/launch_stage2_ablation.sh output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long "0"
```

結果：`output/SDFlow/..._abl_custom_s2_final256/curves_model_s130000_off500_crnone_consensus.csv`

## 2. final256fix（修兩個已知 bug）

**目的：** 修掉訓練時印出的兩個 KNOWN ISSUES：
- `target_direction_from_cond`：target loss 的方向要和 flow 實際拿到的方向一致
- `local_region_true_dilate`：加眼鏡的遮罩改成真正的膨脹

（`bangsclip` 不需要，CLIP loss 已經拿掉。）diff 核對過，和 final256 只差這兩個參數加 run_name。

```bash
cd ~/d2f && TAG=final256fix ARMS="custom@1" CUSTOM_SETS="conditioner_input=recon target_src_from_recon=true use_diffusion_guidance=false use_clip_prompt_loss=false batch=8 img_size=256 target_direction_from_cond=true local_region_true_dilate=true" bash scripts/launch_stage2_ablation.sh output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long "0"
```

結果：`output/SDFlow/..._abl_custom_s1_final256fix/curves_model_s130000_off500_crnone_consensus.csv`

**判讀：** 沒變差就併入最終模型（修 bug）；明顯變好就換成它；明顯變差就保留 final256 並記錄。差距要和 seed 2 的差距一起看。

## 3. final256x：`ot_attr` 與 nohandoff

兩個 arm 依序跑在 GPU 0。`EXTRA_SETS` 讓兩個都套用 final256 的配方。

```bash
cd ~/d2f && TAG=final256x EXTRA_SETS="conditioner_input=recon target_src_from_recon=true use_diffusion_guidance=false use_clip_prompt_loss=false batch=8 img_size=256" ARMS="ot_attr custom" CUSTOM_SETS="bank_mix_start=0" bash scripts/launch_stage2_ablation.sh output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long "0"
```

**`ot_attr`**（run：`..._abl_ot_attr_final256x`）：只對速度場的屬性部分加 RNODE 運輸正則（動能與 Jacobian 各 0.01）。這是「軌跡平滑」在 CNF 上的正確做法。要算我們的貢獻，它必須贏過 `ot`（整個速度場都正則化）。

**nohandoff**（run：`..._abl_custom_final256x`，`bank_mix_start=0`）：從 50k 起 m 就是 0，不做交棒，L_prior 照常（權重 0.1）。這是「拿掉交棒、保留先驗」的乾淨對照。

**nohandoff 決定自適應交棒要不要做**（設計見下）。逐屬性和 final256 比：

```bash
cd ~/d2f && B=output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl; for A in Eyeglasses Male Young Smiling Bangs; do python -m scripts.accuracy_ladder --run final256=${B}_custom_s1_final256/curves_model_s130000_off500_crnone_consensus.csv --run nohandoff=${B}_custom_final256x/curves_model_s130000_off500_crnone_consensus.csv --attribute $A --targets 40 50 60 70 80 90 95 --compact --out_dir output/figures/nohandoff 2>&1 | tail -5; done
```

| nohandoff vs final256（逐屬性） | 下一步 |
|---|---|
| 全部差不多 | 交棒沒有作用，自適應交棒結案。論文寫「方向庫的作用在第一階段」 |
| 某些屬性比較好 | 做「只能提早交棒」的自適應版本 |
| 某些屬性比較差 | 考慮「可以放慢」的版本（要補償 flow 的學習訊號），先跑 linear90k（`bank_anneal_steps=40000`）確認放慢有幫助 |

## 自適應交棒（等 nohandoff 結果再決定是否實作）

已定案的設計（只能提早交棒的版本）：

- 每個屬性一個 m_a；訓練是 `attribute_sampling = cycle`，每個 batch 只有一個屬性，所以每一步就是一個純量
- s_a ∈ [1, 2]：只能加快，不能放慢；期限維持 70k，和 final256 同窗口。因為 s_a ≥ 1，不需要期限加速機制
- 每次輪到該屬性都更新 m_a ← max(0, m_a − s_a / 4000)；s_a 只在 probe 後更新
- q_a（方向庫成功率）只在 50k 量一次並固定，定義為 m = 1 時的實際輸出（方向庫加殘差，`replace`）
- probe 只量 flow（m = 0 的輸出），固定 128 張訓練集臉，分 4 組輪流量，每次 32 張；用逐組比值 p_{a,k} / q_{a,k}，或量滿 4 組才更新 s_a
- 加絕對下限：p_a 低於 0.5 時 s_a 固定為 1
- 成功判定用訓練的雙老師，照 `teacher_combine = min`：加屬性 min > 0.5，去除 max < 0.5（兩個老師都同意）。不能用 R50
- probe 不能污染訓練：`torch.random.fork_rng` 隔離亂數；flow 和 conditioner 切 eval（`flow_bn_stats = update` 時 train 模式前向會改 BN running stats）；不用身分 dropout；強度用可學習的中心值 c_k
- 身分記錄用訓練的 facenet，不用 ArcFace（ArcFace 只在最後評估出現）
- L_prior 權重改成 0.1·(1 − m_a)。注意 L_prior 是 hinge：`ReLU(0.5 − cos)`
- `evaluate_sdflow.py`：adaptive 的 run 在 70k 前的 checkpoint 必須明確指定 `--bank_mix`，否則報錯

**上限：** 只能提早的版本，每個屬性的時程都落在 final256（線性 20k）和 nohandoff（立刻）之間，所以只有在「nohandoff 贏過 final256」的屬性上才可能有好處。

## 4. 被取消的排隊 launch（2026-12-18）

`launch_stage2_ablation.sh`，基底是 final256 run，用 `WAIT_TAG` 在等 final256fix 的評分結束。它要跑的 ARMS / TAG 存在環境變數裡，取消前沒有記下來（最近新增的 arm 有 `nopres`、`noid`、`randsample`，很可能是這些）。要恢復時，先決定要跑哪些 arm，用 final256 run 當基底重新啟動。

## 目前執行中：不重訓的檢查（`scripts/queue_inference_checks.sh`）

在 cchen 上依序跑，會先等所有訓練和評分結束：
1. handoff：final256 的 55k / 60k / 65k / 70k / 130k，只用 flow（`--bank_mode prior`），開發集臉 200 張、強度 1.0
2. replace：final256 在 130k 用 `--bank_mode replace`
3. idp：身分梯度投影，先量 50 張臉的時間，再跑 γ = 0.5 的完整曲線

結果在 `output/inference_checks/`。



- **main 的 Ours 是否為 final256：** `curves_consensus/ours_nocr_off500.csv` 的 json 寫的是 `from50k_long`。用 ArcFace 階梯核對（final256 應為 0.936 / 0.920 / 0.904 / 0.887 / 0.868 / 0.843 / 0.826）。
- **LPIPS / FID / CLIP 對照表**（`comparison_table.py`）：目前跑的是原本的 Ours；ID-Style 的權重要放在 `output/baselines/idstyle_learnable/`。
