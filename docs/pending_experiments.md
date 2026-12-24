# 暫停中的實驗（2026-12-18 暫停）

**2026-12-19 恢復，順序改為：** nohandoff → ot_attr（同一個 `final256x` 佇列）→ final256 seed 2（`WAIT_TAG=final256x`，等前一個佇列結束）。final256fix 已訓練並評分完成，等 seed 2 出來再判讀。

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

## 已完成：不重訓的檢查（2026-12-19，`scripts/queue_inference_checks.sh`）

結果在 cchen 的 `output/inference_checks/`。對照組「Run」就是 final256 自己的 consensus 曲線（R50 階梯 0.937 / 0.921 / 0.905 / 0.888 / 0.869 / 0.843 / 0.826，和已知的 final256 數字一致）。

### 1. 交棒期間只用 flow（開發集 200 張、強度 1.0；R50 成功率 % / ArcFace）

| step | Eyeglasses | Male | Young | Smiling | Bangs |
|---|---|---|---|---|---|
| 55000 | 100.0 / 0.664 | 100.0 / 0.489 | 98.1 / 0.615 | 98.7 / 0.814 | 95.2 / 0.734 |
| 60000 | 100.0 / 0.734 | 98.9 / 0.661 | 99.4 / 0.639 | 100.0 / 0.779 | 97.9 / 0.731 |
| 65000 | 100.0 / 0.749 | 96.0 / 0.767 | 100.0 / 0.649 | 100.0 / 0.800 | 97.9 / 0.776 |
| 70000 | 100.0 / 0.753 | 99.4 / 0.758 | 100.0 / 0.680 | 100.0 / 0.794 | 96.8 / 0.823 |
| 130000 | 100.0 / 0.791 | 98.9 / 0.808 | 100.0 / 0.740 | 100.0 / 0.825 | 95.7 / 0.839 |

- 成功率在 55k 就已經 95% 到 100%，強度 1.0 下飽和。以成功率為訊號的自適應交棒（p_a / q_a）會讓所有屬性一開始就以最快速度交棒，沒有逐屬性的差別。
- 差別在身分：Male 的 ArcFace 在交棒期間從 0.489 升到 0.767（65k），Smiling 幾乎不變（0.78 到 0.81），Eyeglasses、Young、Bangs 介於中間。各屬性都持續進步到 130k。
- 若之後仍要做自適應交棒，訊號要改成身分（訓練的 facenet），或在成功率未飽和的較低強度上量。是否值得做，仍由 nohandoff 決定。
- 注意：這是固定強度，不是相同準確率，各步數的 ArcFace 也受編輯量影響，只能當診斷。

### 2. 推論時用 `replace`（方向庫加正交殘差）：明顯較差

| ArcFace | 40% | 50% | 60% | 70% | 80% | 90% | 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| R50：final256 | 0.937 | 0.921 | 0.905 | 0.888 | 0.869 | 0.843 | 0.826 |
| R50：replace | 0.920 | 0.897 | 0.869 | 0.837 | 0.788 | 0.710 | — |
| r18：final256 | 0.927 | 0.909 | 0.892 | 0.873 | 0.851 | 0.823 | 0.789 |
| r18：replace | 0.904 | 0.877 | 0.846 | 0.807 | 0.756 | — | — |

推論只用 flow 是對的（R50 80% 差 0.081）。「正交殘差」的想法結案。限制：方向庫的網路在 70k 之後就沒有再訓練，但差距大到不影響結論。

### 3. 身分梯度投影 γ = 0.5：沒有幫助

| ArcFace | 40% | 50% | 60% | 70% | 80% | 90% | 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| R50：final256 | 0.937 | 0.921 | 0.905 | 0.888 | 0.869 | 0.843 | 0.826 |
| R50：IDP 0.5 | 0.937 | 0.921 | 0.904 | 0.885 | 0.866 | 0.840 | 0.819 |
| r18：final256 | 0.927 | 0.909 | 0.892 | 0.873 | 0.851 | 0.823 | 0.789 |
| r18：IDP 0.5 | 0.926 | 0.907 | 0.889 | 0.870 | 0.851 | 0.819 | 0.784 |

每一點都相同或略低（R50 95% 低 0.007）。時間：50 張臉、1 個強度，γ = 0 為 48 秒、γ = 0.5 為 65 秒（多 35%）。記為負面結果，預設維持關閉。

## 已完成：方向庫的兩種新用法（2026-12-22 到 23）

### 1. B1：分組、加信心門檻的方向庫（`scripts/b1_pair.py`，訓練集臉）

以相同的老師進度和 B0（無方向庫，100k）逐張比。身分（ArcFace）高於 B0 超過 0.005 且其他屬性漂移不增加的比例：強度 1.0 為 4/455（0.9%），強度 0.5 為 3/269（1.1%），含超出配對容許範圍的樣本。事先定的門檻是 10%。直線方向無法改善 flow 的編輯，結案。眼鏡的平均身分與 B0 打平，但會帶動其他屬性。這個實驗沒有測「訓練時用方向庫有沒有幫助」，那要比 B0 和 final256fix。

### 2. 語意約束：扣掉副作用方向（`scripts/shortcut_guard.py`，final256fix 130k，開發集 500 張）

用 `fit_attr_boundaries` 的分類器法向量，從 flow 編輯扣掉副作用分量。`core`（四個其他編輯屬性加四項化妝）和 `all`（31 到 35 項）幾乎沒有作用：

| 男變女，R50 90% | ArcFace | r18 % | 口紅 | 濃妝 | 耳環 |
|---|---|---|---|---|---|
| base | 0.848 | 78.9 | +49.1 | +19.4 | +38.4 |
| core | 0.848 | 79.0 | +47.6 | +18.5 | +37.4 |
| all | 0.848 | 78.9 | +47.6 | +18.5 | +37.2 |

其他四個屬性的副作用變化都在 1 點左右以內，圖上看不出差別。最可能的原因：分類器法向量能預測屬性，但不是 flow 實際改變影像的方向。

同一批資料的其他發現：
- 鬍子沒有留著：72 位有鬍子的男性，強度 0.8 時 99% 被兩個判定器判為沒有鬍子。
- 口紅的平均機率沒有超過真實女性（女變男最多下降 55 點，代表真實女性至少 0.55；男變女強度 0.8 增加 53 點）。問題是顏色過度飽和，判定器的機率量不到。
- 耳環約為真實女性的兩倍（+42 對至少 22）。

## 其他待辦（不用重訓或還沒排）

- **main 的 Ours 是否為 final256：** `curves_consensus/ours_nocr_off500.csv` 的 json 寫的是 `from50k_long`。用 ArcFace 階梯核對（final256 應為 0.936 / 0.920 / 0.904 / 0.887 / 0.868 / 0.843 / 0.826）。
- **LPIPS / FID / CLIP 對照表**（`comparison_table.py`）：目前跑的是原本的 Ours；ID-Style 的權重要放在 `output/baselines/idstyle_learnable/`。

## 男變女的紅唇與膚色：分層拼接（待跑）

phase1_5 的 8 張預覽（final256fix 130k，強度 1.0）：男變女三張臉的唇色紅度 a*，Flow 57/59/68，方向庫 29/35/39，
原圖 31/33/36；扣掉線性口紅方向（`Flow - proj`）仍是 56/56/65，所以後處理投影結案。8 張臉只是線索。

`scripts/shortcut_budget_audit.py`：只測 Male、開發集 0–499、兩個方向各自對齊 R50，比較 `base`、`bank`、`cut8/10`
（後段保留原圖）與 `swap8/10`（後段用方向庫）。不用重訓。

```bash
nohup python -u -m scripts.shortcut_budget_audit --checkpoint_dir output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256fix --step 130000 > budget_audit.log 2>&1 &
```

- 膚色看 `upper DE`（鼻尖以上的皮膚）。`skin DE` 含鬍子區域，刮鬍子也會改變它。
- `contrasts.csv`：以臉為單位成對重抽樣的 95% 區間。先看 `swap - cut`（方向庫後段有沒有額外價值），再看 `swap - base`。
- 只有 `swap` 優於同切點的 `cut`，才支持方向庫的貢獻。之後才考慮訓練時的變化預算（尚未實作）。

## ISDC：40 維語意漂移診斷（待跑，只推論）

程式：`scripts/isdc_diagnosis.py`，開發集 0–499。有方向庫、B0、G1 的 checkpoint 都能用，需要 R50 與 r18 評審。

```bash
python -u -m scripts.isdc_diagnosis --checkpoint_dir output/SDFlow/<run> --batch 4
```

輸出在 `<run>/isdc_diagnosis/`：`report.md`、各表 CSV、`readings.pt`（可用 `--from_readings` 重算表格）。每 100 張存一次讀值。

進入 ISDC 訓練的條件（跑之前先定好）：

1. 「反演感知」：以評審計算的不罰比例，多數編輯方向高於打亂對照。否則 D 與現有的 `|A(y) − A(x̂)|` 差別只是讀值誤差。
2. r34 看得到評審看到的漂移，否則只會學到騙過 r34。
3. 口紅分數要和實測唇色相關，才能宣稱 ISDC 處理過紅。

已知風險：`nomakeup` 用 r34 壓住口紅、濃妝、耳環，r18 掉了 15 個百分點。關聯矩陣（`dependency.csv`）只用來描述，不當作允許改變的程度。
