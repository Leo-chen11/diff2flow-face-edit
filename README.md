# 人臉屬性編輯：改進版 SDFlow（StyleGAN2 W+ 上的條件流）

操作手冊。說明這個專案在做什麼、怎麼裝、怎麼訓練、怎麼評估、怎麼跟其他方法比較，以及踩過的坑。

- 工作分支：`claude/sdflow-cleanup-x46eez`
- 最後整理：2026-12-15
- 方法細節的唯一依據是程式碼（`training/train_sdflow.py`）。`docs/` 裡較早的文件可能已過期，與程式碼衝突時以程式碼為準。

---

## 目錄

1. [這個專案在做什麼](#1-這個專案在做什麼)
2. [跟原版 SDFlow 差在哪](#2-跟原版-sdflow-差在哪)
3. [資料夾地圖](#3-資料夾地圖)
4. [安裝環境](#4-安裝環境)
5. [資料與權重](#5-資料與權重)
6. [機器與路徑](#6-機器與路徑)
7. [訓練](#7-訓練)
8. [評估：協議與指令](#8-評估協議與指令)
9. [比較方法（baseline）](#9-比較方法baseline)
10. [消融實驗](#10-消融實驗)
11. [AttDiff-GAN 重現](#11-attdiff-gan-重現)
12. [常用小工具](#12-常用小工具)
13. [常見問題與踩過的坑](#13-常見問題與踩過的坑)
14. [文件索引](#14-文件索引)

---

## 1. 這個專案在做什麼

**目標**：編輯真實人臉的屬性（眼鏡、性別、年齡、笑容、瀏海），只改要改的屬性，**盡量保留身分**和其他所有東西。

**做法（一句話）**：用 e4e 把照片反演成 StyleGAN2 的 W+ 碼 w，讓一個**條件式連續正規化流（CNF）**在「這張臉現在的屬性」這個條件下把 w 送到基底空間 z，再換成「目標屬性」把 z 送回 W+，得到編輯後的 w′，最後用凍結的 StyleGAN2 畫出來。

```
照片 x ──e4e（離線）──> w ──正向 ODE（條件 C_src）──> z ──反向 ODE（條件 C_tgt）──> w′
                         │                                                      │
                         └──── G(w) = 重建圖 x̂（條件與損失都看它）               Δ = w′ − w
                                                                                 │
                                                              G(w + Δ) = 編輯圖 y（1024）
```

- **5 個屬性**：Eyeglasses、Male、Young、Smiling、Bangs（CelebA 編號 15、20、39、31、5）。
- **評估重點**：在**同一個編輯成功率**下，比較身分保留（ArcFace 相似度）。成功率由獨立的判定器（R50、r18）決定，不由我們自己的模型決定。

**架構圖**
- 互動版（每個區域可點開說明）：`docs/final_model_architecture.html`
- 黑白印刷版：`docs/final_model_architecture_bw.svg`
- 依自繪版面補完的版本（中英，含損失表）：`docs/final_model_architecture_userlayout_{annotated,clean}.svg`、`..._en_*.svg`

**目前的主要結果**（最終模型 final256，共識臉、保留測試 500 張、不加 CR；同 R50 準確率下的 ArcFace）

| R50 準確率 | 40% | 50% | 60% | 70% | 80% | 90% | 95% |
|---|---|---|---|---|---|---|---|
| 最終模型 | 0.936 | 0.920 | 0.904 | 0.887 | 0.868 | 0.843 | 0.826 |

各比較方法的同條件數字見 [§9](#9-比較方法baseline)。

---

## 2. 跟原版 SDFlow 差在哪

原版：Li et al.，github.com/phil329/SDFlow。repo 內的移植版在 `training/train_sdflow_original.py`（用來重訓「同 5 個屬性的 SDFlow」當 baseline）。

| 項目 | 原版 SDFlow | 本專案最終模型 |
|---|---|---|
| 條件讀哪張臉 | 照片 | **重建圖 x̂ = G(w)**（recon） |
| 條件內容 | 屬性機率 | 屬性 5 維 + **身分 32 維**（facenet → MLP 投影） |
| 速度場 | 一個共用網路 | **dof**：v_attr + v_base，v_base 的屬性輸入歸零 |
| 目標怎麼來 | 每張隨機挑屬性，設成 U(0,1) | 輪流挑屬性，依讀值決定加或移除，往 0.2/0.8（眼鏡 0.1/0.9）走，強度每屬性可學 |
| 檢查編輯成功 | L_mi：同一個**可訓練**的估計器讀編輯圖 | **兩個凍結老師**（r34 + ConvNeXt-B），加上取小、移除取大 |
| 損失 | 4 項（kd、nll、reg、mi），權重全 1 | 8 項（見下），全部跟 x̂ 比 |
| 新部件 | — | 方向庫（退火）、身分損失、區域保持、屬性保持 |

**最終模型的 8 項損失**

| 損失 | 權重 | 內容 |
|---|---|---|
| L_kd | 1 | 屬性估計器的輸出 a 對齊「r34 讀 x̂」 |
| L_nll | 1 | −log p(w \| C_src) |
| L_reg | 0.1 | ‖w_edit − w‖²，第 0–1 / 2–3 / 4–17 層三段，權重每屬性可學 |
| L_id | 0.35 | facenet(y) vs facenet(x̂)，餘弦 < 0.8 才罰（Young 0.68） |
| L_tgt | 0.6 | 兩個老師讀 y 的第 k 個屬性，對齊軟目標 |
| L_pres | 0.6 × 0.6 | 其他 4 個屬性：老師讀 y vs 讀 x̂ |
| L_loc | 0.5 | BiSeNet 解析：編輯區以外，y 要跟 x̂ 一樣 |
| L_prior | 0.1·(1 − m) | 方向庫先驗：hinge(0.5 − cos(Δ_flow, Δ_bank)) |

總損失：`L = L_kd + L_nll + 0.1·L_reg + 0.35·L_id + 0.6·(L_tgt + 0.6·L_pres) + 0.5·L_loc + 0.1·(1 − m)·L_prior`

**容易搞錯的兩點**
- 訓練用的身分網路是 **facenet**（InceptionResnetV1，VGGFace2，`common/id_loss.py`）；**ArcFace（IR-SE50）只用在評估**。兩者不同，所以評估的 ArcFace 分數不是在訓練目標上自己打分。
- 編輯強度 s = c_k + U(−0.2, 0.2)，c_k 是每屬性可學的中心值（初值 1，限制 0.3–1.5）；`--train_scale_min/max`（0.5、0.9）只決定雜訊寬度。

最終模型拿掉的部件（Stable Diffusion DDS、CLIP 提示損失、逐層閘門、讀取規則 CR）與理由，見 `docs/improvement_round2.md` 和互動架構圖。

---

## 3. 資料夾地圖

| 路徑 | 內容 |
|---|---|
| `training/train_sdflow.py` | **主訓練程式**（本專案的方法） |
| `training/train_sdflow_original.py` | 原版 SDFlow（baseline 用） |
| `training/train_{adatrans,gradctrl,plugen,idstyle,attdiff_gan}.py` | 需要重訓的 baseline |
| `models/flows/` | 條件 CNF、dof 速度場（`odefunc.py`） |
| `models/conditioner.py` | 條件編碼器（屬性估計器 + 身分投影） |
| `models/direction_bank.py` | 方向庫與退火 |
| `models/e4e/`、`models/stylegan2/` | e4e 編碼器、StyleGAN2 生成器 |
| `common/` | 身分損失（facenet）、BiSeNet 解析、屬性表、區域損失 |
| `evaluation/evaluate_sdflow.py` | 舊版總評估（很多腳本共用它的 `load_models`） |
| `scripts/editing_curves.py` | **強度曲線**：所有方法共用的評分程式 |
| `scripts/run_heldout_curves.sh` | 一次跑多個方法的曲線 |
| `scripts/accuracy_ladder.py` | **7 點表與折線圖**（同 R50 40–95% 讀 ArcFace） |
| `scripts/launch_stage2_ablation.sh` | 階段 2 的消融、種子重複、最終模型 |
| `scripts/*_run.py` | 影像空間方法（h-Edit、FlowEdit、LatRef 等）的執行器 |
| `tools/precompute_sdflow_data.py` | 產生 e4e latent、屬性標籤、資料索引 |
| `configs/trained/` | 已訓練 run 的設定檔備份 |
| `docs/` | 方法說明、baseline 說明、實驗紀錄 |
| `output/` | 訓練結果與曲線（不在 git 裡） |
| `data/` | 資料與權重（不在 git 裡；cchen 上是指向 `/home/cchen/桌面/SDFlow/data` 的連結） |

---

## 4. 安裝環境

```bash
conda create -n sdflow python=3.10 -y
```

```bash
conda activate sdflow && pip install -r requirements.txt
```

- `requirements.txt` 最上面鎖的是舊版 torch（1.11）；實際使用的環境可以用較新的 torch，以能跑為準。
- CLIP 要從 GitHub 裝（`git+https://github.com/openai/CLIP.git`），**不是** PyPI 上叫 `clip` 的套件。
- 影像空間的 baseline（h-Edit 等）各自有獨立的 conda 環境，見各自的 `docs/*_baseline.md`。

---

## 5. 資料與權重

全部放在 `data/`。

| 檔案 | 用途 | 怎麼來 |
|---|---|---|
| `data/FFHQ/`、`data/ffhq.txt` | 訓練圖片與分割（`split` 1 = 測試） | FFHQ 官方；索引由 `tools/precompute_sdflow_data.py` 產生 |
| `data/ffhq_e4e_latents.pth` | 每張圖的 W+ 碼（18 × 512） | `tools/precompute_sdflow_data.py` |
| `data/ffhq_e4e_preds.pth` | 每張圖的 r34 屬性讀值（取樣平衡用） | 同上 |
| `data/e4e_ffhq_encode.pt` | e4e 編碼器 | e4e 官方 |
| `data/stylegan2-ffhq-config-f.pt` | StyleGAN2（FFHQ，1024） | rosinality 版權重 |
| `data/r34_a40_age_256_classifier.pth` | 訓練老師 r34 | — |
| `data/convnext_base_a40_512_classifier.pth` | 訓練老師 ConvNeXt-B | — |
| `data/parsing_bisenet.pth` | BiSeNet 人臉解析（L_loc） | — |
| `data/direction_bank_multi.pth` | 方向庫的初始方向 | `scripts/precompute_directions_stratified.py` |
| `data/r50_celebahq_eval.pth` | **評估 judge R50**（從不參與訓練） | `scripts/train_attr_classifier.py` |
| `data/celeba_attr_resnet18.pth` | **評估 judge r18**（CelebA） | — |
| `data/model_ir_se50.pth` | **評估用 ArcFace**（IR-SE50） | pSp / e4e 的 ID-loss 模型 |

**產生 e4e latent**：e4e 的網路需要 256 × 256 的輸入；`tools/precompute_sdflow_data.py` 的預設 `--img_size` 是 512，請自行確認。檢查現有 latent 形狀是否正確：

```bash
python -c "import torch; d=torch.load('data/ffhq_e4e_latents.pth'); print(d['values'].shape, len(d['paths']))"
```

第一個數字應該等於圖片數，後面是 `18, 512`。

**訓練評估 judge R50**（CelebA-HQ，資料夾含 `images/` 與 `attributes.txt`）：

```bash
python -m scripts.train_attr_classifier --train_dir <train 資料夾> --val_dir <val 資料夾> --out ./data/r50_celebahq_eval.pth
```

---

## 6. 機器與路徑

| 機器 | 用途 | 專案位置 |
|---|---|---|
| cchen（Linux，RTX 3090） | 訓練、h-Edit、AttDiff-GAN | `~/d2f`；`output/SDFlow` 指向 `/home/cchen/桌面/SDFlow-main (副本)/output/SDFlow` |
| WSL（Windows） | baseline 的曲線與表格 | `~/d2f` |

**注意**：Windows 桌面上有一份舊的程式複本（`diff2flow-face-edit-claude-generated-image-score-mismatch-ysovdw`），**不是** git 管理的 `~/d2f`。在那裡跑新指令會因為程式太舊而失敗（例如 `--method idstyle` 不存在）。所有指令都在 `~/d2f` 執行，需要的檔案從舊複本搬過來。

**同步程式碼**（兩台都一樣）：

```bash
cd ~/d2f && git status -sb | head -n 5
```

```bash
cd ~/d2f && git pull origin claude/sdflow-cleanup-x46eez
```

有本地修改擋住時，先 `git stash`，拉完再 `git stash pop`。分岔（divergent）時不要強制覆蓋。

---

## 7. 訓練

**新實驗請先閱讀[訓練集方向庫建置與續訓規則](docs/train_only_bank.md)。** 下方 final256 是舊版重現配方。新實驗需使用只從 split=0 建立的方向庫與全新第一階段權重。

實驗指南包括[方向庫可靠度量測與加權](docs/bank_reliability.md)和[雙速度場診斷與消融](docs/dof_diagnostics.md)。

訓練分兩個階段，最終模型（final256）只重訓階段 2。

| 階段 | 步數 | 內容 |
|---|---|---|
| 階段 1 | 0 → 50k | 所有種子共用同一個 checkpoint（`output/SDFlow/multi_v1_min_2teach_seed1`）。**原始設定檔已被覆蓋，無法逐字重現** |
| 階段 2 | 50k → 130k | 方向庫在 50k → 70k 步從 1 退火到 0；學習率 WSD，最後 20% 衰減；batch 8；損失在 256 解析度算 |

**最終模型 final256 的配方**：以 `multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long`（`configs/trained/` 有它的設定備份）為基底，改成：

- `conditioner_input=recon`、`target_src_from_recon=true`（讀重建圖）
- `use_diffusion_guidance=false`（拿掉 Stable Diffusion）
- `use_clip_prompt_loss=false`（拿掉 CLIP）
- `batch=8`、`img_size=256`

run 名稱：`output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256`，評估用第 130000 步。

**印出某個 run 的完整訓練指令**（從它的 `config.json` 還原，最可靠）：

```bash
python -m scripts.rebuild_train_cmd --config output/SDFlow/<run 名稱>/config.json
```

**跑最終模型的另一個種子**（例如種子 2）。`ARMS="custom@2"` 會把 run 名稱變成 `..._custom_s2_final256`；`CUSTOM_SETS` 請以種子 1 那個 run 的 `config.json` 核對過再用：

```bash
TAG=final256 ARMS="custom@2" CUSTOM_SETS="allow_legacy_bank=true conditioner_input=recon target_src_from_recon=true use_diffusion_guidance=false use_clip_prompt_loss=false batch=8 img_size=256" nohup bash scripts/launch_stage2_ablation.sh output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long "0" > final256_s2.log 2>&1 &
```

- 先加 `DRY_RUN=1` 只印出指令，確認無誤再真的跑。
- 跑完會自動用兩種臉集（方向臉、共識臉）打曲線，不加 CR。
- log 在 `logs/stage2_ablation_final256/`；權重在 `<run>/save_models/prior-0130000`。

---

## 8. 評估：協議與指令

### 8.1 協議（所有方法一致）

| 規則 | 內容 |
|---|---|
| 測試臉 | 保留測試：跳過前 500 張，取 500 張（`--sample_offset 500 --num_samples 500`）；開發用的是前 500 張 |
| 臉集 | **共識臉**（`--face_set consensus`）：R50 與 r18 都讀得很清楚（< 0.35 或 > 0.65）而且讀法一致的臉。要求的方向（加或移除）由這個一致的讀法決定，跟方法無關 |
| 判定成功 | R50（主）與 r18（副），都是獨立訓練、從不參與訓練的分類器 |
| 身分 | ArcFace（IR-SE50），編輯圖 vs 重建圖 |
| 比較方式 | **同準確率比身分**：每個方法掃一條強度曲線，在 R50 40、50、60、70、80、90、95% 讀 ArcFace（第一次越過該準確率的位置，相鄰兩個強度間線性內插）。讀不到的點留空並寫明原因（`below`、`not reached`、`flattened`），**不補點** |
| 讀取規則 CR | SOTA 比較**一律不加**（`docs/cr_two_judge_protocol.md`） |
| 雜訊尺度 | 整體 ArcFace 差距 ≤ 0.003、單一屬性 ≤ 0.009 視為雜訊 |
| 協議 A | 所有方法都編輯 e4e 重建圖、跟重建圖比（主表） |
| 協議 B | 照片輸入、跟照片比（端到端，含 e4e 反演損失；`--id_reference photo`） |

### 8.2 打一條曲線（以最終模型為例）

```bash
python -u -m scripts.editing_curves --checkpoint_dir output/SDFlow/<run> --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --method model --scales 0.2 0.4 0.6 0.8 1.0 1.25 1.5 --sample_offset 500 --num_samples 500 --face_set consensus --out_csv output/curves_consensus/ours_nocr_off500.csv
```

CSV 每列是「屬性 × 強度」，`attribute = All` 是 5 個屬性合併。主要欄位：

| 欄位 | 意思 |
|---|---|
| `target_success` | R50 判定成功的比例 |
| `celeb_success` | r18 判定成功的比例 |
| `id_arc` | ArcFace 身分相似度 |
| `region_preserve` | 該保留的區域保留多少 |
| `bg_psnr` | 背景 PSNR |

### 8.3 一次跑多個方法

```bash
FACE_SET=consensus METHODS="ours_nocr sdflow5 styleflow adatrans gradctrl plugen deltaedit lt idstyle_learnable" bash scripts/run_heldout_curves.sh
```

- 已經有 CSV 的方法會跳過，只補不足的強度，中斷後重跑會接著做。
- 每個方法跑完會自動補強度，直到曲線涵蓋 R50 40–95%（`scripts/ladder_check.py`），最後產生 `coverage_check.md`。
- `MAX_PER_ATTR=100`：每屬性只取前 100 張（給很慢的影像空間方法用），輸出到 `<OUT>_cap100`。
- `ID_REF=photo`：協議 B，輸出到 `<OUT>_e2e`。

### 8.4 7 點表與折線圖

```bash
python -m scripts.accuracy_ladder --curves output/curves_consensus
```

```bash
python -m scripts.accuracy_ladder --curves output/curves_consensus --judge r18
```

- 預設會畫出主表的方法，影像空間方法有 CSV 就自動加入（灰色星形等）。
- 單獨看某個 CSV：`--run "名稱=路徑.csv"`（可重複）。
- 輸出在 `<curves>/ladder/`：`.md`、`.csv`、`.png`、`.pdf`。

### 8.5 合併補跑的強度

補跑的強度存在另一個 CSV 時（例如 `xxx_extra.csv`），先合併再讀 7 點：

```bash
python - <<'EOF'
import glob, pandas as pd
fs = sorted(f for f in glob.glob('output/curves_consensus/idstyle_learnable*.csv') if not f.endswith('_all.csv'))
m = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(['attribute', 'strength']).sort_values(['attribute', 'strength'])
m.to_csv('output/curves_consensus/idstyle_learnable_all.csv', index=False)
print(fs, sorted(m.strength.unique()))
EOF
```

### 8.6 其他表格

| 腳本 | 用途 |
|---|---|
| `scripts/comparison_table.py` | 論文式總表：在同一個準確率下比 ID、SSIM、LPIPS、FID、CLIP 等（用法見檔頭） |
| `scripts/e2e_table.py` | 協議 A vs B 的端到端檢查：`python -m scripts.e2e_table --a <A 資料夾> --b <B 資料夾>` |
| `scripts/ladder_check.py` | 檢查每條曲線是否涵蓋 40–95% |

---

## 9. 比較方法（baseline）

| 方法 | 類型 | 怎麼跑 | 說明文件 |
|---|---|---|---|
| SDFlow（同 5 屬性重訓） | W+ 條件流 | `training/train_sdflow_original.py` | — |
| StyleFlow | W+ 條件流 | `editing_curves --method styleflow` | — |
| AdaTrans、GradCtrl、PluGeN | W+，重訓 | `training/train_*.py` | — |
| DeltaEdit、LT、InterFaceGAN | W+ | `editing_curves --method ...` | — |
| ID-Style（CVIU 2024） | W+，重訓（可學層遮罩） | `training/train_idstyle.py` | `docs/idstyle_baseline.md` |
| h-Edit（CVPR 2025） | 影像空間擴散 | `scripts/hedit_run.py` | `docs/hedit_baseline.md` |
| FlowEdit（ICLR 2026） | 影像空間 | `scripts/flowedit_run.py` | `docs/flowedit_baseline.md` |
| FlowEdit-SD3（ICCV 2025） | 影像空間 | `scripts/kflowedit_run.py` | `docs/kflowedit_baseline.md` |
| FluxSpace（CVPR 2025） | 影像空間 | `scripts/fluxspace_run.py` | `docs/fluxspace_baseline.md` |
| LatRef-Diff | 影像空間（Male / Young / Smiling） | `scripts/latref_run.py` | `docs/latref_baseline.md` |
| MagicFace（TMM 2026） | 影像空間（只有 Smiling） | `scripts/magicface_run.py` | `docs/magicface_baseline.md` |

**影像空間方法的流程**：用 `editing_curves --method images --images_export` 匯出要編輯的臉 → 在該方法的環境裡跑 `scripts/*_run.py` → 回到本專案環境用 `editing_curves --method images` 打分。它們通常很慢，所以只跑每屬性前 100 張（cap100），其他方法也在同一批臉上重跑才公平。

**已有的同條件數字**（同 R50 準確率的 ArcFace）

| 方法 | 臉集 | 40% | 50% | 60% | 70% | 80% | 90% | 95% |
|---|---|---|---|---|---|---|---|---|
| 最終模型 | 共識 500 張 | 0.936 | 0.920 | 0.904 | 0.887 | 0.868 | 0.843 | 0.826 |
| ID-Style（learnable） | 共識 500 張 | 0.916 | 0.897 | 0.880 | 0.863 | 0.841 | 0.806 | 0.765 |
| 最終模型 | cap100 | 0.929 | 0.912 | 0.895 | 0.879 | 0.858 | 0.834 | 0.816 |
| h-Edit | cap100 | 0.867 | 0.826 | 0.785 | 0.727 | 0.615 | 讀不到（最高 88%） | 讀不到 |

h-Edit 端到端（協議 B，R50 81.2%，跟照片比）：最終模型 0.699、h-Edit 0.549，e4e 上限 0.782。

**收錄或不收錄的判斷**：方法要能輸入「一張臉 + 指定屬性」、目標是「改屬性、保留身分」、而且能掃出不同強度，才放進 7 點表。換臉、個人化生成（如 Face2Diffusion）不放進實驗表，只在相關研究討論。

---

## 10. 消融實驗

階段 2 的消融用 `scripts/launch_stage2_ablation.sh`，每個 arm 從同一個階段 1 checkpoint 接續、只拿掉一樣東西。可用的 arm 與環境變數寫在腳本開頭。

```bash
DRY_RUN=1 ARMS="noloc noprior" bash scripts/launch_stage2_ablation.sh output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long "0"
```

**已有結論**（細節與數字見 `docs/improvement_round2.md`）

| 實驗 | 結論 |
|---|---|
| recon（讀重建圖） | **採用**。條件與 r34 不一致 5.1% → 2.6%；同準確率 ArcFace 80% +0.007、90% +0.0095；最高準確率 96.7% → 99.3% |
| 拿掉區域保持（noloc） | **不能拿掉**。區域保持 80% 時 0.867 → 0.669，背景 PSNR −6.4 dB |
| 拿掉方向庫先驗（noprior） | 保留，作用小。區域保持 80% −0.012；Male ArcFace −0.014 到 −0.016 |
| 拿掉 CLIP（noclip） | **拿掉**。同 R50 90% ArcFace 0.844 vs 0.845，沒有可測差別 |
| 拿掉 Stable Diffusion（nodds） | **拿掉**。最終模型不用它 |

---

## 11. AttDiff-GAN 重現

依論文（arXiv 2604.21289）獨立重寫，因為官方 repo 缺訓練程式、網路定義和權重。全自動流程：

```bash
CELEBAMASK="<CelebAMask-HQ 資料夾>" PARTITION="<list_eval_partition.txt>" nohup bash scripts/run_attdiff_all.sh > attdiff_all.log 2>&1 &
```

**目前狀態：未能重現。** 試編的平均 Acc：latent 32–40%、reference 8–11%（論文 96.6% / 96.4%）。已找出兩個原因：照論文的損失 E 會退化；L_cls 用線性分類器，編輯只跨過邊界就停。用 DiffAE 校準過評估量尺，Acc 的量尺跟論文一致，所以落差來自模型而非量法。詳細見 `docs/attdiff_gan_reproduction.md` 第 10 節。

---

## 12. 常用小工具

| 腳本 | 用途 |
|---|---|
| `scripts/e4e_recon_preview.py` | 照片 vs e4e 重建圖並排：`--from_latents --n 8`（用存好的 latent）或 `--images_dir <資料夾>`（現場跑 e4e） |
| `scripts/rebuild_train_cmd.py` | 從 `config.json` 還原訓練指令，可用 `--set` 改參數 |
| `scripts/diff_run_configs.py` | 比較兩個 run 的設定差在哪 |
| `scripts/render_edits.py`、`scripts/render_preview.py` | 輸出編輯結果圖（用法見檔頭） |
| `scripts/make_arch_userlayout.py` | 重新輸出架構圖：`python3 scripts/make_arch_userlayout.py <前綴> [zh\|en]` |
| `scripts/audit_verified_direction.py` | 量條件編碼器跟老師讀法不一致的比例（recon 的機制證據） |

---

## 13. 常見問題與踩過的坑

| 症狀 | 原因與解法 |
|---|---|
| `No module named scripts.xxx`、`invalid choice` | 在舊的程式複本或沒更新的 `~/d2f` 裡跑。先 `git pull`，並在 `~/d2f` 執行 |
| 背景跑的指令「好像沒跑」 | 先看 log 最後幾行：`tail -n 8 <log>`，再用 `pgrep -af <腳本名>` 確認有沒有在跑 |
| conda 啟動時 `unbound variable` | 在 `set -u` 的 shell 腳本裡切 conda 環境會觸發；腳本裡先 `set +u` 再 `conda activate` |
| CUDA `Error 804` | GPU 驅動或硬體狀態問題，不是程式錯誤。確認 `python -c "import torch; print(torch.cuda.is_available())"` 為 True 再重跑 |
| 讀 DiffAE 權重時 `No module named 'pytorch_lightning'` | 已改成寬鬆讀法（只取權重），`git pull` 即可 |
| 補跑強度後讀不到 40% | 最弱的強度已經超過 40% 時才需要更低的強度；否則合併後就能讀到 |
| FID 跟論文差很多 | 樣本少時 FID 偏高，參考集大小也會影響；只在同一套量法下比較，不要跟論文的絕對值直接比 |
| 架構圖或說明寫 ArcFace 當訓練身分網路 | 錯誤。訓練用 facenet，ArcFace 只用在評估 |

---

## 14. 文件索引

| 文件 | 內容 |
|---|---|
| `docs/architecture_explained.md` | **講解稿**：給第一次聽的人，由淺入深說明整個模型，附可能被問到的問題與三分鐘講稿 |
| `docs/final_model_architecture.html` | 互動架構圖，每區附設計用意與消融證據 |
| `docs/improvement_round2.md` | 第二輪改進：recon、消融結果、最終配方 |
| `docs/improvement_roadmap.md` | 毛病、解方與亮點規劃 |
| `docs/cr_two_judge_protocol.md` | 雙 judge 共識臉與 CR 的評估規則 |
| `docs/lag_dof_sdflow_method.md` | dof / LAG 速度場的設計（較早期，含最終沒採用的閘門） |
| `docs/bank_modes_and_consensus.md` | 方向庫各模式與共識指標的技術說明（原 readme） |
| `docs/id_gradient_projection.md` | 推論時的身分梯度投影（`--id_project_gamma`）：做法與實驗步驟 |
| `docs/pending_experiments.md` | 暫停中的實驗（seed 2、final256fix、ot_attr 與 nohandoff）與待辦：指令、判讀方式、自適應交棒的定案設計 |
| `docs/related_work_2021_2026.md` | 相關研究整理 |
| `docs/*_baseline.md` | 各比較方法怎麼跑 |
| `docs/attdiff_gan_reproduction.md` | AttDiff-GAN 重現的設定、假設與結果 |
| `docs/advisor_report_2026-11.md`、`docs/progress_*.md` | 給教授的報告與進度紀錄 |
