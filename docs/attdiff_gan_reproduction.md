# AttDiff-GAN 重現（獨立重寫，3090 可跑）

論文：Huang et al., *AttDiff-GAN: A Hybrid Diffusion-GAN Framework for Facial Attribute Editing*, arXiv 2604.21289（2026）。
官方 repo：[github.com/WeMiHuang/AttDiff-GAN](https://github.com/WeMiHuang/AttDiff-GAN)，**沒有 LICENSE**，我們不複製它的程式碼，只參考它做了哪些設定。

## 0. 先講清楚

官方 repo 只有推論腳本（`manipulate.py`），而且推論要用的檔案也不齊：

* 缺 `model/e_and_f.py`（PriorMapper、RefineExtractor）、`model/unet.py`（改過的語義編碼器）、`SuperNet`
* 缺訓練程式（`training_step` 只有 `return None`）
* 沒有任何權重（`LatRef.ckpt`）

所以這裡的程式是**照論文從頭寫**的。論文沒寫、官方程式有的，照官方程式；兩邊都沒寫的，是我的假設，列在第 2 節。結果跟論文的 Table II / III 可能有差距，差多少要跑完才知道，這份文件不預先宣稱能重現。

DiffAE（MIT 授權）也不複製：程式在執行時從你 clone 的 DiffAE 匯入 `model/`、`diffusion/`，網路結構照它的 `ffhq256_autoenc` 設定建立，不經過它需要 pytorch-lightning 的 `experiment.py`。

## 1. 檔案

| 檔案 | 作用 |
|---|---|
| `models/attdiff_gan.py` | M、E、F（凍結的 DiffAE 編碼器 + Translator）、D、DiffAE 分類器 C、cDDIM 反演 / 生成、臉部遮罩 |
| `scripts/attdiff_gan_prepare.py` | CelebA-HQ 切分 27,176 / 2,824、標籤、測試集解析遮罩 |
| `training/train_attdiff_gan.py` | 訓練；`--check` 檢查 DiffAE 權重、編碼器切分、分類器 |
| `scripts/attdiff_gan_edit.py` | 測試集 6 個任務，latent-guided 和 reference-guided 都做（同一個反演共用） |
| `scripts/attdiff_gan_eval.py` | FID + ResNet-18 Acc，排成 Table II / III，旁邊放論文數字 |
| `scripts/run_attdiff_gan.sh` | 以上全部，一行指令，可中斷重跑 |

## 2. 每個部分的來源

| 部分 | 設定 | 來源 |
|---|---|---|
| 底模型 | DiffAE ffhq256_autoenc，UNet 和語義編碼器凍結 | 論文 IV-B |
| F | 編碼器 Input Blocks → **Translator** → Middle Blocks → Output Layer；只有 Translator 訓練 | 論文 III-B |
| f 的大小 | 512 × 4 × 4（Input Blocks 的輸出） | DiffAE 結構決定 |
| Translator | HiSD 式：1×1 → AdaIN 殘差塊 → 特徵 + 軟遮罩，f' = feat·m + f·(1−m)；每個 tag 一個 | 論文說「照 [34] HiSD」；塊數 6、寬 512 是**假設** |
| M | z（4 × 32）的 token + 輸入圖 CNN 先驗的 token → 每個 tag 一個 Transformer → z token 串接 → 每個 (tag, 屬性) 一個 Linear | 論文 III-A；z 形狀 (B,4,32)、先驗來自 E 的 CNN：官方 `manipulate.py` |
| E | CNN 特徵切 patch + 每個 tag 一個可學 token → Transformer → 每個 tag 一個 Linear | 論文 III-A |
| CNN、Transformer 大小 | StarGAN v2 式殘差 CNN 到 8×8；d 512、8 頭、M 和 E 各 4 層；style 256 維 | **假設** |
| D | Conv → 2 個 Down Block（LReLU-Conv-AvgPool-LReLU-Conv）→ 每個 (tag, 屬性) 一個輸出 | 論文 III-C；捷徑分支是**假設**（HiSD 有） |
| 損失 | L_rec（式 3）、L_adv（式 4，log 形式 = BCE，生成器用非飽和形式）、L_cls（式 5），權重全 1 | 論文 III-E |
| L_cls 的 C | DiffAE 自己的 CelebA-HQ 線性分類器（`ffhq256_autoenc_cls`），在 c 上；l = 原圖 3 個屬性標籤、tag i 換成 j' | 論文沒說 C 是誰：**假設**（DiffAE 正好提供在 c 上的分類器） |
| 最佳化 | Adam，E、T、D 1e-4，M 1e-6；batch 16；60 epoch；256×256 | 論文 IV-B |
| Adam betas | (0, 0.99) | **假設**（HiSD / StarGAN v2） |
| 取樣 | 每步抽 tag i、來源屬性 j，batch 全是 (i, j) 的圖，目標 j' 隨機（可等於 j） | **假設**（HiSD；`--target flip` 改成一定翻轉） |
| EMA | M、E、T 的 0.999 EMA，測試預設用它 | **假設**（HiSD 系方法都有；`--which raw` 用原始權重） |
| 初始化 | kaiming | 官方 `weights_init('kaiming')` |
| 1 epoch | ceil(27,176 / 16) = 1,699 步，共 101,940 步 | 依論文換算 |
| 推論步數 | 反演、生成各 100 步 DDIM | 官方模板 `T_eval = 100` |
| 碼的混合 | c = c0 + 0.9 (c_edit − c0)，c0 = DiffAE 原本的碼 | **官方程式**（論文寫的等於 1.0）：`--alpha` |
| 遮罩 | CelebAMask-HQ 解析圖，臉部以外（背景、眼鏡、帽子、衣服…）在倒數第 5、4 步（索引 4、3，0 = 最後一步）換回加噪到該步的原圖 | **官方程式** `sample_mask`（論文沒寫）：`--no_mask` 關掉 |
| DiffAE 權重 | EMA | DiffAE 自己的 notebook 用 EMA；官方 AttDiff 用 `model.model`，可能是非 EMA：`--diffae_weights model` |

參數量：新網路 E 25.2M、M 41.9M、T 96.8M、D 12.3M，加 DiffAE 168.5M。論文 Table IV 寫總共 726.5M，它的 Transformer 比我們大很多，但論文沒給大小。

## 3. 評估（Table II / III）

* 測試集 2,824 張，6 個任務：+Smile 用沒有笑的圖、−Smile 用有笑的圖，以此類推。
* **Acc**：編輯後 ResNet-18 判定成目標屬性的比例。判定器用這份切分的訓練集訓練（論文：測試集 95.0%）；腳本會印出判定器在真實測試圖上的準確率，可以對照 95.0%。
* **FID**：編輯圖 vs 有目標屬性的真實測試圖（`--fid_ref all_test` 改成全部測試圖）。論文只寫「跟過去方法一樣」，HiSD / VecGAN++ 系是跟目標屬性的真實圖比，這是**推定**。
* latent-guided：每張圖一個 z。reference-guided：每張圖隨機配一張有目標屬性的測試圖，配對存在 `manifest.json`。

## 4. 要準備的東西

1. DiffAE 程式（只用來匯入網路定義）：

```bash
git clone https://github.com/phizaz/diffae ~/diffae
```

2. DiffAE 權重，從它 README 的 Checkpoints 連結（Google Drive）下載：「DiffAE (autoencoding only): FFHQ256」放到 `~/diffae/checkpoints/ffhq256_autoenc/last.ckpt`，「DiffAE's classifiers: FFHQ256's latent on CelebAHQ」放到 `~/diffae/checkpoints/ffhq256_autoenc_cls/last.ckpt`。用 gdown：

```bash
pip install gdown && cd ~/diffae && mkdir -p checkpoints && gdown --folder https://drive.google.com/drive/folders/1-5zfxT6Gl-GjxM7z9ZO2AHlB70tfmF6V -O checkpoints/ffhq256_autoenc && gdown --folder https://drive.google.com/drive/folders/117Wv7RZs_gumgrCOIhDEWgsNy6BRJorg -O checkpoints/ffhq256_autoenc_cls
```

3. CelebAMask-HQ（[github.com/switchablenorms/CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)），要有 `CelebA-HQ-img/`、`CelebAMask-HQ-attribute-anno.txt`、`CelebA-HQ-to-CelebA-mapping.txt`、`CelebAMask-HQ-mask-anno/`。

4. CelebA 的 `list_eval_partition.txt`（CelebA 官網 Eval 資料夾，或 Kaggle 版的 `list_eval_partition.csv`，兩種格式都吃）。

5. `pip install torchmetrics torch-fidelity scipy`（FID）。

## 5. 指令（在 `sdflow` 環境）

全部一次跑（會先等其他訓練和 h-Edit 跑完、GPU 空出來；中斷後同一行重跑會接著做）：

```bash
cd ~/d2f && conda activate sdflow && CELEBAMASK=<CelebAMask-HQ 資料夾> PARTITION=<list_eval_partition.txt> nohup bash scripts/run_attdiff_gan.sh > attdiff_gan.log 2>&1 &
```

進度：`logs/attdiff_gan/status.txt`。建議先 `STOP_AFTER=3` 跑到檢查為止，看 `logs/attdiff_gan/3_check.log`：

* `max |diff|` 應該是 0 左右（編碼器切三段沒切錯）
* DiffAE 分類器在真實測試圖上的準確率應該明顯高於 50%（分類器權重、正規化、屬性編號都對）
* 切分是 27,176 / 2,824

訓練 log 每 100 步印 `rec adv_g cls d acc_trg d_real` 和剩餘時間；`acc_trg` 是 DiffAE 分類器認為編輯後的碼有沒有達到目標屬性，應該要隨訓練上升。

## 6. 時間（3090，估計，跑起來以 log 為準）

* 訓練：每步只有一次凍結編碼器前向 + 小網路，不跑擴散模型。101,940 步，估計數小時到半天。
* 編輯：每張圖每個 tag 反演 100 步 + 兩種模式各生成 100 步 = 300 次 UNet；8,472 組（2,824 × 3 個 tag），估計 10 到 15 小時。`EDIT_ARGS=--fp16` 大約快一倍，但不是官方設定。
* 先跑 smoke（每任務 16 張）看 `s per image`。

## 7. 跟我們的比較

這一輪只做「把論文數字跑出來」。它的評估是 CelebA-HQ 256、自己的切分、FID + ResNet-18 Acc，跟我們的協議（StyleGAN2 1024、共識臉、R50 7 點）不同。要放進我們的 7 點表，需要一個強度旋鈕；`--alpha`（碼往編輯方向走多遠）是自然的選擇，但那是另外的實驗，等重現的數字出來再決定。

## 8. 先校準量尺：DiffAE 基線（`BASELINE=diffae`）

論文 Table II 有 DiffAE 一列（平均 FID 34.06、Acc 91.60）。DiffAE 有官方權重和官方編輯法（`manipulate` notebook：在正規化的語義碼上沿分類器權重方向走 ±scale·√512），完全不依賴我們重寫的 AttDiff-GAN。所以用我們的切分、判定器、FID 量 DiffAE，如果接近論文那一列，就證明**評估協議跟論文一致**；之後 AttDiff-GAN 跟論文的差距，才能歸因到模型本身。

論文沒寫 DiffAE 用多大的 scale（notebook 示範 0.3），所以掃 0.2、0.3、0.4、0.5，再**在論文的 Acc 讀我們的 FID**（在相鄰兩個 scale 之間內插，跟我們主表 7 點的讀法一樣），跟論文的 FID 比。每張測試圖只反演一次，三個任務、所有 scale 共用。

結果：`output/attdiff_gan/diffae_baseline/calibration_target_test.md`。判讀：

* 各任務差幾個 FID 點、正負不一：量尺一致。
* 全部偏同一個方向、差很多：FID 的參考集或實作不同，改用 `--fid_ref all_test` 再打一次分比較。
* 「below our smallest scale / not reached」：論文的 Acc 落在我們 scale 範圍外，用 `SCALES` 加小或加大的值重跑（已做完的會跳過）。

## 9. 全自動一包（`scripts/run_attdiff_all.sh`）

一行指令跑完全部，中斷後同一行重跑會接著做：

```bash
cd ~/d2f && conda activate sdflow && CELEBAMASK="<CelebAMask-HQ資料夾>" PARTITION="<list_eval_partition.txt>" nohup bash scripts/run_attdiff_all.sh > attdiff_all.log 2>&1 &
```

進度在 `logs/attdiff_all/status.txt`，最後的報告在 `output/attdiff_gan/REPORT.md`（每個階段完成、或在關卡停下時都會更新）。

所有自動決定都由 `scripts/attdiff_gan_report.py` 裡**事先寫死的規則**做，規則只會處理量法和流程，**不會因為 AttDiff-GAN 的結果去改它的設定**：

| 情況 | 自動處理 |
|---|---|
| 判準 | 第一次啟動時寫入 `criteria.json`（有時間戳），之後不再覆寫 |
| 判定器在真實測試圖平均 < 90% | 停下（Acc 無法跟論文比） |
| 論文的 Acc 落在 DiffAE 強度範圍外 | 自動補小或大的強度重跑，最多 2 次 |
| FID 參考集 | 兩種都算，**只用 DiffAE 校準**選跟論文較接近的那個，寫進 `protocol.json`，在 AttDiff-GAN 打分之前就固定 |
| 訓練出現 NaN | 停下（保留最後正常的 checkpoint） |
| 訓練後 smoke 編輯平均 Acc < 50% | 停下，不浪費 15 小時編輯（訓練失敗，要人看） |
| 主結果出來後 | 自動跑 3 個敏感度實驗（α 1.0、不加遮罩、不用 EMA） |
| `EXTRA=1` | 另外重新訓練「一定翻轉」和第二個種子 |

停下來的時候 `status.txt` 最後一行會寫原因和要看哪個 log。

## 10. v1（照論文文字）的結果與 v2 的修改（2026-12-08）

### v1：照論文的損失訓練，E 退化

訓練 101,940 步正常結束（acc_trg 0.95、判別器穩定），但試編 16 張 × 6 任務，ResNet-18 判定的 Acc：latent 引導 39.6%、reference 引導 8.3%（論文 96.6%、96.4%）。`scripts/attdiff_gan_diagnose.py` 量語義碼沿 DiffAE 分類器方向移動多少（換成 DiffAE 編輯強度的單位）：

| | latent 引導 | reference 引導 |
|---|---|---|
| 相當於 DiffAE 的強度（中位數） | 0.045–0.132 | **0.000**（其他方向也是 0） |
| DiffAE 分類器 C 說已達成 | 34–98% | 2–28%（等於沒改） |
| 我們的 DiffAE 在該強度的判定器 Acc | 16–56%（與實測一致） | 0% |

原因：論文的損失裡，E 只靠重建項學習。E 找到捷徑，輸出一個讓 T 原封不動的碼：自我重建 T(f, E(x)) = f 直接滿足，循環項 T(T(f, s′), E(x)) = f 就退化成 |f′ − f|，**變成懲罰編輯幅度**。L_cls 用線性分類器，只要跨過邊界就滿足，於是編輯停在剛過邊界、圖上幾乎看不出來的地方。

### v2：兩項修改（其餘照論文）

| 修改 | 依據 |
|---|---|
| E 改讀凍結 DiffAE 編碼器的特徵 f（4 × 4 × 512，16 個 patch），CNN 只負責 M 的先驗（學習率同 E，1e-4） | 官方程式碼：參考圖先過 `encoder2`（編碼器的複本）取 2D 特徵，再由 fusion 模組抽風格碼 |
| 加 HiSD 的風格重建 L_sty = ‖E_i(f′) − s′‖₁，權重 1 | 論文說 Translator 照 HiSD [34]；風格重建是 HiSD 防止 E 退化的標準損失。E 讀特徵，才能在不跑擴散模型的前提下讀「編輯後」的特徵 |

訓練 log 多兩個監控值：`move`（編輯幅度，相對於 |f|）和 `ref_ratio`（把 E 從編輯後特徵讀回的碼再套一次，跟原編輯量的比；約 1 = E 帶著編輯資訊，約 0 = 退化，v1 的情況）。

`--paper_literal` 可重現 v1（`--e_input image --w_sty 0`）。v1 的權重、試編和診斷保留在 `output/attdiff_gan/v1_paper_literal/`，報告要並列：照論文文字實作的結果，以及 v2 加了哪兩項、為什麼。
