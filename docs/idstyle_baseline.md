# ID-Style（CVIU 2024）當作比較方法：怎麼跑

ID-Style：Mohammadbagheri et al., *Identity-preserving Editing of Multiple Facial Attributes by Learning Global Edit Directions and Local Adjustments*, CVIU 246 (2024) 104047，[arXiv 2309.14267](https://arxiv.org/abs/2309.14267)。
官方程式碼 [github.com/najmemhmdb/ID-Style](https://github.com/najmemhmdb/ID-Style)。

ID-Style 和其他重訓的 baseline（AdaTrans、GradCtrl、PluGeN、LT、StyleFlow）一樣，**用我們的資料重訓**，再用同一支 `scripts/editing_curves.py` 評分。
我們沒有用官方的 checkpoint，因為它是用另一份資料、另一個分類器訓練的。

## 1. 架構：照官方程式碼逐行重寫

`models/idstyle.py` 和官方 `core/model.py` 對過數值。換成同一組權重後：

- 前向輸出完全一樣。
- 可訓練參數一樣多：4 個屬性時是 791,894。
- direction、neighbourhood、sparsity 三個 loss 和官方算出的值一樣。

| 元件 | 內容 |
|---|---|
| LGD | 每個屬性一個 512 維全域方向 P_m，用 L1 正規化 |
| IAIP | w+ 接上 sinusoidal PE（18×1024）→ LayerNorm → row FC 1024→512 → column FC 18→18 → row FC 512→512，每層後接 ReLU |
| EDA | Δw_m = c_m · mask_m ⊙ (P_m/‖P_m‖₁ ⊙ (1 + l_ft))，c_m = +1 加 / −1 移除 |

## 2. 訓練：照官方配方，不幫它調參

| 項目 | 設定 | 來源 |
|---|---|---|
| loss | 2·cls + 0.3·nb + 1·sparsity + 1·direction + 5·id | `train.sh`、論文 4 節 |
| cls | 每個屬性各翻轉一次，BCE 只看被翻轉的那個屬性 | `core/solver.py` |
| id | 每步只對一個屬性的編輯算（step mod M 輪流） | `core/solver.py` |
| 最佳化 | AdaBelief lr 1e-3、betas (0.98, 0.98)、eps 1e-16、wd 1e-5 decoupled；warm-up 1000 步後 cosine 降到 1e-8 | `core/solver.py` |
| 步數 | batch 2、100k iterations、seed 1234 | `train.sh` |

## 3. 和官方不一樣的地方（都寫進 `config.json` 的 `deviations`）

| 項目 | 我們 | 官方 | 理由 |
|---|---|---|---|
| 屬性 | `--attrs`，預設 15 20 39 31 5 | 寫死 Gender、Glasses、Age、Smile | 和其他方法編輯同一組屬性 |
| layer embedding | `hybrid`：有官方遮罩的屬性用官方遮罩，沒有的用論文 Eq. 5 的可學習 sigmoid(E) | 凍結的手設遮罩：Male 0–7、Eyeglasses 2–3、Young 4–7、Smiling 4–5 | 論文說可學習，但官方程式是寫死的。Bangs（5）沒有官方遮罩，**論文要註明它用 Eq. 5** |
| 屬性分類器 | 我們的 r34 teacher | 它自己的 StarGAN-v2 discriminator | 和我們的模型、其他 baseline 用同一個監督訊號 |
| ID loss | facenet VGGFace2（`common/id_loss.py`） | IR-SE50 ArcFace | 官方的 IR-SE50 就是評估的 id_arc 評審。照用的話 ID-Style 等於直接在評估指標上訓練，所以和其他 baseline 一樣改用 facenet |
| ID 的參考圖 | G(w) 重建，antialiased bicubic 縮到 256 | 資料集圖片（就是 StyleFlow 抽樣 latent 的 G(w)） | 同一個量，換成 e4e latent |
| 資料 | train split 的 e4e W+ 和 r34 標籤 | StyleFlow 的 10k 抽樣 latent | 所有方法同一份資料 |

`--layer_embedding official` 只用官方遮罩，屬性沒有遮罩時會報錯。`--layer_embedding learnable` 全部屬性都用 Eq. 5。

## 4. 強度

ID-Style 沒有強度輸入，訓練時學的就是一次完整的編輯。
`--scales` 是 Δw 的倍率 α，α = 1 是它訓練出來的那個編輯，也就是論文表格的設定。掃 α 的做法和論文 Fig. 9 改 intensity 相同。
和其他方法一樣，在同一個 R50 準確率下讀數字（`comparison_table.py --target_acc`），**不要拿 α 和別的方法的 scale 直接對比**。如果需要它「原本的樣子」，另外報 α = 1 的那一點。

## 5. 指令

**比較用的主版本是 `--layer_embedding learnable`**（`output/baselines/idstyle_learnable`）。
官方的凍結遮罩只讓 Eyeglasses 動第 2–3 層，用我們的 teacher 訓練 100k 步 cls_15 一直停在 ~7.0，Eyeglasses 在所有 α 都是 0%。
換成論文 Eq. 5 的可學習 layer embedding 後，約 1000 步 cls_15 就降下來，α = 1 時 Eyeglasses 99.2%。
官方遮罩版（`output/baselines/idstyle`）只放在補充資料，說明差異來自遮罩。

```bash
pip install adabelief-pytorch
python training/train_idstyle.py --out ./output/baselines/idstyle_learnable \
    --attrs 15 20 39 31 5 --layer_embedding learnable
```

```bash
# 曲線（和其他方法同一組臉、同一組評審）→ <curves>/idstyle_learnable_off500.csv
RUN=output/<run> STEP=<step> FACE_SET=consensus METHODS="idstyle_learnable" \
    bash scripts/run_heldout_curves.sh
```

`run_consensus_pipeline.sh`、`accuracy_ladder.py`、`method_table.py`、`plot_all_methods.sh` 都已經讀 `idstyle_learnable_off500.csv`；
`IDSTYLE_DIR` 可改模型路徑，`pack_eval_bundle.sh` 用 `IDSTYLE=` 指定要打包的資料夾。

```bash
# 補強度（例：Eyeglasses 在 α 0.5→1.0 之間跳太快）：另存一份再合併
python -m scripts.editing_curves --checkpoint_dir output/<run> --step <step> \
    --method idstyle --idstyle_dir ./output/baselines/idstyle_learnable \
    --scales 0.6 0.65 0.7 0.8 0.85 0.9 [和主曲線相同的評審 / 臉的參數] \
    --out_csv <curves>/idstyle_learnable_extra.csv
python -m scripts.ladder_check merge <curves>/idstyle_learnable_off500.csv \
    <curves>/idstyle_learnable_extra.csv --out <curves>/idstyle_learnable_off500.csv
```

## 6. 論文要寫的

- ID-Style 是用我們的資料、generator、teacher、ID 網路重訓的，超參數照官方 `train.sh`。
- 第 3 節那幾項差異。主版本所有屬性都用論文 Eq. 5 的可學習 layer embedding（官方程式碼是寫死的遮罩，Eyeglasses 在它的第 2–3 層學不起來）。
- 訓練量：100k × batch 2 = 20 萬個 latent，每個做 M 次編輯。
