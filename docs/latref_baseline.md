# LatRef-Diff 當作比較方法：怎麼跑

LatRef-Diff：Huang et al., *LatRef-Diff: Latent and Reference-Guided Diffusion for Facial Attribute Editing and Style Manipulation*。
官方程式碼 [github.com/WeMiHuang/LatRef-Diff](https://github.com/WeMiHuang/LatRef-Diff)（commit 993d5f0），以 DiffAE 為基礎，有釋出權重（`checkpoints/ffhq256_autoenc/LatRef.ckpt`）。

我們**不改寫它的方法**：`scripts/latref_run.py` 在它自己的環境裡 import 官方程式碼，逐行照官方 `manipulate.py` 呼叫：建模型、載權重、反演、mapper、`sample_mask`。官方程式碼只有兩行變成可以設定，預設值都是官方行為：

1. 強度係數（官方固定 0.9，見第 2 節）。
2. 遮罩迴圈每一步抽的 `q_sample` 雜訊改成每張臉各自抽（分佈一樣是 N(0, I)），見第 3 節的「隨機性」。

另外一次跑很多張（官方一次一張）。強度 0.9、雜訊走官方抽法時，輸出和官方 `manipulate.py` 逐像素一模一樣，第 4.4 節的檢查會證明這一點。

## 1. 用的是哪個版本

| 項目 | 設定 | 來源 |
|---|---|---|
| 權重 | 官方釋出的 `LatRef.ckpt` | README |
| 屬性 | Male（tag 0）、Young（tag 1）、Smiling（tag 2） | `templates.py` 的 `tags`，釋出的模型只有這三個 |
| 方向 | 加上 = `t_attribute` 1，移除 = 0 | `manipulate.py` 的 domains |
| 引導 | latent guidance：z ~ N(0, I)，形狀 (B, 4, 32)，經過該屬性的 mapper | `manipulate.py` 預設 `guidance = 'latent'` |
| 遮罩 | `use_mask = True`：512×512、19 類的人臉分割圖（CelebAMask-HQ 類別順序） | `manipulate.py` 預設 |
| 取樣 | DDIM，反演和生成都是 `T_eval` = 100 步，eta 0 | `templates.py` 的 `autoenc_base` |
| 前處理 | `Resize(256)`、`ToTensor`、`Normalize(0.5, 0.5)` | `manipulate.py` |
| 解析度 | 模型原生 256×256 | `ffhq256_autoenc` |

**不用 reference guidance**：它要為每一次編輯挑一張參考照片，比較協定沒有公平的挑法，其他方法也沒有這個輸入。

**遮罩怎麼來**：官方範例的遮罩 `imgs/10912.png` 是 CelebAMask-HQ 的人工標註。我們的臉沒有標註，所以用評估已經在用的 BiSeNet（`./data/parsing_bisenet.pth`）來分割，再把類別編號從 BiSeNet 的順序轉成 CelebAMask-HQ 的順序（`scripts/latref_masks.py` 的 `BISENET_TO_CELEBAMASK`）。`diffusion/base.py` 讀的是後者：1 皮膚、2 鼻子、4/5 眼睛、6/7 眉毛、8/9 耳朵、10 嘴、11/12 嘴唇、13 頭髮、17 脖子。不轉換的話，它會把鼻子當嘴巴。第 4.5 節的檢查會拿官方範例照片比對轉換後的結果。

## 2. 強度

LatRef-Diff 沒有強度參數。官方模型在 `model/unet_autoenc.py` 的 `BeatGANsAutoencModel.forward` 裡，把語意碼往預測的方向固定移動 0.9：

```python
cond = cond_ + 0.9*direciton
```

我們把這個 0.9 當作強度係數 λ 來掃（`--strengths`，預設 0、0.3、0.6、0.9、1.2、1.6、2.0）：

* **只改生成那一趟**，反演維持官方的 0.9。所以每張臉 × 屬性只反演一次，所有強度共用，同一張臉的不同強度只差 λ；z 也是每張臉 × 屬性固定一個，所有強度共用。
* λ = 0.9 就是官方的輸出（它的原生操作點），λ = 0 是不編輯、只做反演再生成，也就是 LatRef-Diff 本身的重建底線，跟 h-Edit 的 s0 一樣一起打分。
* 做法是把那一行的常數換成一個變數，函式的其他部分逐字不動：腳本從官方原始碼重新編譯這個 `forward`，並檢查那一行剛好出現一次（commit 不同就會停下）。執行時會印出 `[patch] ...` 兩行，說明改了哪兩行。

論文要寫清楚：λ 是我們為了畫曲線加的旋鈕，官方點是 λ = 0.9。比較跟其他方法一樣，用 matched accuracy（同一個 R50 準確率下比 ID、LPIPS 等），不要比同一個數字的強度。

## 3. 跟其他方法公平比較的做法

* **同一批臉、同一個要求方向**：由 `editing_curves.py` 匯出，規則跟其他方法完全相同（共識臉、保留測試臉 offset 500）。LatRef-Diff 編輯的是 e4e 重建圖（1024 → 面積平均縮到 512 → 它自己的 Resize 到 256）。
* **只有三個屬性**：匯出和打分都加 `--only_attrs 20 39 31`。每個屬性挑臉的規則是各自獨立的，所以這三個屬性的臉和其他方法 5 屬性曲線裡的同一屬性是同一批。CSV 裡的「All」只平均這三個屬性，**不能直接和其他方法 5 屬性的 All 比**，要逐屬性比，或拿其他方法同樣三個屬性的平均。表格裡 Eyeglasses、Bangs 寫 N/A。
* **同一套評審**：輸出由 `editing_curves.py --method images` 打分，R50、r18、ArcFace、區域保持、背景 PSNR 全部是同一段程式。
* **解析度**：LatRef-Diff 只能輸出 256。評審本來就在 256 上讀，所以不吃虧；但 512 的重建圖縮到 256 再放大，對 LPIPS、背景 PSNR 有一點影響，λ = 0 那一點會把這個底線量出來。
* **隨機性**：z 由每張臉 × 屬性的種子決定，所有強度共用。DDIM 本身是確定的（eta 0），只有官方遮罩迴圈裡每一步的 `q_sample` 雜訊會用到亂數。官方一次抽整個批次的雜訊，所以一張臉的背景會跟「同批還有哪些臉」有關（我們的測試裡差很多）；官方一次只跑一張，所以沒有這個問題。我們改成每張臉用自己的種子抽（每個強度重新開始），分佈完全一樣。結果是：一張臉的圖和 `--batch`、中斷後續跑的順序都無關，同一個 `--seed` 就會得到同樣的圖。

## 4. 指令

以下 `~/d2f` 是這個專案，`~/LatRef-Diff` 是官方程式碼。`sdflow` 是這個專案的環境，`latref` 是新建的 LatRef-Diff 環境。

### 4.1 下載官方程式碼

```bash
git clone https://github.com/WeMiHuang/LatRef-Diff ~/LatRef-Diff && cd ~/LatRef-Diff && git log --oneline -1
```

應該看到 `993d5f0`。不是的話，告訴我是哪個 commit。

### 4.2 建環境（一次）

官方 `cog.yaml` 寫的是 CUDA 10.2 + torch 1.9.1，新顯卡跑不了，所以換成同一代、pytorch_lightning 1.7 支援的 torch 1.12.1（CUDA 11.3）。先確認顯卡：

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

compute_cap 是 8.x（RTX 30/40 系列、A100 等）就照下面做；是 9.0 或 12.x（H100、RTX 50 系列），先告訴我，要換別的 torch。

```bash
conda create -n latref python=3.8 -y
```

```bash
conda activate latref && pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

```bash
conda activate latref && python -m pip install "pip<24.1" && pip install pytorch_lightning==1.7.0 torchmetrics==0.11.4 numpy==1.21.5 Pillow==9.2.0 einops lmdb tqdm "protobuf<=3.20.3" gdown
```

pip 24.1 起不接受 pytorch_lightning 1.7.0 的套件資訊（`torch (>=1.9.*)` 寫法），會報 `No matching distribution found`，所以先把這個環境的 pip 降到 24.1 以下。

不要裝 xformers：官方環境沒有它，有它的話 attention 會走另一條路，數值會不一樣（腳本偵測到會提醒）。

檢查環境：

```bash
conda activate latref && cd ~/LatRef-Diff && python -c "import torch, templates; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); templates.LitModel(templates.ffhq256_autoenc()); print('OK')"
```

### 4.3 下載權重

```bash
conda activate latref && cd ~/LatRef-Diff && gdown --folder https://drive.google.com/drive/folders/1RgHAGFYy-KvT266AV8SuSI2Gba9e5Ap1 -O checkpoints_download && find checkpoints_download -type f -exec ls -la {} \;
```

把列出來的 `LatRef.ckpt` 放到 `checkpoints/ffhq256_autoenc/`（`<路徑>` 換成上面列出的位置）：

```bash
cd ~/LatRef-Diff && mkdir -p checkpoints/ffhq256_autoenc && mv <路徑>/LatRef.ckpt checkpoints/ffhq256_autoenc/ && ls -la checkpoints/ffhq256_autoenc/
```

gdown 被 Google 擋（"Too many users"、"Cannot retrieve the public link"）的話，用瀏覽器打開 README 的 Google Drive 連結，手動下載後放到同一個位置。

### 4.4 先跑官方 `manipulate.py`，再證明我們的腳本跟它一樣

官方範例：在 `imgs/10912.jpg` 上加 Smile。一定要在 `~/LatRef-Diff` 裡跑（它用相對路徑），它會固定用第 0 張 GPU：

```bash
conda activate latref && cd ~/LatRef-Diff && python manipulate.py && ls -la test/Smile_without2Smile_with/latent/
```

打開 `test/Smile_without2Smile_with/latent/10912.jpg`，應該是同一個人、變成在笑。接著用我們的腳本、照官方的亂數順序重做一次，逐像素比對：

```bash
conda activate latref && cd ~/d2f && python scripts/latref_run.py --latref_dir ~/LatRef-Diff --check_official ~/LatRef-Diff/test/Smile_without2Smile_with/latent/10912.jpg
```

要看到 `PASS`。印出來的 `checkpoint: N missing keys` 那幾行也貼給我：官方用 `strict=False` 載入，不會告訴你權重有沒有缺。如果 model / extractors / mappers 有缺，那些網路是隨機初始化的，官方的輸出也一樣會壞。

### 4.5 檢查遮罩的類別轉換（`sdflow` 環境）

```bash
conda activate sdflow && cd ~/d2f && python -m scripts.latref_masks --check ~/LatRef-Diff
```

會印出每個類別的 IoU，以及 LatRef-Diff 實際使用的區域 IoU，要大於 0.9（官方遮罩是人工標註，不會 100%）。我用 facexlib 的 `parsing_bisenet.pth` 測過：區域 IoU 0.979，每個類別都對到 CelebAMask-HQ 裡同名的類別。並排的圖在 `output/latref_check/mask_region_theirs_ours.png`。

### 4.6 匯出臉、做遮罩（`sdflow` 環境）

RUN、STEP 用你其他方法跑曲線時的同一組：

```bash
conda activate sdflow && cd ~/d2f && python -m scripts.editing_curves --checkpoint_dir output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --only_attrs 20 39 31 --method images --images_export --images_dir ./output/latref
```

```bash
conda activate sdflow && cd ~/d2f && python -m scripts.latref_masks --images_dir ./output/latref
```

### 4.7 先試每個屬性 2 組，量速度（`latref` 環境）

```bash
conda activate latref && cd ~/d2f && python scripts/latref_run.py --latref_dir ~/LatRef-Diff --images_dir ./output/latref --per_attr 2
```

最後一行會印出每次編輯幾秒、還要幾小時（試跑的批次比較小，估計會偏長）。打開 `output/latref/edits/<屬性>/s0.9/` 看圖是否合理，`s0` 應該幾乎就是原圖。試跑的圖不用刪，正式跑會直接跳過它們（每張臉的結果和批次無關）。

### 4.8 全部跑完（可中斷，重跑會接著做）

```bash
conda activate latref && cd ~/d2f && nohup python -u scripts/latref_run.py --latref_dir ~/LatRef-Diff --images_dir ./output/latref --batch 4 > latref_run.log 2>&1 &
```

```bash
tail -3 ~/d2f/latref_run.log
```

顯卡記憶體不夠（CUDA out of memory）就改 `--batch 2` 重跑，已經做好的圖會跳過。

### 4.9 打分（`sdflow` 環境）

```bash
conda activate sdflow && cd ~/d2f && RUN=output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long STEP=130000 FACE_SET=consensus METHODS="latref" bash scripts/run_heldout_curves.sh
```

輸出在 `output/curves_consensus/latref_off500.csv`。如果 4.8 用了別的強度，加上 `LATREF_SCALES="..."`，跟跑的一樣。

`accuracy_ladder.py` 的預設方法清單**沒有**加 LatRef-Diff：它只有三個屬性，放進預設清單會讓 `--pool common`（所有方法共有的屬性）縮成這三個，改掉其他表。要畫它，就逐屬性畫，並用 `--run` 列出要放的方法，例如：

```bash
python -m scripts.accuracy_ladder --curves output/curves_consensus --attribute Smiling --run Ours=output/curves_consensus/ours_nocr_off500.csv --run LatRef-Diff=output/curves_consensus/latref_off500.csv
```

## 5. 論文要寫的

* 用官方釋出的權重和程式碼（commit 993d5f0），latent guidance，有遮罩，100 步 DDIM。
* 只有 Male、Young、Smiling 三個屬性（釋出的模型只有這些），Eyeglasses、Bangs 是 N/A。
* 遮罩：官方用 CelebAMask-HQ 的人工標註；我們的臉沒有標註，所以用 BiSeNet 分割，類別編號轉成 CelebAMask-HQ 的順序。
* 強度曲線：把官方固定的語意碼步長 0.9 當成 λ 掃，λ = 0.9 是官方輸出；比較用 matched accuracy。
* 解析度 256（模型原生）。
* （補充材料即可）為了批次處理，遮罩迴圈的 `q_sample` 雜訊改成每張臉各自抽，分佈不變；強度 0.9 時用官方抽法驗證過與官方輸出逐像素相同。
