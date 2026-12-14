# FlowEdit-SD3（Kulikov et al., ICCV 2025）基準方法

腳本：`scripts/kflowedit_run.py`。官方程式碼：github.com/fallenshock/FlowEdit（MIT），測試用的版本是 `2620a93`。

這個方法和 `scripts/flowedit_run.py` 不是同一個。那個是 Li et al. 的「FlowEdit」（yl4467/flow_edit，SD 1.4 上的 h-Edit）。為了分開，表格裡這個方法叫 **FlowEdit-SD3**，資料夾是 `output/kflowedit`。

## 1. 方法和設定

FlowEdit 不做反演。它從原圖出發，每一步沿著「目標提示的速度 − 原提示的速度」（V_tar − V_src）往前走，兩個速度都在原圖加噪後的版本上計算。腳本直接呼叫官方的 `FlowEditSD3`，一行都沒改。外面的模型載入、VAE 編碼（`.mode()`）和解碼，也照官方 `run_script.py` 寫。

固定的設定（論文 Sec. 6 和 `SD3_exp.yaml` 的 SD3 設定）：

| 項目 | 值 |
|---|---|
| 模型 | stabilityai/stable-diffusion-3-medium-diffusers，fp16 |
| 解析度 | 1024 × 1024（論文的圖都是 1024²）。來源用 G 直接輸出的 1024 圖，不是 512 放大 |
| 步數 T | 50 |
| n_avg / n_min | 1 / 0 |
| 原提示 / 目標提示的 CFG | 3.5 / 13.5 |
| 負向提示 | 空字串（官方設定） |
| 提示 | 和 h-Edit、Li et al. FlowEdit 相同的一組原 / 目標描述（`hedit_run.py` 的 PROMPTS） |
| 種子 | 42 加上「臉 × 屬性」的雜湊，每次編輯前重設。續跑、順序不同，結果都一樣 |

**強度：n_max。** 這是論文自己的強度控制（App. C）：前 T − n_max 步不做，編輯路徑變短。n_max = T 走完全程，是最強的編輯。預設掃 10、15、20、25、33（論文預設）、40、50。

**s0：** n_max = 0，不做任何編輯步，回傳原圖的潛向量，所以 s0 就是 VAE 編碼再解碼。這是這個方法還沒編輯前的損失。

另一種強度是 `--knob tar_cfg`：固定 n_max 33，掃目標 CFG（論文表 S1 掃過 13.5、16.5、19.5）。這只當變體，要另外標明。

## 2. 檢查（隨機權重的小 SD3 模型，CPU）

- **和官方一樣：** 官方 `run_script.py` 原封不動執行（只把模型路徑換成小模型），和這個腳本在同一張圖、同一個種子下比較。n_max 0、33、50，以及 CFG 19.5，逐像素差異都是 0。
- **續跑和順序：** 一次跑完，和「先跑一個強度、刪掉一張、留下半寫的 .part 檔、換順序續跑」比較，60 張的最大差異是 0。
- **省顯存模式：** `--offload t5` 和一般模式，60 張的最大差異是 0。
- **設定鎖：** 用不同設定寫進同一個資料夾會被拒絕。來源尺寸和編輯尺寸不同也會被拒絕。

## 3. 3060（12 GB）執行

T5 文字編碼器有 9.5 GB，所以 3060 要加 `--offload t5`：開始時把所有提示編碼一次，T5 一層一層搬進 GPU，然後就把文字編碼器釋放。編輯時 GPU 上只有 transformer 和 VAE，大約 5 GB。圖和不省顯存的模式完全一樣。換到 3090 跑，方法和設定都相同；fp16 在不同顯卡上可能有極小的數值差異，不影響分數。

下面的指令都在 3060 的桌面專案資料夾執行：

```bash
D=/mnt/c/Users/User/Desktop/diff2flow-face-edit-claude-generated-image-score-mismatch-ysovdw
```

### 3.1 同步程式碼

```bash
cd ~/d2f && git checkout claude/sdflow-cleanup-x46eez && git pull && rsync -a --exclude=/.git --exclude=/data --exclude=/output ~/d2f/ "$D"/
```

### 3.2 官方程式碼和模型

```bash
git clone https://github.com/fallenshock/FlowEdit ~/FlowEdit && cd ~/FlowEdit && git log --oneline -1
```

應該看到 `2620a93`。

SD3 medium 要先同意授權：登入 Hugging Face，到 https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers 按同意。fluxspace 環境已經登入過，不用再登入。權杖不要貼給我。

環境沿用 fluxspace（diffusers 0.31.0、transformers 4.45.2，小模型檢查就是用這兩個版本）。下載約 16 GB：

```bash
conda activate fluxspace && huggingface-cli download stabilityai/stable-diffusion-3-medium-diffusers --include "model_index.json" "scheduler/*" "text_encoder/*" "text_encoder_2/*" "text_encoder_3/*" "tokenizer/*" "tokenizer_2/*" "tokenizer_3/*" "transformer/*" "vae/*"
```

### 3.3 匯出 1024 的來源（專案環境）

```bash
cd "$D" && conda activate sdflow && python -m scripts.editing_curves --checkpoint_dir output/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 --method images --images_export --images_size 1024 --images_dir ./output/kflowedit
```

最後應該印出 `exported 495 face x attribute edits`，和其他方法同一批臉。

### 3.4 試跑（每個屬性的增加、移除各 1 張，共 10 組）

```bash
cd "$D" && conda activate fluxspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/kflowedit_run.py --flowedit_dir ~/FlowEdit --images_dir ./output/kflowedit --save_recon --offload t5 --per_dir 1 2>&1 | grep -v "it/s" | tee kflowedit_trial.log
```

每組有 8 張圖（s0 加 7 個 n_max）。日誌會印 GPU 剩多少記憶體，以及每組花多少秒。

### 3.5 試跑評分

```bash
cd "$D" && conda activate sdflow && python -m scripts.editing_curves --checkpoint_dir output/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 1 --method images --images_dir ./output/kflowedit --scales 0 10 15 20 25 33 40 50 --out_csv /tmp/kflowedit_trial.csv 2>&1 | tail -45
```

### 3.6 全部跑完（可續跑，已完成的圖會跳過）

```bash
cd "$D" && conda activate fluxspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python -u scripts/kflowedit_run.py --flowedit_dir ~/FlowEdit --images_dir ./output/kflowedit --save_recon --offload t5 > kflowedit_run.log 2>&1 &
```

### 3.7 正式評分

```bash
cd "$D" && conda activate sdflow && RUN=output/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long STEP=130000 FACE_SET=consensus MAX_PER_ATTR=100 METHODS="kflowedit" bash scripts/run_heldout_curves.sh
```

會寫出 `output/curves_consensus/kflowedit_off500.csv`。`scripts/accuracy_ladder.py` 讀到它就會加上 FlowEdit-SD3 這一列。

## 4. 要注意的地方

- 論文沒有做人臉實驗，也沒有身分指標。它的限制一節提到結構保留很強，大幅改動時會受限。
- 我們的提示很短（「a photo of a man」），論文用的是 LLaVA 產生再人工修改的長描述。所有文字類方法都用同一組短提示，這點是一致的。
