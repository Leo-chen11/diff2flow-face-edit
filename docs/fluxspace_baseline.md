# FluxSpace（CVPR 2025）當作比較方法：怎麼跑

FluxSpace：Dalva, Venkatesh, Yanardag, *FluxSpace: Disentangled Semantic Editing in Rectified Flow Models*, CVPR 2025（pp. 13083–13092）。
官方程式碼 [github.com/gemlab-vt/FluxSpace](https://github.com/gemlab-vt/FluxSpace)（commit `6b57ad9`，MIT 授權）。

它不用訓練，直接在 FLUX.1-dev（12B 參數的 rectified flow transformer）上編輯。編輯發生在 19 個 joint transformer block 的注意力輸出上，分兩部分：
- **細部編輯**：拿「編輯提示詞」（例如 `eyeglasses`）的注意力輸出，扣掉它在「空提示詞」輸出上的投影，得到一個方向。這個方向乘上 λ_fine 加回去，只加在「這個提示詞注意得到的位置」（遮罩門檻 τ_m）。
- **粗略編輯**：把池化的 CLIP 條件往編輯提示詞的方向推 λ_coarse。

論文說 λ_fine 是「可線性調整的強度」，所以它有連續的強度可以掃。

## 1. 能用的部分、不能用的部分

| 項目 | 狀況 | 對我們的影響 |
|---|---|---|
| 編輯 FLUX **生成**的圖（`GenerationPipelineSemantic`） | 完整 | 我們直接用它的 block 和每一步的輸入，程式碼不改 |
| 編輯**真實照片** | 論文 5.3 節說是把 FluxSpace 接進 RF-Inversion（Rout et al., ICLR 2025）：用 RF-Inversion 反演，再用 FluxSpace 的編輯取代 RF-Inversion 原本的提示詞編輯。**這個組合的程式碼沒有釋出**，官方 repo 只能從亂數生成 | 照論文的描述接起來（見下面）。三個部分各自和公開實作逐像素比對過 |
| RF-Inversion 的程式 | 論文只給虛擬碼（Algorithm 1、2 和附錄 C 的超參數），沒有釋出程式碼。FluxSpace 補充材料 C.1 說他們自己用 diffusers 重寫了一份，也沒有釋出。公開的實作是 diffusers 的 community pipeline `examples/community/pipeline_flux_rf_inversion.py`，由 Hugging Face 團隊照論文寫成（檔頭寫「modeled after RF Inversion」）。演算法從加入到現在沒改過，只改過排版、型別和一個預設值（max_shift 1.16 → 1.15；FLUX.1-dev 的設定檔本來就寫 1.15，不影響） | 反演和反向 ODE 逐句照它寫。虛擬碼裡的時間參數和雜訊排程有詮釋空間（σ(t) 怎麼定義、傳給模型哪個時間），我們完全照 community pipeline 的寫法，不自己改 |
| 官方 pipeline 傳入 `latents=` | 會壞：`prepare_latents` 給的 latent_image_ids 少除了 2，token 數對不上 | 不走那條路；RF-Inversion 自己給 ids |
| 官方 pipeline 搭配 `enable_model_cpu_offload` | 不相容：它在 transformer forward 外面呼叫 `transformer.context_embedder`，權重還在 CPU 上就會出錯 | 腳本自己管 GPU 放置（第 5 節） |
| 每個屬性的超參數 | 論文只給 eyeglasses 和 smile（補充材料 C.2）；RF-Inversion 給 gender、age、glasses（附錄 C 表 4） | 其他屬性用論文的預設值，加上我們的選擇（第 2 節，有標出來） |
| 去除屬性 | 論文沒做。官方 `demo.ipynb` 用 `smiling` 配 **λ_fine = −5** 讓笑容變少，同時 λ_coarse 維持 +0.5 | 照 demo：去眼鏡、去瀏海、去笑容都用負的 λ_fine。λ_coarse 的正負號另外試（第 6.6 節） |
| 人臉評估 | 沒有 | 用我們的評審 |
| 亂數 | 官方生成圖固定 seed 0。真實照片的亂數在 VAE 取樣和 RF-Inversion 的目標雜訊 y₁ | 每張臉 × 屬性設一次種子（第 4 節） |

**我們的組合方式**（`scripts/fluxspace_run.py`）：
1. 用 RF-Inversion 的 Algorithm 1（受控前向 ODE）反演來源圖。
2. 跑 Algorithm 2（受控反向 ODE）。每一步的 transformer 呼叫用官方 FluxSpace block，並照官方 `__call__` 設好每一步的輸入：粗略編輯的混合在迴圈前算一次；每一步都重算編輯和空提示詞的 context、編輯用的時間嵌入、block 讀的 `joint_attention_kwargs`。

### 驗證

在 CPU 上建了一個隨機權重的小型 FLUX 來測。它的結構和 FLUX.1-dev 一樣：
- 有 guidance embedding，先 joint block 再 single block，3 軸 RoPE
- CLIP 池化條件加 T5 序列條件，用真的 CLIP 詞表
- VAE 縮 8 倍再 2×2 打包，排程器設定照 FLUX.1-dev
- 存成 FLUX.1-dev 的資料夾格式，讓官方 pipeline 和 community pipeline 都直接 `from_pretrained`

測試環境就是官方 `requirements.txt` 的版本（diffusers 0.31.0、transformers 4.45.2）。

| 檢查 | 內容 | 結果 |
|---|---|---|
| A. FluxSpace 那一半 | 把 RF-Inversion 的控制器關掉（η = 0），從同一個種子的雜訊出發，和官方 `GenerationPipelineSemantic` 比。唯一換掉的是官方迴圈裡的 Euler 步：`scheduler.step` 換成 RF-Inversion 寫的 `latents + v · Δσ`（同一個公式，兩邊唯一不共用的一行）。6 組設定（加眼鏡、負 λ 去眼鏡、smile 從第 5 步開始、man、old、λ=12、遮罩關掉的風格化），bf16 和 fp32 | 逐像素相同（最大差 0）。編輯本身讓圖平均變了 4–33 個灰階 |
| B. RF-Inversion 那一半 | 不編輯（強度 0），和 community pipeline 的 `invert()` + `__call__` 比：同一張圖、同一句描述、同一個種子、同一組 η 排程。5 個屬性 × 加和去，涵蓋三組排程；bf16、fp32，128 和 512 解析度 | 逐像素相同 |
| C. 組合 | 拿 community pipeline（不改），用官方的 `register_transformer_blocks` 把官方 FluxSpace block 裝到它的 transformer 上，再透過它自己的 `joint_attention_kwargs` 和 `callback_on_step_end` 把官方每一步的輸入傳進去：這就是論文說的「接進 RF-Inversion」的字面做法。5 屬性 × 加和去 × 2 個強度，正負 λ 都有 | 20 張全部逐像素相同 |
| block 本身 | 在編輯區間外，官方包過的 block 和 diffusers 原本的 FLUX block 比 | 完全相同（fp32、bf16） |
| 可重現性 | 重跑、只跑一個強度、強度順序反過來、跑到一半砍掉再接著跑、三種 GPU 放置方式（`none`、`swap`、`sequential`） | 全部逐像素相同；砍掉後不留半張圖 |
| 反向對照（確認比對會抓錯） | 種子差 1 → 差 255；λ_coarse 多 0.1 → 差 30；編輯晚一步開始 → 差 18；τ 少一步 → 差 71 | 都抓得到 |

小模型**驗證不了**：真正 FLUX 的速度、記憶體，以及編輯效果好不好。這些要在 3090 上試跑才知道（第 6.6 節）。

## 2. 設定

| 項目 | 設定 | 來源 |
|---|---|---|
| 底模型 | FLUX.1-dev，bfloat16 | 兩篇論文 |
| 步數 | 反演和編輯都 30 步 | FluxSpace 5.1 節；它的補充材料 C.1 跑 RF-Inversion 時也用 30 步 |
| FLUX guidance | 編輯時 3.5；反演時 0、空提示詞 | 兩篇論文；RF-Inversion Algorithm 1、community `invert()` 的預設 |
| 反演控制 γ | 0.5 | RF-Inversion 附錄 C.1（固定值） |
| 文字長度 | max_sequence_length 512 | 兩個 pipeline 的預設（官方 demo 筆記本用 256，README 用預設 512） |
| 解析度 | 512 × 512（匯出的來源就是 512） | 和 h-Edit、FlowEdit 一樣 |
| 反向控制 η（起始步 s、停止步 τ、強度 η） | Male (0, 8, 1.0)；Young (0, 5, 1.0)；Eyeglasses (6, 25, 0.7)；Smiling (0, 5, 1.0)；Bangs (6, 25, 0.7) | RF-Inversion 表 4：gender、age、adding glasses。Smiling 照 FluxSpace 補充材料 C.1 用 age 的設定。**Bangs 沒有公開設定，我們選 glasses 的**（臉上局部加東西） |
| FluxSpace 編輯 | Eyeglasses：λ_coarse 0.8、τ_m 0.5、第 3 步開始。Smiling：0.5、0.5、第 5 步 | FluxSpace 補充材料 C.2 |
| | Male、Young、Bangs：λ_coarse 0.5、τ_m 0.5、第 3 步開始 | 0.5 和 0.5 是論文 5.1 節的預設。第 3 步是 eyeglasses 的值；對 Male 和 Young 沒差，因為控制器在前 8 步和前 5 步用 η = 1，直接拉回原圖，模型的輸出根本沒被用到 |
| 編輯提示詞 | 加：`eyeglasses`、`bangs`、`smiling`、`man`/`woman`、`young`/`old`（目標狀態）。去眼鏡、去瀏海、去笑容：同一個詞，λ_fine 取負 | 單字的寫法照官方範例（`eyeglasses`、`smiling`、`sunglasses`）；負 λ 照官方 demo |
| 基礎提示詞 c | 來源圖的描述，直接用 `hedit_run.py` 的 `PROMPTS` 來源句（例如 `a photo of a serious woman`，主詞 man / woman 由匯出決定）。它也是 RF-Inversion 反向 ODE 的提示詞 | 和 h-Edit、FlowEdit 同一句 |

全部設定寫進 `<images_dir>/fluxspace_config.json`。設定不同的第二次執行會被拒絕，所以一條曲線不會混到兩種設定。要試變體，用 `--edits_json`、`--remove_coarse` 或 `--prompts_json`，輸出到另一個資料夾。

## 3. 強度

掃的是 **λ_fine**（論文式 5，`edit_content_scale`），資料夾是 `s<|λ_fine|>`。預設掃 1、2、3、5、8、12；論文用 5（eyeglasses）和 8（smile），demo 用 3–5。
- λ_coarse 在所有強度都固定成上面的值（論文和 demo 都是這樣：只調 λ_fine）。所以從 s0 到第一個強度，除了細部編輯，也包含了粗略編輯的效果。
- **s0**（`--save_recon`）是同一條流程完全不編輯：反演、控制器、基礎提示詞都一樣，只是沒有 FluxSpace。這是它的底線，代表還沒編輯就已經改掉多少。
- 去除用負號：資料夾一樣叫 `s5`，實際跑的是 λ_fine = −5。
- 比較時一樣用 matched accuracy（R50 40–95%），不要拿 λ_fine 和別的方法的 scale 直接比。

## 4. 跟其他方法公平比較的做法

* **同一批臉、同一個要求方向**：和 h-Edit、FlowEdit 用同一份匯出（共識臉、offset 500、每屬性前 100 張），編輯 e4e 重建圖（1024 → 面積平均縮到 512）。
* **同一句來源描述**：和 h-Edit、FlowEdit 一樣。
* **同一套評審**：輸出由 `editing_curves.py --method images` 打分。
* **隨機性**：每張臉 × 屬性在反演前設一次種子（VAE 取樣和 y₁ 都從這裡抽）。反向 ODE 是確定性的，所以同一張臉的所有強度從同一個結構化雜訊出發，只差在 λ_fine。結果和執行順序、中斷續跑都無關。
* **模型差距要寫清楚**：FLUX.1-dev 有 12B 參數，用的資料比 StyleGAN2 FFHQ 多得多，在 512 的影像空間編輯。這不是資料集不同的問題，而是先驗大很多。論文裡要和 h-Edit、FlowEdit 一起說明這些方法屬於「大型文字轉圖片模型」這一類。

## 5. 硬體、時間、空間

* **GPU**：FLUX.1-dev 的 transformer 在 bf16 是 23.8 GB（22.2 GiB），3090（24 GiB）剛好放得下。文字編碼器只在一開始跑一次，跑完就釋放，不和 transformer 同時佔 GPU。
  * 啟動後會印出 `GPU memory after loading: X of 24.0 GiB free`。如果之後 VAE 那一步出現 `CUDA out of memory`（例如桌面也用這張卡），加 `--offload swap`：VAE 工作時把 transformer 暫時移到 CPU，每張臉多兩次搬移，大約幾秒，圖完全一樣。
  * 3060（12 GB）只能用 `--offload sequential`：transformer 和 T5 文字編碼器都放在 CPU 記憶體（WSL 要約 35 GB），每層用到才搬進 GPU，顯存估計約 2–4 GB，圖和不 offload 完全一樣。很慢（每次 transformer 估計 4–6 秒，3090 約 0.7 秒），適合試跑，正式 500 組要約一週。
  * **3090 目前在跑 FlowEdit（約 13 GB）**，兩個放不下，要等 FlowEdit 跑完再試跑 FluxSpace。下面 6.1–6.5 不需要 GPU，現在就可以做。
* **記憶體（RAM）**：transformer 先載到 CPU 再搬上 GPU，建議 32 GB 以上。用 `free -g` 看。
* **硬碟**：FLUX.1-dev 下載約 34 GB（放在 `~/.cache/huggingface`），用 `df -h ~` 看。
* **時間**（估計，要試跑才準）：每張臉先反演一次（30 次 transformer），之後每個強度再跑 30 次；FluxSpace 在 joint block 多算兩次注意力，大約慢 1.3 倍。3090 上 512 解析度粗估每次 transformer 約 0.7 秒，s0 加 6 個強度大約每張臉 3–4 分鐘，500 組 ≈ 30 小時。試跑（10 組）大約 40 分鐘。

## 6. 指令

`~/FluxSpace` 是官方程式碼，`~/d2f` 是這個專案。

### 6.1 FLUX.1-dev 的下載權限（一次）

FLUX.1-dev 要先同意授權才能下載（非商業授權，研究可以用）：
1. 登入 Hugging Face，到 https://huggingface.co/black-forest-labs/FLUX.1-dev 按同意。
2. 到 https://huggingface.co/settings/tokens 建一個 **Read** 權杖。
3. 下面 6.3 裝好環境後，執行 `huggingface-cli login`，貼上權杖。權杖不要貼給我。

### 6.2 下載官方程式碼

```bash
git clone https://github.com/gemlab-vt/FluxSpace ~/FluxSpace && cd ~/FluxSpace && git log --oneline -1
```

應該看到 `6b57ad9`。

### 6.3 建環境（照官方 README：python 3.12 + `requirements.txt`）

官方的 requirements 沒有寫 torch 版本。這裡用和 diffusers 0.31 同時期的 torch 2.5.1（PyPI 上的 Linux 版本自帶 CUDA 12.4）。下載很大，加上逾時重試：

```bash
conda create -n fluxspace python=3.12 -y
```

```bash
conda activate fluxspace && pip install --default-timeout=120 --retries 10 "torch==2.5.1" && pip install --default-timeout=120 --retries 10 -r ~/FluxSpace/requirements.txt
```

確認：

```bash
conda activate fluxspace && python -c "import sys, os; sys.path.insert(0, os.path.expanduser('~/FluxSpace')); import torch, diffusers, transformers, flux_semantic_pipeline; print(torch.__version__, diffusers.__version__, transformers.__version__, torch.cuda.is_available())"
```

應該印出 `2.5.1+cu124 0.31.0 4.45.2 True`。接著登入：

```bash
conda activate fluxspace && huggingface-cli login
```

### 6.4 下載權重（約 34 GB，可中斷，重跑會接著下）

只下載 diffusers 用的資料夾。根目錄另外有一份 23.8 GB 的單檔 `flux1-dev.safetensors` 用不到，排除掉：

```bash
conda activate fluxspace && huggingface-cli download black-forest-labs/FLUX.1-dev --exclude "flux1-dev.safetensors" "ae.safetensors"
```

### 6.5 臉：直接沿用 FlowEdit 的匯出

FlowEdit 那份匯出就是同一組臉和要求方向，複製過來，保證一模一樣：

```bash
cd ~/d2f && mkdir -p output/fluxspace && cp -r output/flowedit/manifest.json output/flowedit/sources output/fluxspace/ && ls output/fluxspace/sources | wc -l
```

（要重新匯出也可以：把 `docs/flowedit_baseline.md` 5.2 節指令的 `--images_dir` 換成 `./output/fluxspace`。）

### 6.6 試跑：每個屬性的「加」和「去」各 1 組，量速度和記憶體（等 3090 空出來）

```bash
cd ~/d2f && conda activate fluxspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/fluxspace_run.py --fluxspace_dir ~/FluxSpace --images_dir ./output/fluxspace --save_recon --per_dir 1 2>&1 | tee fluxspace_trial.log
```

10 組，每組 7 張圖（s0 加 6 個強度）。要看的：
- `GPU memory after loading` 那一行
- `s per edit`
- 有沒有 `CUDA out of memory`（有的話加 `--offload swap` 重跑，已完成的圖會跳過）

**去除的 λ_coarse 正負號**：官方 demo 去笑容時 λ_coarse 維持正的，但粗略編輯是「往這個詞推」，可能和去除互相抵消。為了確認，另外試兩個變體（只跑去除，每屬性 1 組，大約 15 分鐘）：

```bash
cd ~/d2f && conda activate fluxspace && for v in zero flip; do mkdir -p output/fluxspace_rc$v && cp -r output/fluxspace/manifest.json output/fluxspace/sources output/fluxspace_rc$v/ && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/fluxspace_run.py --fluxspace_dir ~/FluxSpace --images_dir ./output/fluxspace_rc$v --remove_coarse $v --directions remove --attributes Smiling Eyeglasses Bangs --per_dir 1; done
```

### 6.7 總覽圖（任何環境都能跑）

```bash
cd ~/d2f && python scripts/strength_grid.py --images_dir ./output/fluxspace
```

```bash
cd ~/d2f && python scripts/strength_grid.py --images_dir ./output/fluxspace ./output/fluxspace_rczero ./output/fluxspace_rcflip --directions remove --attributes Smiling Eyeglasses Bangs --out "$(xdg-user-dir DESKTOP)/fluxspace_remove_grid.jpg"
```

桌面上會有 `fluxspace_grid.jpg` 和 `fluxspace_remove_grid.jpg`，上傳給我。

### 6.8 用評審打分試跑結果（`sdflow` 環境）

只對試跑的臉打分（每屬性 1 張，所以每格準確率只會是 0% 或 100%，主要看從哪個強度開始成功、身分從哪裡開始變差）。結果存在暫存檔，不會混進正式曲線：

```bash
cd ~/d2f && conda activate sdflow && python -m scripts.editing_curves --checkpoint_dir output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 1 --method images --images_dir ./output/fluxspace --scales 0 1 2 3 5 8 12 --out_csv /tmp/fluxspace_trial.csv 2>&1 | tail -45
```

把表格、兩張圖、`fluxspace_trial.log` 最後幾行給我，我挑正式要跑的強度和去除的設定。

### 6.9 全部（可中斷，重跑會接著做）

`--strengths` 換成 6.8 之後挑定的值：

```bash
cd ~/d2f && conda activate fluxspace && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python -u scripts/fluxspace_run.py --fluxspace_dir ~/FluxSpace --images_dir ./output/fluxspace --save_recon > fluxspace_run.log 2>&1 &
```

```bash
tail -3 ~/d2f/fluxspace_run.log
```

### 6.10 打分（`sdflow` 環境）

和 h-Edit、FlowEdit 同一個子集（每屬性 100 張），結果在 `output/curves_consensus_cap100/fluxspace_off500.csv`。`FLUXSPACE_SCALES` = 0 加上實際跑的強度：

```bash
cd ~/d2f && conda activate sdflow && RUN=output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long STEP=130000 FACE_SET=consensus MAX_PER_ATTR=100 METHODS="fluxspace" FLUXSPACE_SCALES="0 1 2 3 5 8 12" bash scripts/run_heldout_curves.sh
```

`scripts/accuracy_ladder.py` 找到 `fluxspace_off500.csv` 就會把它畫進去，找不到就跳過（FlowEdit、LatRef-Diff 也一樣）。

### 6.11 原圖輸入（補充，協議 B）

做法和 FlowEdit 5.6 節一樣：用 `--images_source photo` 匯出到 `./output/fluxspace_photo`，跑 6.9，再用 `ID_REF=photo FLUXSPACE_DIR=./output/fluxspace_photo` 打分。

## 7. 論文要寫的

1. 官方只釋出編輯「生成圖」的程式碼。真實照片的做法是論文 5.3 節描述的「FluxSpace 接進 RF-Inversion」，這個組合沒有釋出，RF-Inversion 本身也只有虛擬碼。我們用兩個公開實作（官方 FluxSpace block，加上 diffusers 的 RF-Inversion community pipeline）照描述接起來，並驗證每一半和組合都和這兩個實作逐像素相同（第 1 節）。作者自己沒釋出的 RF-Inversion 重寫版，細節可能不同，要寫出來。
2. 方法不用訓練，但底模型是 FLUX.1-dev（12B），在 512 的影像空間編輯；和 h-Edit、FlowEdit 一起歸為大型文字轉圖片模型。
3. 超參數：論文有給的照論文；Male、Young、Bangs 用論文預設；Bangs 的 η 排程是我們選的；去除用負的 λ_fine（照官方 demo）；λ_coarse 去除時的正負號依 6.6 的試跑決定，並寫出來。
4. 強度軸是 λ_fine，λ_coarse 固定；強度 0 是同一條流程完全不編輯的重建。
5. 只用每屬性 100 張的子集（其他方法在同一子集上比）。
6. 授權：FluxSpace 是 MIT；RF-Inversion community pipeline 是 diffusers 的 Apache-2.0；FLUX.1-dev 是非商業授權。
