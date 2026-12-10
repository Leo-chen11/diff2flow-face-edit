# FlowEdit（ICLR 2026）當作比較方法：怎麼跑

FlowEdit：Li et al., *Pixel-Perfect Puppetry: Precision-Guided Enhancement for Face Image and Video Editing*, ICLR 2026。
官方程式碼 [github.com/yl4467/flow_edit](https://github.com/yl4467/flow_edit)（commit 40c9a17，沒有 LICENSE 檔）。

**名稱容易混淆**：另一篇 Kulikov et al. 的 *FlowEdit*（inversion-free、rectified flow）是不同的方法，論文引用時要寫清楚是哪一篇。

它建立在 h-Edit 上：Stable Diffusion v1.4 + h-Edit-R 的隱式編輯，再加上一個編輯遮罩（函式名稱有 p2p，但官方指令實際上沒有開 Prompt-to-Prompt，見第 1 節）。每一步在 UNet 的 h-space（down + mid block 的輸出）上，各用一次冪迭代求「編輯方向」和「重建方向」，用兩者的相關係數當分位數門檻，只在差異大的 latent 位置套用編輯。

我們**不改寫它的方法**：`scripts/flowedit_run.py` 在它自己的環境裡 import 官方程式碼，照官方 `main_flowedit.py` 的流程呼叫 `inversion_forward_process_ddpm`、`AttentionStore`、`register_attention_control`、`h_Edit_p2p_flowedit_w_guide`，並把 `main_flowedit.py` 的 `get_h`、`local_encoder_pullback_zt` 綁到 UNet 上。

## 1. 能用的部分、不能用的部分

| 項目 | 狀況 | 對我們的影響 |
|---|---|---|
| 單張圖編輯（`main_flowedit.py` → `h_Edit_p2p_flowedit_w_guide`） | 完整 | 這就是我們用的 |
| 影片編輯 | repo 裡**沒有程式碼**，只有結果的 mp4 / gif | 不比影片 |
| PIE-Bench 腳本 `main_p2p_pie.py`、`main_demo.py` | import 了不存在的函式，跑不起來 | 不用，我們用自己的人臉和評審 |
| `--weight_reconstruction` | 沒有作用：重建項整段被註解掉 | 不開放這個參數 |
| 編輯步長 | 寫死成 `-0.35 * correction` | 強度改用引導權重控制（第 3 節） |
| **P2P 其實沒開** | README 說推薦指令是「FlowEdit with P2P」，但那行指令沒給 `--mode`，預設是 `guide`；`main_flowedit.py` 只有 mode 結尾是 `p2p` 才建 P2P 控制器，否則用只記錄、不改注意力的 `AttentionStore`。所以官方實際跑的是**沒有 P2P** 的版本，`--xa`、`--sa` 沒有作用 | 我們照實際行為（`--controller store`，預設）。`--controller p2p` 是 README 描述的版本，當變體另外報 |
| demo 圖片（`data/demo.yaml` 指向的 CelebA-HQ 500 張） | 沒附上 | 不影響，我們輸入自己的臉 |
| 人臉評估 | 沒有（`evaluation/` 只有 PIE-Bench 指標） | 用我們的評審 |
| 亂數種子 | `main_flowedit.py` 沒設 | 我們每次編輯前設種子（第 4 節） |

**驗證**：在 CPU 上用隨機權重的小型 SD（和 SD v1 同樣的 UNet 層級、64×64 latent、真的 CLIP 詞表），拿官方 `main_flowedit.py`（只把裝置、模型路徑、圖片路徑換成本機，並在反演前設同一個種子）和 `flowedit_run.py --official_rng` 編輯同一張臉：輸出逐像素相同（最大差 0）。兩邊各自重跑也完全一樣。`--controller p2p` 和官方的 p2p mode（`--mode h_edit_R_p2p`）也逐像素相同。同一個強度單獨跑、或和其他強度一起跑，結果最多差 1 個灰階（0.6% 的值，來自 CPU 執行緒數不同的浮點誤差），不影響評分。

## 2. 設定

| 項目 | 設定 | 來源 |
|---|---|---|
| 底模型 | Stable Diffusion v1.4，512×512，50 步 | `main_flowedit.py` |
| 反演 | 隨機反演（edit-friendly，eta = 1） | `main_flowedit.py` 預設 |
| 引導權重 | w_orig = 1；預設點 w_edit = 7.5、ŵ_orig = 5.0 | `main_flowedit.py` 預設 |
| 注意力控制 | `AttentionStore`（不做 P2P）；變體 `--controller p2p`：cross 0.4、self 0.35、局部混合用主詞、詞權重 2.0 加上 `preprocessing()` 的啟發式權重 | `main_flowedit.py` 預設 mode `guide`；變體是 p2p mode 的建法 |
| 最佳化步數 | 1 | `main_flowedit.py` 預設 |
| 遮罩的冪迭代 | pca_rank 1、最多 5 次 | 寫死在 `h_Edit_p2p_flowedit_w_guide` |

## 3. 強度

它的編輯是 `x ← x + mask · (−0.35 · (ε_tar − ε̂_src))`，其中 ε_tar 用 w_edit、ε̂_src 用 ŵ_orig。0.35 寫死，所以**引導權重是唯一能調強度的地方**。

我們用和 h-Edit **完全相同**的規則：掃 w_edit，ŵ_orig = max(1, w_edit × 2/3)，預設 w_edit = 1.5、2.5、3.5、5、7.5、10、12.5、15。2/3 剛好通過官方預設點 (7.5, 5.0)。這樣兩個 Stable Diffusion 的方法強度定義一致。比較時一樣用 matched accuracy，不要拿 w_edit 和別的方法的 scale 直接比。

## 4. 跟其他方法公平比較的做法

* **同一批臉、同一個要求方向**：和 h-Edit 一樣由 `editing_curves.py` 匯出（共識臉、offset 500、每屬性前 100 張），編輯 e4e 重建圖（1024 → 面積平均縮到 512）。
* **同一組提示詞**：直接用 `scripts/hedit_run.py` 的 `PROMPTS`，跟 h-Edit 一模一樣（見 `docs/hedit_baseline.md`）。論文自己的人臉提示詞用「a person」（例如 `a serious person → a smiling person`），我們在 h-Edit 上發現 person 會讓 SD 連性別一起改，所以兩個方法都用這張臉的性別名詞（man / woman）。
* **同一套評審**：輸出由 `editing_curves.py --method images` 打分。
* **強度 0（`--save_recon`）**：VAE 編碼再解碼，曲線的起點。
* **隨機性**：反演每張臉 × 屬性設一次種子，所有強度共用；每次編輯前再依「臉 × 屬性 × 強度」設種子（`local_encoder_pullback_zt` 每一步都會抽一個隨機起始向量）。所以一張圖和執行順序、中斷續跑都無關。官方程式沒設種子，這只讓結果可重現，不改變方法。
* 官方 `cal_cosine` 每一步都會 print 一個數字，腳本把這些輸出吞掉，計算不變。

## 5. 指令

`~/flow_edit` 是官方程式碼，`~/d2f` 是這個專案。環境和 h-Edit 是同一個（`edit_p2p`，它的 `environment_p2p.yaml` 和 h-Edit 的版本相同：python 3.8、torch 1.13.1、diffusers 0.18.0）。

### 5.1 下載官方程式碼

```bash
git clone https://github.com/yl4467/flow_edit ~/flow_edit && cd ~/flow_edit && git log --oneline -1
```

應該看到 `40c9a17`。還沒有 `edit_p2p` 環境的話，照 `docs/hedit_baseline.md` 3.1 建（或 `conda env create -f ~/flow_edit/environment_p2p.yaml`，同名同版本）。

FlowEdit 比 h-Edit 多 import 了 scikit-learn（`inversion/p2p_h_edit.py`），它的 `environment_p2p.yaml` 沒列，要補裝（1.3.2 是最後一個支援 Python 3.8 的版本）：

```bash
conda activate edit_p2p && pip install "scikit-learn==1.3.2"
```

### 5.2 匯出臉（`sdflow` 環境）

和 h-Edit 同一組臉，資料夾分開：

```bash
cd ~/d2f && conda activate sdflow && python -m scripts.editing_curves --checkpoint_dir output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 --method images --images_export --images_dir ./output/flowedit
```

### 5.3 先試每個屬性 1 組，量速度（`edit_p2p` 環境）

```bash
cd ~/d2f && conda activate edit_p2p && python scripts/flowedit_run.py --flowedit_dir ~/flow_edit --images_dir ./output/flowedit --save_recon --per_attr 1
```

看 `s per edit`，打開 `output/flowedit/edits/*/s7.5/` 確認編輯合理。它每一步多做兩次冪迭代（前向 + 反向的 Jacobian），會比 h-Edit 慢很多；GPU 記憶體不夠時會出現 `CUDA out of memory`，告訴我。

### 5.4 全部（可中斷，重跑會接著做）

```bash
cd ~/d2f && conda activate edit_p2p && nohup python -u scripts/flowedit_run.py --flowedit_dir ~/flow_edit --images_dir ./output/flowedit --save_recon > flowedit_run.log 2>&1 &
```

```bash
tail -3 ~/d2f/flowedit_run.log
```

### 5.5 打分（`sdflow` 環境）

和 h-Edit 同一個子集（每屬性 100 張），結果在 `output/curves_consensus_cap100/flowedit_off500.csv`：

```bash
cd ~/d2f && conda activate sdflow && RUN=output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long STEP=130000 FACE_SET=consensus MAX_PER_ATTR=100 METHODS="flowedit" bash scripts/run_heldout_curves.sh
```

### 5.6 原圖輸入（補充，協議 B）

FlowEdit 論文編輯的是原始照片；主表讓所有方法都從 e4e 重建圖出發（量的是編輯能力，不混進 e4e 的反演誤差）。
補充實驗讓 FlowEdit 吃原始照片，做法和 h-Edit 一樣（`docs/hedit_baseline.md` 第 6 節）：臉和要求方向不變，只換輸入。

```bash
cd ~/d2f && conda activate sdflow && python -m scripts.editing_curves --checkpoint_dir output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 --method images --images_export --images_source photo --images_dir ./output/flowedit_photo
```

```bash
cd ~/d2f && conda activate edit_p2p && nohup python -u scripts/flowedit_run.py --flowedit_dir ~/flow_edit --images_dir ./output/flowedit_photo --save_recon > flowedit_photo.log 2>&1 &
```

打分跟原始照片比（輸出到 `output/curves_consensus_cap100_e2e/`）：

```bash
cd ~/d2f && conda activate sdflow && RUN=output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long STEP=130000 FACE_SET=consensus MAX_PER_ATTR=100 ID_REF=photo FLOWEDIT_DIR=./output/flowedit_photo METHODS="flowedit" bash scripts/run_heldout_curves.sh
```

## 6. 論文要寫的

1. 用的是官方釋出的單張圖編輯程式碼；影片編輯沒有釋出程式碼，沒有比。
2. 方法不用訓練（Stable Diffusion v1.4 預訓練權重），沒有資料集不同的問題，但它是在 512 的影像空間編輯（和 h-Edit 相同的限制，見 `docs/hedit_baseline.md` 第 4 節）。
3. 提示詞是我們設計的，和 h-Edit 相同；強度規則和 h-Edit 相同；官方編輯步長 0.35 寫死。
4. 照官方推薦指令的實際行為，沒有 Prompt-to-Prompt（README 的文字說有，程式碼的預設 mode 沒開）。如果也報 `--controller p2p`，標成變體。
5. 只用每屬性 100 張的子集（其他方法在同一子集上比）。
6. 官方程式沒有 LICENSE 檔。
