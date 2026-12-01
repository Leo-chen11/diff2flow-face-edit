# h-Edit（CVPR 2025）當作比較方法：怎麼跑

h-Edit：Nguyen et al., *h-Edit: Effective and Flexible Diffusion-Based Editing via Doob's h-Transform*, CVPR 2025。
官方程式碼 [github.com/nktoan/h-edit](https://github.com/nktoan/h-edit)，Apache-2.0 授權。我們**不複製它的程式碼**，只呼叫官方函式。

## 1. 用的是哪個版本、為什麼

| 項目 | 設定 | 來源 |
|---|---|---|
| 方法 | 隱式 h-Edit-R + P2P，1 個最佳化步驟 | 論文主結果（Table 1 最好的一列）、`main_demo.py` 預設 |
| 底模型 | Stable Diffusion v1.4，512×512，50 步 | 論文 5.1.1 |
| 反演 | 隨機反演（edit-friendly，eta = 1） | h-Edit-R 的定義 |
| 引導權重 | w_orig = 1；預設點 w_edit = 7.5、ŵ_orig = 5.0 | 論文 5.1.1、App. F.1 |
| P2P | cross 0.4、self 0.35、局部混合用主詞、詞權重 2.0 / 1.5 | `main_demo.py` 對 h_edit_R_p2p 的預設 |
| **強度** | 掃 w_edit；ŵ_orig = max(1, w_edit × 2/3) | 論文 App. F.2：w_edit 越大編輯越強，ŵ_orig 要跟著加。2/3 剛好通過預設點 (7.5, 5.0)，並維持論文的規則 w_orig ≤ ŵ_orig < w_edit |

論文沒有做人臉屬性編輯（它的人臉實驗是換臉），所以**提示詞是我們設計的**，論文要註明：

| 屬性 | 加上（來源 → 目標） | 移除 |
|---|---|---|
| Male | a photo of a woman → a photo of a man | 反過來 |
| Young | a photo of an old {s} → a photo of a young {s} | 反過來 |
| Smiling | a photo of a serious {s} → a photo of a smiling {s} | 反過來 |
| Eyeglasses | a photo of a {s} → a photo of a {s} with eyeglasses | 拿掉 with eyeglasses |
| Bangs | a photo of a {s} → a photo of a {s} with bangs | 拿掉 with bangs |

`{s}` 是這張臉的性別名詞（man / woman），由決定要求方向的同一個 R50 讀值給出（寫在 manifest 裡）。理由：P2P / h-Edit 的來源提示詞本來就是**原圖的描述**（PIE-Bench 每張圖都附描述），而第一版用中性的 person 時，SD 的先驗會連性別一起改（短髮男性加瀏海變成女性），這是任何其他方法都不會被要求承擔的風險。

移除不用寫否定句（P2P 不擅長 "without"）：h-Edit 的更新是「目標提示的分數減掉來源提示的分數」，來源有、目標沒有的詞自然被減掉。

## 2. 跟其他方法公平比較的做法

* **同一批臉、同一個要求方向**：由 `editing_curves.py` 用跟其他方法完全相同的規則（共識臉、保留測試臉 offset 500）匯出，h-Edit 編輯 e4e 重建圖（1024 → 面積平均縮到 512）。
* **同一套評審**：輸出的圖由 `editing_curves.py --method images` 打分，R50、r18、ArcFace、區域保持、背景 PSNR 全部跟其他方法同一段程式。
* **子集**：h-Edit 一次編輯要十幾秒以上，所以每個屬性只取前 100 張共識臉（`--max_faces_per_attr 100`）。**其他方法也在同樣這 500 個「臉 × 屬性」上重跑曲線**（`MAX_PER_ATTR=100`），表格才是同一批臉。
* **強度 0（`--save_recon`）**：只做 VAE 編碼再解碼、不編輯。這是 h-Edit 在編輯前就會損失的部分（SD 的 VAE 不是無損的），曲線的起點，也讓區域保持和背景 PSNR 的數字可以解讀。
* 每張臉 × 屬性**只反演一次**，所有強度共用，所以同一張臉的不同強度只差 w_edit。

## 3. 指令

### 3.1 建 h-Edit 的環境（一次，在要跑的那台）

```bash
git clone https://github.com/nktoan/h-edit ~/h-edit && cd ~/h-edit/text-guided && conda env create -f environment_p2p.yaml
```

```bash
conda activate edit_p2p && pip install --no-cache-dir git+https://github.com/openai/CLIP.git
```

第一次執行會從 Hugging Face 下載 SD v1.4（約 4 GB）。

### 3.2 匯出臉（我們的環境 `sdflow`）

```bash
cd ~/d2f && conda activate sdflow && python -m scripts.editing_curves --checkpoint_dir <最終模型資料夾> --step 130000 --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 --method images --images_export --images_dir ./output/hedit
```

### 3.3 先試 2 組，量速度（`edit_p2p` 環境）

```bash
cd ~/d2f && conda activate edit_p2p && python scripts/hedit_run.py --hedit_dir ~/h-edit --images_dir ./output/hedit --save_recon --limit 2
```

看 `s per edit`。打開 `output/hedit/edits/*/s7.5/` 的圖確認編輯合理。

### 3.4 全部（可中斷，重跑會接著做）

```bash
cd ~/d2f && conda activate edit_p2p && nohup python scripts/hedit_run.py --hedit_dir ~/h-edit --images_dir ./output/hedit --save_recon > hedit_run.log 2>&1 &
```

預設強度：w_edit = 1.5、2.5、3.5、5、7.5、10、12.5、15（加上強度 0）。

### 3.5 打分，並讓其他方法用同一批臉（`sdflow` 環境）

```bash
cd ~/d2f && conda activate sdflow && FACE_SET=consensus MAX_PER_ATTR=100 METHODS="ours_nocr sdflow5 styleflow adatrans gradctrl plugen deltaedit lt hedit" bash scripts/run_heldout_curves.sh
```

結果在 `output/curves_consensus_cap100/`：每個方法的曲線、覆蓋檢查、7 點表和折線圖（h-Edit 用灰色星形）。

## 4. 限制（論文要寫）

1. 提示詞是我們設計的（論文沒有人臉屬性實驗）。
2. h-Edit 在 512 的影像空間編輯，其他方法在 StyleGAN 的 latent 編輯再生成 1024；評審一律從輸出縮到 256，所以比較的是同一個解析度，但 h-Edit 的 VAE 損失會反映在區域保持和背景 PSNR（強度 0 那一點量出來的就是這部分）。
3. 只用了 100 張 × 5 個屬性的子集（其他方法在同一子集上比）。
4. SD v1.4 權重的授權是 CreativeML OpenRAIL-M。

## 5. 全自動（等訓練跑完自動開始）

`scripts/run_hedit_pipeline.sh` 先檢查 h-Edit 的 clone 和環境在不在（不用 GPU，馬上報錯），然後等
`logs/stage2_ablation_final256`（訓練＋它的曲線）和其他訓練都結束，依序做：匯出 → 試跑 2 組 → 全部 →
打分 h-Edit 和最終模型（每屬性前 100 張共識臉）。進度在 `logs/hedit_pipeline/status.txt`，中斷後重跑會接著做。

```bash
nohup bash scripts/run_hedit_pipeline.sh > hedit_pipeline.log 2>&1 &
```

其他方法在同一子集的曲線，在 baseline 檔案所在的機器跑 `MAX_PER_ATTR=100 FACE_SET=consensus bash scripts/run_heldout_curves.sh`，
再把 `curves_consensus_cap100/` 的 CSV 放在一起出圖表。

## 6. 端到端檢查（輸入是真實照片）

主表（協議 A）所有方法都編輯 e4e 重建圖、跟重建圖比，量的是純粹的編輯能力。另外補兩個檢查（協議 B，`--id_reference photo`，全部跟**原始照片**比；臉和要求方向都跟 A 相同）：

1. **重建圖當輸入有沒有讓 h-Edit 吃虧**：h-Edit 在每個強度，分別以重建圖（A）和原始照片（B）為輸入，各自跟自己的輸入比。
2. **端到端**：所有方法（包含 h-Edit，照片輸入、完整 8 個強度）跟原始照片比，跟主表一樣讀 R50 40–95% 共 7 點，讀不到的點列出原因；並列出 e4e 上限（e4e 重建本身跟照片的 ArcFace：編輯 e4e latent 的方法最多只能保留到這裡）。

```bash
SOURCE=photo WAIT_TAG= nohup bash scripts/run_hedit_pipeline.sh > hedit_photo.log 2>&1 &     # h-Edit（照片輸入，跟主流程同樣 8 個強度）＋我們，等主流程跑完才開始
FACE_SET=consensus MAX_PER_ATTR=100 ID_REF=photo METHODS="sdflow5 styleflow adatrans gradctrl plugen deltaedit lt" bash scripts/run_heldout_curves.sh   # 其他方法
python -m scripts.e2e_table --a output/curves_consensus_cap100 --b output/curves_consensus_cap100_e2e
```
