# MagicFace（IEEE TMM 2026，arXiv 2025 年 1 月）基準方法：只比笑容

腳本：`scripts/magicface_run.py`。官方程式碼：github.com/weimengting/MagicFace，測試用的版本是 `5031f70`。權重在 Hugging Face：mengtingwei/magicface。

## 1. 方法和設定

MagicFace 用臉部動作單元（AU）來改表情，所以五個屬性裡只能做笑容。比較時，所有方法都只用笑容的那批臉計算：

```bash
python scripts/accuracy_ladder.py --attribute Smiling --targets 40 50 60 70 80 90 100 --compact
```

R18 版本加 `--judge r18`。不要拿它和其他方法五個屬性的平均比。

官方程式碼原封不動執行，照 README 處理自己圖片的三個步驟：

1. `utils/preprocess.py`：InsightFace 偵測人臉，裁成 512 × 512。
2. `utils/retrieve_bg.py`：做背景條件圖。臉的部分遮掉，再畫上 3D 臉部模型的輪廓。
3. `inference.py`：SD 1.5 加 ID UNet 和 AU 去噪 UNet。載入和呼叫方式完全照官方：提示「A close up of a person.」、UniPC、50 步、AU guidance 用 pipeline 預設的 1.5。

| 項目 | 值 |
|---|---|
| 笑容 | AU6 + AU12（論文 IV-B：「AU6+AU12 is for happiness」） |
| 方向 | 加笑容 +k，去掉笑容 −k。論文的條件是相對於原圖的 AU 變化量，負值就是減弱 |
| 強度 k | 1、2、3、4、5、6、8、10（README 建議整數，範圍在 [−10, 10]） |
| s0 | AU 變化量全部為 0，也就是讓 MagicFace 重新生成、不要求任何改變。這是它的下限 |
| 種子 | 424（官方值）加上「臉 × 屬性」的雜湊。同一張臉的每個強度都從同一個雜訊開始 |

**貼回原圖（這一步是我們加的）：** MagicFace 輸出的是它自己裁切框裡的圖。我們用裁切變換的反變換，把它放回原圖的座標，裁切框以外保留原圖。這樣才能和其他方法在同一個座標下評分。程式會用官方函式重算裁切變換，並先確認重算的結果和官方裁出來的圖逐像素一樣，才拿來做反變換。

## 2. 檢查（隨機權重的小模型，CPU）

- **和官方一樣：** 官方 `inference.py` 只改一個字（`device = 'cuda'` 改成 `'cpu'`），用同一組裁切圖、背景圖和種子，和這個腳本比較。加笑容 k=10、去掉笑容 k=3、k=0 三種，逐像素差異都是 0。
- **裁切：** 官方 `preprocess.py` 實際執行（InsightFace 換成固定框的替身），重算的變換通過逐像素檢查。
- **沒測到的部分：** 這裡沒有 InsightFace、BiSeNet、3D 臉部模型的權重，所以 `retrieve_bg.py` 沒在這裡跑過。第一次在 3090 上跑時要看它有沒有報錯。

## 3. 3090 安裝（FlowEdit 跑的同時就可以做，不用 GPU）

```bash
git clone https://github.com/weimengting/MagicFace ~/MagicFace && cd ~/MagicFace && git log --oneline -1
```

應該看到 `5031f70`。環境照 README：

```bash
conda create -n magicface python=3.10 -y
```

```bash
conda activate magicface && pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118
```

```bash
conda activate magicface && pip install "numpy<2" "diffusers==0.25.1" "transformers==4.42.4" "huggingface_hub<0.26" "einops==0.8.0" "imageio==2.36.1" "insightface==0.7.3" "matplotlib==3.10.0" "opencv-python==4.10.0.84" "packaging==24.2" "Pillow==11.1.0" "scipy==1.15.0" "tqdm==4.67.1" onnxruntime
```

不直接用 `pip install -r requirements.txt` 的原因：
- requirements.txt 寫的是 numpy 2.2.1，但 torch 2.1.1 不支援 numpy 2，pip 會解不出來。
- 所以這裡逐一列出 requirements.txt 的套件和版本，只把 numpy 改成 1.x。
- 另外補兩個套件：
  - `huggingface_hub<0.26`：diffusers 0.25.1 要用的一個函式，在新版裡被拿掉了；
  - onnxruntime：InsightFace 需要，requirements.txt 沒列。用 CPU 版即可。

如果 insightface 編譯失敗，先安裝編譯工具（`sudo apt install build-essential python3-dev`），再重跑上面的指令。

下載權重（ID_enc、denoising_unet，以及 utils 底下的前處理模型）：

```bash
conda activate magicface && cd ~/MagicFace && python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='mengtingwei/magicface', local_dir='./')"
```

確認：

```bash
ls ~/MagicFace/ID_enc ~/MagicFace/denoising_unet ~/MagicFace/utils/79999_iter.pth ~/MagicFace/utils/third_party_files ~/MagicFace/utils/checkpoints/third_party
```

SD 1.5（sd-legacy/stable-diffusion-v1-5）會在第一次執行時自動下載。

## 4. 接在 FlowEdit 後面自動跑

`scripts/after_flowedit.sh` 依序做三件事：

1. 等 3090 上的 FlowEdit（`flowedit_run.py`）跑完。如果它中途停了、還沒做完，就自動接著跑，最多試 6 次。
2. 跑 MagicFace。預設（`MF_FACES=all`）先匯出 consensus 裡**全部**的笑容臉，也就是主表方法評分用的那批臉。這樣笑容表裡每個方法都是同一批臉，不只 100 張。`MF_FACES=cap100` 則改用 `output/flowedit` 的每個屬性 100 張。
3. 評分：FlowEdit 用它的每個屬性 100 張，寫到 `output/curves_consensus_cap100`；MagicFace（all）寫到 `output/curves_consensus`，和主表方法放在一起。

「跑完了」是由 `flowedit_run.py` 自己判斷的：用同樣的參數執行，它會回報 `0 with images still to make`，不載入模型就結束。

```bash
cd ~/d2f && git pull && nohup bash scripts/after_flowedit.sh > after_flowedit.log 2>&1 &
```

看進度：

```bash
tail -5 ~/d2f/after_flowedit.log
```

輸出的檔案：
- `output/magicface/edits/Smiling/s<k>/`：貼回原圖後的結果，拿去評分。
- `output/magicface/magicface_raw/`：官方裁切框裡的原始輸出。
- `output/magicface/magicface_prep/`：官方的裁切圖和背景條件圖。
- `output/curves_consensus_cap100/flowedit_off500.csv`、`output/curves_consensus/magicface_off500.csv`：分數。

預設的環境名稱是 `edit_p2p`（FlowEdit）、`magicface`、`sdflow`（評分）。名稱不同的話，用 `FE_ENV=… MF_ENV=… SCORE_ENV=…` 改。

## 5. 偵測不到臉的時候

官方 `preprocess.py` 用 InsightFace 找臉，找不到就停（`The input image must contain a face`）。腳本會先把全部的臉都前處理一遍，然後一次列出哪些找不到臉，寫進 `output/magicface/magicface_no_face.json`，再停下來。不會悄悄跳過任何一張臉。

只做前處理、不載入擴散模型的檢查：

```bash
cd ~/d2f && conda activate magicface && python -u scripts/magicface_run.py --magicface_dir ~/MagicFace --weights ~/MagicFace --images_dir ./output/magicface --prep_only
```

- 如果**全部**都找不到：是 InsightFace 的模型沒有放對，不是臉的問題。檢查 `utils/third_party_files/models/antelopev2/` 底下是否直接有 `.onnx` 檔。
- 如果只有**少數幾張**找不到：這是方法本身的限制，要決定怎麼處理再繼續。

**3090 上實際遇到的情況：** 偵測尺寸用官方的 640 時，426 張裡有 285 張找不到臉。偵測模型都有正確載入，但給的分數只有 0.3–0.47，低於門檻 0.5。

原因是我們的臉是 FFHQ 對齊的大頭照，放大到 640 後臉約 300 像素，InsightFace 的偵測器（SCRFD）對這麼大的臉常給低分。

修法是 `--det_size`：把兩個前處理步驟（裁切、背景）的偵測尺寸一起改小。回傳的框和關鍵點仍是原圖座標，其他步驟都不變。所有臉用同一個值，論文裡註明「偵測尺寸由 640 改為 N，因為對齊過的大頭照在 640 下多數偵測不到」。
