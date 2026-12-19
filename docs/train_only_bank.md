# 只用 FFHQ 訓練集建方向庫

在專案根目錄執行。先沿用既有的 `data/ffhq.txt`，避免改動比較用的切分。`split=0` 參與建庫，`split=1` 全部排除。開發、驗證與正式測試都必須放在保留集。不同檔名下的重複影像或同一人物需另行查核。

## 建立與核對

三份 .pth 須包含 paths 及對應的張量。舊快取沒有檔名時請從原始圖片重新匯出，勿猜列順序。連續預測可用 scripts/extract_continuous_attr.py 取得。跨教師 CLIP 讀值與色調校正也只使用入選的訓練列。

```bash
python -m scripts.precompute_directions_stratified \
  --index_file data/ffhq.txt --seed 1 --attribute_index 15 20 39 31 5 \
  --output data/direction_bank_trainonly.pth
python -m scripts.compare_direction_banks data/direction_bank_multi.pth data/direction_bank_trainonly.pth
```

此例採建庫腳本的預設值，請從舊實驗紀錄核對 K、age_k、substyle_k、分層與去相關等設定。若只改變資料切分，其他參數需保持一致。比較工具依屬性用帶正負號的 cosine 匹配 W+ 位移，K 不同時只統計匹配部分。相似度不能證明資料獨立性。

核對同目錄的 `direction_bank_trainonly_meta.json`，包含 train/heldout 數量、路徑集合 SHA256、建庫參數和 .pth 雜湊。擴充方向時請給 `scripts.extend_direction_bank` 相同的 `--index_file` 與已驗證的母庫。舊庫必須整份重建。

## 開發集與訓練

將開發集另存為有 path 欄的 CSV，限 split=1 的子集，與最終測試名單分開。舊庫和新庫分別執行相同命令，對照未經 Flow 的方向效果。

```bash
python -m scripts.validate_direction_bank --direction_bank_path data/direction_bank_trainonly.pth \
  --index_file data/ffhq.txt --validation_file data/validation.csv --num_samples 200
```

訓練請給新 run 名稱及 `--direction_bank_path data/direction_bank_trainonly.pth`。首次訓練從第 0 步開始，不能沿用舊 50k 權重。新的續訓流程會檢查來源 config.json 的 bank_sha256 和屬性順序，請保留該檔和原始 .pth，不要覆蓋。更換檔案或 refresh_bank_directions 無法消除先前的訓練影響。

舊權重仍可評估。重現無切分紀錄的舊訓練時，明確加上 `--allow_legacy_bank`，階段二腳本可用 `EXTRA_SETS="allow_legacy_bank=true"`。這些結果僅供開發比較。新庫不接受這個選項繞過切分或續訓檢查。

CPU 測試可用 `OMP_NUM_THREADS=1 python -m unittest discover -s tests -v`。

## Phase 1-4 比較 K=12 方向庫

在專案根目錄使用原評估環境。預設讀取 data/direction_bank_multi.pth 和 data/direction_bank_trainonly_k12.pth。先檢查新庫的訓練切分、兩庫的五屬性順序、K、age_k、方法、分層及去相關設定，再分別跑相同的開發臉。完整執行需要 StyleGAN2、CLIP、BiSeNet、FaceNet 及 data/celeba_attr_resnet18.pth。

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.phase1_4 --num_samples 200 --batch 4
```

加上 `--geometry_only` 可在 CPU 上只檢查方向。預設只取 split=1 前 200 張，上限 500。輸出在 output/phase1_4 的時間戳子目錄。

- geometry.json 記錄新舊檔案雜湊、開發名單及方向配對。mean_cosine 為每屬性 12 個槽位最佳一對一配對的平均餘弦。representative_cosine 比較 12 個原始位移取平均後的方向。representative_norm_ratio 為新舊平均向量長度比。
- old.csv 和 new.csv 以開發集索引記錄每張臉的編輯請求及結果。比較使用 G(w) 重建圖，排除照片反演誤差。強度為 0.5、1、1.5、2。每次只施加一個屬性的平均位移，不含 Flow、gate 或學到的幅度。
- summary.csv 為判讀依據。success 使用來源清楚的 CLIP 判定，眼鏡用 BiSeNet。r18 只取 R18 也清楚且同意來源方向的臉，與單庫終端機 AccCeleb 採樣不同。兩個成功率單位為 0 到 1。identity 是 CASIA FaceNet 餘弦。drift 為其他四個屬性分數平均絕對變化，越低越好。
- delta 為新減舊，low95 和 high95 為按臉配對抽樣 2000 次的百分位區間，未修正多重比較。n=0 留空。先核對 n 和成功率，再在相近成功率下比較身分和漂移。舊庫只供診斷，分層參數相同仍無法證明差異只來自切分。

[Phase 1-5 預覽圖逐臉比較](phase1_5.md)

## B0 完全移除方向庫

在專案根目錄執行。預設從 output/SDFlow 下的 final256fix 讀取 config.json。可用 --reference 指定該 run 目錄、save_models 目錄或 config.json。只取超參數，不讀取該 run 的模型權重。

```bash
python -m scripts.train_b0 --dry_run
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.train_b0 --eval_dev
```

同一個 final256fix 配方跑兩段，第一段從頭到 50k，第二段只接 B0 自己的 50k，重設 optimizer 再跑 50k，總共 100k。兩段各自套用參考設定的學習率排程，保留 DOF、身分條件、教師及其他損失。原始階段一設定已遺失，這是新基準。將來的有庫對照也要用相同兩段設定、種子與取樣方式從頭確認。舊版成績只能作探索比較。

兩段輸出分別是 output/SDFlow/b0_no_bank_final256fix_stage1 和 output/SDFlow/b0_no_bank_final256fix。重名時停止，避免覆蓋。--name 可另指定名稱。--smoke 可用獨立目錄短跑 2+2 步驗證交接。--eval_dev 只評估 B0 的 100k checkpoint，使用前 200 張開發臉與 consensus 過濾，輸出第二段下的 b0_dev200.csv。完成訓練不依賴方向庫，勿用需要方向庫權重的 phase1_5 來評估 B0。
