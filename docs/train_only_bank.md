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
