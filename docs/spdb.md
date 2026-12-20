# SPDB 方向庫對稱擾動

目前只需要做一次先導驗證。問題是 B0 已編輯成功時，沿方向庫修正一組 W+ 層，能否在保持目標效果下多保留身分？

## B0 存完 100k 後執行

在原本能跑 B0 的 sdflow 環境、專案根目錄執行。只讀取既有權重。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.spdb
```

預設讀取 `output/SDFlow/b0_no_bank_final256fix` 下的 config.json、save_models/prior-0100000 和 conditioner-0100000。若有接續訓練，會檢查第一段無庫設定。可用 `--checkpoint_dir` 指定另一個 B0 目錄或其 save_models。訓練只到第一段時等第二段完成，程式不會自動改用較早的權重。

使用 `data/direction_bank_trainonly.pth` 及同目錄的 `direction_bank_trainonly_meta.json`。比對 SHA-256、FFHQ 切分、屬性順序、分層標籤與張量。此版本支援本次的五屬性 K=4、age_k=1。只使用本機可信任的模型檔案。需要原訓練影像、latent、preds、生成器、FaceNet、R34 和 config 記載的額外教師。若顯存不足，可加 `--batch 1`。更改 batch 會影響 ODE 數值路徑，應一併記錄。

## 先看輸出

預設在 B0 目錄下新增 `spdb_train_s100000`，同名時自動加 `_rerun1` 等後綴。以終端機最後的 Finished SPDB 路徑為準。

- `spdb_report.zip` 收錄以下 CSV、拒絕原因與去除本機路徑的設定。不含人臉圖片或權重，保留 FFHQ split 內索引。
- `summary.csv` 列出各屬性和 ALL。先看 b0_success、matched_groups、oracle_requests。若 B0 成功數很少或可比組極少，沒有足夠資料判斷方向好壞。
- `oracle_id_gain` 是事後挑選通過條件且身分增益最高的一組，再對所有請求平均。未介入者貢獻零。這是固定候選、教師與門檻下的樂觀估計，不能當作模型成績。若低於事前設定的實用改善幅度，先停在這裡。
- `requests.csv` 每個請求一列。預設 200 列。`cases.csv` 每組一列，共 600 列。q0 是主教師的有號 logit 進度，q1 是額外教師的進度。gain 是正向修正相對 B0 的 FaceNet 增益，mirror_gain 是相對反向對照的增益。gap 是所有教師、兩側與 B0 的最大絕對進度差。`reasons.json` 只計每組第一個未通過條件。
- 10 張 PNG 各取該屬性與方向最先抽到的兩張臉。依序顯示重建、B0、三組各自的正向與反向結果。正負號只代表修正方向。預覽沒有挑選最佳案例。
- `samples.pt` 保存選擇器特徵、有效層組、標記、收益與影像索引。`run.json` 保存版本、路徑、設定與模型指紋。只有 complete 為 true 的訓練集結果可供選擇器使用。

## 判定方式

1. 固定 seed 1，只從 split=0 讀取資料。依快取標記對五屬性各取新增與移除 20 個請求，每張圖只使用一次，稀少類別優先。教師對來源判斷有分歧時保留該請求並拒絕修正。此處是平衡樣本，不能推論天然分布或保證不同照片屬於不同人。
2. 使用 editing_curves 的顯式方向，目標為 source + scale × (endpoint − source)，預設 scale=1。每個請求只算一次 B0。用套用原訓練上限後的 W+ 位移。固定生成噪聲。評分用訓練指定的縮圖模式。
3. 用來源 conditioner 的其他屬性選槽，0.5 歸為高分組。Young 的重複槽只取第一個。依請求決定方向正負。各組分別為 0–3、4–7、8–17。每層保留原位移長度，旋轉角度取 10° 與 acos(|cosine|)/2 較小者。對接近反平行的方向也限制角度，避免反向修正越過反向軸。退化層保持原值。
4. 各教師都要同意來源在請求端的另一側，且 B0、正向、反向都要越過分類邊界。兩側與 B0 的有號 logit 進度差各不超過 0.5。正向的 FaceNet 相似度須分別高於 B0 和反向對照超過 0.005，另四項平均絕對機率漂移不得高於 B0。無唇部專用損失。

角度、強度與門檻皆為先導預設，尚未校準。可用 `--angle`、`--scale`、`--logit_tol`、`--id_margin`、`--drift_tol` 設定。`--tolerances` 接受 JSON 檔，例如 `{"15":[0.5,0.7]}` 表示眼鏡依主、次教師分別指定，未列者用全域值。門檻只能在訓練資料決定。這個問題限定於保持已成功的編輯，無法證明能修復失敗編輯或特定唇色。

## 後續選用功能

先導資料支持投入時，才能考慮下列步驟。以下假設使用第一次的預設輸出。可用較大的 `--per_direction` 重新取得訓練標記，避免用重複人臉拼接多份結果。

```bash
AUDIT="output/SDFlow/b0_no_bank_final256fix/spdb_train_s100000"
python -m scripts.fit_spdb --audit_dir "$AUDIT"
```

以訓練影像索引留出 20% 來校準，其他 80% 用於擬合特徵標準化與共用 32 隱藏單元 MLP。每次選最高分有效組。只在至少 20 個校準請求被選中、正例比例至少 0.8、平均有號身分增益為正時採用門檻。200 筆先導資料只有 40 筆校準樣本，可能不足。threshold 為 null 時停用修正，保留 B0。沒有理由為了啟用修正而放寬門檻。校準數值不等於泛化成績。

已啟用的 selector 可另外在前 200 張開發臉做同一強度配對檢查。需有 `data/r50_celebahq_eval.pth`、`data/celeba_attr_resnet18.pth`、`data/model_ir_se50.pth` 和支援 ResNet weights 參數的 torchvision。使用與先導相同的 step、scale、angle、checkpoint 及方向庫。程式會檢查簽章。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.spdb --selector "$AUDIT/selector.pt"
```

開發集只用 R50 與 R18 在重建圖上都明確且同意的來源，area 縮圖至 256。選擇器只取得請求方向與模型內部特徵，推論不需要生成鏡像圖。配對評估會另生成基準圖以計算差異。dev_cases.csv 和 dev_summary.csv 記錄 R50、R18 成功率、ArcFace、非目標漂移及介入比例。harm_rate 為 B0 成功者被改壞的比例。ALL 的品質指標依有樣本的屬性等權平均，介入和失敗率按請求計算。單一強度的開發結果不可作為相同成功率下的獨立測試結論。
