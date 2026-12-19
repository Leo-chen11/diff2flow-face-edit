# 方向庫可靠度實驗

先完成[訓練集方向庫](train_only_bank.md)。舊 checkpoint 可用於診斷，不能取代獨立評估。

## 先量測

設定 RUN 指向含 config.json 的訓練目錄。此診斷讀取訓練集，採固定強度、訓練版屬性端點、eval 模式與無增強的重建圖。適用於主教師為 R34 的 run。需有訓練教師和 FaceNet 權重。這與訓練時的隨機強度和 dropout 有差別。

```bash
python -m scripts.audit_bank_reliability --checkpoint_dir "$RUN" --step 70000 \
    --num_samples 500 --audit_scale 1 --audit_csv "$RUN/bank_s70k.csv"
```

每筆為一張訓練臉和一個屬性。valid 要求方向非零，active 表示有效且 Flow 與方向庫位移的 cosine 小於該 run 的 margin，未乘退火係數。優先查看各屬性的觸發率及低分案例。如果 hinge 已很少觸發，重新加權的影響有限。分數本身不能證明改善。

## 再做對照

訓練時 `--bank_reliability` 預設關閉。開啟後，在先驗權重為正時額外渲染 G(w + dir_delta)，不混入 Flow 殘差。只使用凍結的訓練教師和 FaceNet，無額外推論步驟。每個樣本的係數為三者乘積，均不回傳梯度。

- target 取所有教師中最低的進度。新增用 (新分數 − 原分數) / max(1 − 原分數, 0.1)，移除用 (原分數 − 新分數) / max(原分數, 0.1)，裁切到 [0,1]。
- identity 為 FaceNet 相似度，裁切到 [0,1]。
- preserve 為 1 減去其他已選屬性機率變化的平均絕對值，跨教師平均。

此實驗只改 cosine hinge，不改交棒比例。損失除以有效樣本數，保留低分帶來的整體降權。比較組共用相同的乾淨 checkpoint、seed、資料順序與退火排程。訓練命令僅更改以下選項與 run 名稱。

| 組別 | 額外訓練選項 |
| --- | --- |
| B0 無先驗 | `--bank_prior_weight 0` |
| B1 固定 | `--bank_prior_weight 0.1` |
| B2 平均強度匹配 | 將 0.1 乘訓練樣本平均可靠度，填入 `--bank_prior_weight` |
| B3 逐屬性 | `--bank_prior_factors 15:0.75,39:0.4`，數字為示例，未列者為 1 |
| B4 逐樣本 | `--bank_reliability` |

B2/B3 僅用訓練資料估計。B4 會記錄 bank/target、bank/identity、bank/preserve、bank/reliability，可核對實際平均係數。比較相同成功率的 ArcFace、區域與非目標屬性保持，另記錄訓練耗時及顯存。
