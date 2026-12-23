# G1 · 五屬性逐層控制實驗

唯一研究問題是，在相同的編輯成功率下，依照片與編輯要求控制 W+ 的各層位移，能否比 B0 更好地保留身分與非目標區域？

## 執行

在原本能跑 B0 的環境與專案根目錄執行。

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup python -u -m scripts.train_g1 --eval_dev > logs/g1_100k.log 2>&1 &
tail -f logs/g1_100k.log
```

預設讀取 `output/SDFlow/b0_no_bank_final256fix/config.json`。若缺少，使用 train_b0 的 final256fix 設定檔並清除方向庫與舊續訓參數。可用 `--reference` 指定 run 目錄或 JSON。檢查日誌的 settings only 行。只讀設定，不載入 B0 或舊版 130k 權重。沿用原本的 batch 和硬體需求。正式 W&B 使用離線模式。

- 短跑包含訓練和續訓。確認 prior 有 G1 參數、初始為零的輸出權重已更新，並檢查啟用的 EMA 檔。出現 `[G1] smoke PASS` 後，正式訓練從頭開始。短跑另存，無須拿來評估。
- 正式訓練沿用 B0 的步數標記，第一段到 50k，第二段只接續 G1 自己的 50k 權重並重建 optimizer，到 100k。沿用 trainer 的含端點計數，兩段都包含標記 50000。輸出目錄為 `output/SDFlow/g1_layer_gate_stage1` 和 `output/SDFlow/g1_layer_gate`。已有同名目錄會停止，`--name` 可指定新的名稱。
- `--eval_dev` 對 100k 的 live 權重執行與 B0 相同的 consensus、offset 0、200 張開發照片、七個 scale 設定。結果在第二段目錄的 `g1_dev200.csv`。若只需重做評估，可從啟動日誌複製印出的 scripts.editing_curves 指令。
- `--dry_run` 只列出指令。`--smoke` 只做短跑。測試可用 `python -m unittest discover -s tests -p test_layer_gate.py`。

## 方法與判讀

保留雙速度場、conditioner、原有 loss 和凍結的 StyleGAN2。五個屬性依序為 Eyeglasses、Male、Young、Smiling、Bangs。沒有方向庫或額外的唇色 loss。訓練時的 NLL 仍由原始 Flow 計算。

對每個 W+ 層，輸入該層標準化的來源 latent、標準化的 Flow 位移、位移長度的 log1p、來源屬性與要求的屬性變化。共享 MLP 加上可學習的層位置向量，用 sigmoid 給出 18 個增益。每層初始化 0.95，只能縮小原始位移。先逐層相乘，再套用原有的整體範數上限。控制器位於 prior.layer_gate，作用於反向 ODE 完成後的編輯，與 ODE 內的速度閘門分開。訓練預覽、evaluate_sdflow、editing_curves 的 model 路徑與 editor.transform 都套用它。自行呼叫 prior 的分析程式只會取得原始 Flow。

每 500 步記錄一輪五屬性控制器統計。head_grad 是裁剪前的輸出權重梯度範數。batch_std 是每層跨樣本標準差的平均，layer_std 是每個樣本跨層標準差的平均。若兩者長期接近零，優先檢查是否只學到固定倍率。統計會受批次和編輯方向影響，無法單獨證明個人化有效。

用既有 B0 100k 的 b0_dev200.csv 對照，逐屬性檢查有效樣本、共同可達的 R50 成功率、r18、ArcFace 和區域保留。若兩組都達到 80% 再做內插，超出範圍留空。另看固定預覽的非目標變化。降低編輯強度本身不能證明改善。這是開發集判讀，沒有直接量測口紅或膚色。

訓練使用參考設定的 seed，評估固定 seed 1。比較重跑結果時維持相同環境、資料順序、批次與 ODE 設定。CPU 單元測試檢查固定輸入重載的一致性，未保證不同 GPU 或 CUDA 版本逐位相同。
