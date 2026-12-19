# 雙速度場有沒有幫助？

在 `velocity_field=dof`，兩支都能讀取人物條件 h，只有屬性分支能直接讀取 a。合成速度為 v_base(t,w,h,0) + v_attr(t,w,h,a)。固定模型和起點時，base 會改變走過的路徑，可能影響身分保持。這個結構本身沒有保證兩支正交，也沒有保證 base 專門負責身分。

## 用現有權重先測

設定 RUN 指向含 config.json 和 save_models 的目錄。使用原本評估環境、ArcFace、獨立的 R50 和 CelebA R18。以下使用 split=1 前 200 張開發臉，依各屬性的雙評審共識再篩選。舊方向庫訓練的模型只用於探索。

```bash
bash scripts/audit_dof_functionality.sh "$RUN" 130000
python -m scripts.path_straightness --checkpoint_dir "$RUN" --step 130000 \
    --sample_offset 0 --num_samples 200 --batch 4 --grid 33
```

第一條指令執行 7 次評估，在 RUN/dof_probes_s130000 下輸出曲線及兩份成功率配對表。全部跳過方向庫，沿用最終位移上限，編碼和解碼同時改動。先比相同強度的成功率，再於雙方都達到的成功率比較 ArcFace 和非目標屬性漂移。未達標的組別要保留標記。

| 組別 | 怎麼讀 |
| --- | --- |
| full | 同一模型、同一批臉的對照 |
| zero_id、shuffle_id | 身分特徵歸零、批次內循環錯配。若錯配也使結果變差，支持模型會用到正確人物的資訊。固定 batch 和排序。 |
| base_half、base_off | 基礎速度減半、歸零。若成功率相近但 ArcFace 降低，支持 base 有助身分保持。 |
| attr_half、attr_off | 屬性速度減半、歸零。歸零後同一臉的解碼不應再因目標不同而改變，可能仍有積分誤差。 |

第二條指令測量原始路徑，使用全部指定臉及 conditioner 讀值，與共識曲線的抽樣不同。每個 CNF 依解碼順序從 T 到 0 取樣，先取時間平均再跨區塊平均。查看 path_straightness.csv 中的各屬性結果。

- attr_fraction 為屬性速度長度占兩支長度總和的比例。branch_cos 小於零表示兩支有抵消。舊指標 attr_share_decode 分母是合速度長度，可能大於 1。
- base_sensitivity_attr 在固定時間和位置改回原屬性，應接近 0。attr_sensitivity_attr 測屬性分支的反應。
- base_sensitivity_id 和 attr_sensitivity_id 在同樣的位置錯配身分。敏感度為速度變化長度除以原速度長度。單張批次不計身分敏感度。敏感度大不代表品質更好。

## 要寫進論文的對照

先在相同乾淨階段一權重上做階段二對照。以已完成的乾淨階段二 run 作為 RUN，拿掉輸入身分的訊號，同時保持身分損失不變。

```bash
ARMS=noidcond OFFSET=0 NUM=200 DRY_RUN=1 bash scripts/launch_stage2_ablation.sh "$RUN" "0"
```

確認設定後移除 DRY_RUN=1。既有 noid 是移除身分損失，回答不同的問題。要主張整個架構的貢獻，另從第 0 步比較有無身分條件及單場 original、雙場 dof 的四組，匹配參數量、種子、訓練預算與方向庫。跨模型架構不可共用續訓權重。只在開發集選設定，定案後才使用 offset 500 的保留集。
