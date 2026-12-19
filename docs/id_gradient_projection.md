# 身分梯度投影（`--id_project_gamma`）

推論時的後處理，不用重訓。每個 W+ 編輯量 Δ 先拿掉「會讓身分損失上升的那個分量」，再生成圖片。

## 做法

```
w = latent + Δ                                   # 編輯後的點
g = ∇_w [1 − cos(facenet(G(w)), facenet(G(latent)))]
c = <Δ, g> / |g|²                                # 逐張臉，攤平 18×512
Δ ← Δ − γ · max(c, 0) · g                        # 預設只拿掉讓損失上升的部分
```

- **梯度要在編輯後的點算。** 在原點 latent 上，身分損失是最小值，梯度為 0，投影不會有任何效果。
- **用訓練用的 facenet（`common/id_loss.IDLoss`），不用 ArcFace。** ArcFace 是評估指標，拿它投影等於直接優化評估分數。
- 比較的參考圖是重建圖 G(latent)，和訓練時 L_id 的設定一致。
- 投影會讓編輯變短，所以**一定要在相同 R50 準確率下比較**（七點階梯），不能在相同強度下比。
- 實務上 c 幾乎都是正的（越往外走，身分損失越大），所以單側和雙側（`--no-id_project_one_sided`）的結果通常差不多。

| 參數 | 預設 | 說明 |
|---|---|---|
| `--id_project_gamma` | 0（關閉） | 拿掉的比例，1 = 整個分量 |
| `--id_project_steps` | 1 | 連續投影幾次，每次重算梯度 |
| `--id_project_chunk` | 4 | 每次反向傳播的臉數（1024 px 經過 G，佔記憶體） |
| `--id_project_one_sided` | 開 | 只拿掉讓身分損失上升的分量 |

作用範圍：
- 我們的模型：`edit_single_attribute`，所以 `evaluate_sdflow.py`、`scripts/editing_curves.py`、`scripts/comparison_table.py` 都會套用。
- `scripts/editing_curves.py` 裡的 latent 空間 baseline：AdaTrans、ID-Style、PluGeN、GradCtrl、LT、StyleFlow、InterFaceGAN。
- 不套用：SDFlow、DeltaEdit（它們直接輸出圖片），以及 h-Edit、FlowEdit 這類影像空間方法。

曲線的 `.json` 會記錄 `id_project` 的設定。

成本：每張臉每一步多一次 G（1024 px）的前向加反向傳播，評估大約慢 2 到 3 倍。

## 實驗

`RUN` 必須和 γ = 0 的那條參考曲線是同一個 checkpoint，否則比的不是投影的效果。

1. Ours，γ = 0.25 / 0.5 / 1.0，各自一個資料夾（含覆蓋輪次）：

```bash
for G in 0.25 0.5 1.0; do RUN=output/<run> STEP=130000 FACE_SET=consensus OUT=output/curves_consensus_idp$G EXTRA_ARGS="--id_project_gamma $G" METHODS="ours_nocr" bash scripts/run_heldout_curves.sh; done
```

2. 和不投影的 Ours 比（R50 與 r18 各一次）：

```bash
python -m scripts.accuracy_ladder --run Ours=output/curves_consensus/ours_nocr_off500.csv --run IDP0.25=output/curves_consensus_idp0.25/ours_nocr_off500.csv --run IDP0.5=output/curves_consensus_idp0.5/ours_nocr_off500.csv --run IDP1.0=output/curves_consensus_idp1.0/ours_nocr_off500.csv --targets 40 50 60 70 80 90 95 --compact --out_dir output/figures/idp
```

同一行加上 `--judge r18` 再跑一次，看 r18 校準的版本。

3. 公平性：把最好的 γ 也套到最強的 baseline（AdaTrans）上：

```bash
RUN=output/<run> STEP=130000 FACE_SET=consensus OUT=output/curves_consensus_idp0.5 EXTRA_ARGS="--id_project_gamma 0.5" METHODS="adatrans" bash scripts/run_heldout_curves.sh
```

## 結果（2026-12-19，final256，consensus held-out）

γ = 0.5 在相同 R50 準確率下，ArcFace 每一點都相同或略低（0.937 / 0.921 / 0.904 / 0.885 / 0.866 / 0.840 / 0.819，final256 為 0.937 / 0.921 / 0.905 / 0.888 / 0.869 / 0.843 / 0.826）；r18 校準也一樣（95%：0.784 vs 0.789）。沒有幫助，預設維持關閉。時間只多 35%（50 張臉 48 秒 → 65 秒）。

## 判讀

- **有效**：在相同 R50 準確率下 ArcFace 提升，整體超過 0.003（單一屬性超過 0.009），而且 r18 校準也看得到，區域保持也沒有變差。
- **算不算我們的貢獻**：如果 AdaTrans 套上之後也進步一樣多，它就是通用的後處理，論文只能寫成附加模組。只有在 Ours 上的效果明顯大於 baseline 時，才算我們方法的一部分。
- **無效**：記錄為負面結果，預設保持關閉。
