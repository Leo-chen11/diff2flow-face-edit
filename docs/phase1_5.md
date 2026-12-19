# 預覽圖逐臉比較

在原本的 GPU 環境，從專案根目錄執行。使用產生原圖的 run 和步數。下例使用 final256fix 的 130k live 權重，接受 run 目錄或其 save_models 子目錄。

```bash
RUN="output/SDFlow/multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256fix"
CUDA_VISIBLE_DEVICES=0 python -m scripts.phase1_5 --checkpoint_dir "$RUN/save_models" --step 130000
```

也可以直接給訓練時存下的 PNG，從檔名推斷 run 與步數。

```bash
python -m scripts.phase1_5 --reference_grid "$RUN/save_images/130000_0_test.png"
```

需有 config.json、該步的 prior、conditioner、direction_bank 權重、原方向庫、FFHQ、StyleGAN2、評估模型、data/celeba_attr_resnet18.pth 及 data/ffhq_e4e_preds_continuous.pth。舊 checkpoint 不要替換方向庫。程式只在 run 下新增 phase1_5_s步數_時間目錄。若指定的 --out_dir 已存在，會依序加上 _rerun1、_rerun2 等後綴建立新目錄。舊資料保留，實際位置以 Output 行為準。

## 先比對原圖

按 config.json 的 preview_scale 和 fixed_balanced 順序重建訓練預覽，與 scripts.render_preview 的挑選方式可能不同。若訓練日誌有 fixed preview indices，可用 --face_ids 接空格分隔的八個整數，順序與 log 相同。索引從 split=1 第 0 列開始。若來源是其他評估腳本，請核對方向、強度、EMA 及臉孔。這些預覽臉可能在前 500 張之外，僅供診斷，記錄已檢視的 ID，避免再當全新測試樣本。

先比較 replay.png 和原圖。run.json 的 grid_mae_255 按原圖行列記錄 0 到 255 像素平均絕對差，recon_mae_255 是第一欄。沒有原檔時為 null。大於 5 的提示只是提醒人工核對。訓練預覽和存檔可能有步數或數值差異。

## 各屬性圖片的七欄

| 欄 | 實驗 |
|---|---|
| Recon | 同一來源的重建圖 |
| Run | checkpoint 所記錄的模式和退火設定 |
| Bank | 該 checkpoint 的 gate、幅度與方向，Flow 殘差歸零 |
| Flow | 強制 mix=0，保留共用縮放和位移上限 |
| Mix 50% | 強制 mix=0.5，採用訓練時含正交殘差的混合公式 |
| Bank - proj | 從 Bank 位移扣除口紅和濃妝的估計分量 |
| Flow - proj | 從 Flow 位移扣除相同分量 |

若 mix=0，Run 和 Flow 相同是預期行為。這只能分解當下的輸出，無法排除方向庫對過往訓練的影響。比較用的是該 run 學到的方向庫，與 Phase 1-4 的 12 槽平均方向不同。

## 判讀

先看 Male_detail.png 的第 4、7 列，並對照 Male.png。以訓練列的連續分數同時回歸五個目標屬性、Heavy_Makeup、Wearing_Lipstick 對 W+ 的關聯，逐層正交化後將後兩者張成的子空間從位移扣除。--projection 預設 1，可設 0.5，設 0 應還原對照。這是推論時的探索性實驗，沒有重訓或修改方向庫。投影可能降低位移長度，不能直接推論品質改善。

cases.csv 按人臉及屬性列出 conditioner 原始分數、請求改變量、R18 目標分數及沿請求方向的進度、口紅與濃妝分數的有號變化、其他四屬性平均絕對變化、FaceNet 相似度和位移長度。summary.csv 的口紅與濃妝變化取絕對值後平均。分數只是輔助。若紅唇減少但 progress 同樣下降，先排除整個編輯變弱。眼鏡沒加上時先核對 requested_delta 是否接近零或為負。固定小樣本不適合用於論文成效推論。
