# Skyhook Run · Curriculum PPO

使用 Python 3.12，在解壓縮後的資料夾執行。

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m playwright install chromium
py -3.12 train.py
```

`isTrain: true` 自動開啟遊戲並訓練。調快時可將 `headless` 設為 `true`，並將 `train_speed` 設為 `0` 取消限速。`isTrain: false` 在預設瀏覽器以正常速度開啟手動遊戲。若要使用已安裝的 Chrome，可以將 `browser_channel` 設為 `"chrome"`。

| 檔案 | 用途 |
| --- | --- |
| env.py | 瀏覽器、觀測、可用動作、reward、episode 結束條件 |
| replayBuffer.py | 儲存當前 rollout，計算 GAE，供一次 PPO 更新使用後清空 |
| agent.py | 根據 mask 選動作、估算 value、更新 PPO |
| nn.py | Actor-Critic 網路 |
| train.py | 啟動遊戲、跑回合、切換課程、寫入結果 |
| hyperparameters.json | 訓練速度、獎勵、超參數及晉級門檻 |

課程依序為鉤索移動、接球、持球反擊、一般戰鬥、平衡型 Boss。Agent 有五個動作：等待、放開目前鉤索、勾前方屋頂、抓最近的可抓球、向敵人釋放手中的球。環境用遊戲內部狀態算瞄準與簡單的移動預判。動作是否合法由 mask 標記，沒有人工示範資料。

最近 20 個訓練回合的成功率達到 80% 會晉級。這是訓練中的晉級判定，未做獨立評估。高難度關卡的收斂與晉級速度需要實跑確認。初始 seed 控制 PyTorch；遊戲本身的地形和物件保有自己的隨機來源。畫面播放速度是上限。

每次訓練會建立 `training_runs/日期-時間/`。用 Excel 或文字編輯器打開 `episodes.csv`，在 `config.json` 查看該次設定。模型檔是 `checkpoint.pt`，可透過 PyTorch 讀取。按 Ctrl+C 會儲存最近一次更新的權重，離開後直接刪除該次訓練的資料夾即可清除結果。每次執行都會從新模型開始。
