# Air DJ 使用指南

用筆電鏡頭的手勢，即時控制音檔的六種效果、音量與音高。
EE366200 DSP Lab 期末專題（第五組）。

---

## 0. 與 proposal 不同的地方

| 項目 | Proposal 原本 | 現在的做法 |
|---|---|---|
| 單格重設（彈指） | 鏡頭確認位置，加上麥克風確認彈指聲 | **只用鏡頭**。先看到拇指尖碰中指尖，接著在 0.25 秒內看到中指打到掌心、拇指離開，就算彈指。不開麥克風。 |
| Volume / Pitch | 先點右側 Volume 或 Pitch 按鈕，再捏合調整 | **不用選按鈕**。任何位置捏合（拇指＋食指）後：手往前／往後 → 音量；手往上／往下 → 音高。同一次捏合由先出現的明顯動作決定調哪一項，避免往前推時順便改到音高。 |
| 六格效果 | 移到格子，捏合後轉手 | **不用捏合**。手擺成「握著一個小罐子」的姿勢（像握住旋鈕），停在格子上約 0.15 秒鎖定，然後順時針／逆時針轉。 |

其餘依照 proposal：2×3 格介面、轉 60° 掃過全幅、4° 死區、3 幀移動平均、捏合門檻 0.25／0.35、拍手門檻 2／0.7 個掌寬、0.35 秒，以及 4.2 節所有音訊效果的作法。

---

## 1. 安裝（第一次）

需要 Python 3.10 – 3.12。

```bash
cd "final project"
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- 手部模型 `models/hand_landmarker.task` 已放好；如果不見了，第一次執行時會自動下載（約 8 MB）。
- **macOS 鏡頭權限**：第一次執行會跳出權限詢問。沒有跳出或畫面全黑時，到「系統設定 → 隱私權與安全性 → 相機」，打開你用來執行的 App（Terminal、iTerm 或 VS Code），然後**重新開啟那個 App**。
- 建議用**耳機**：喇叭聲音大時，展示會比較吵，也比較難聽出效果差異。

---

## 2. 執行

```bash
source .venv/bin/activate
python main.py                       # 自動載入 assets/demo_loop.wav
python main.py 你的歌.wav            # 指定音檔
python main.py --camera 1            # 指定鏡頭（預設自動找第一個有畫面的鏡頭）
python main.py --device 3            # 指定輸出裝置（編號用 python -m sounddevice 查）
```

- 可以讀 WAV／FLAC／OGG／MP3。程式會轉成單聲道、44.1 kHz。
- 載入後，程式會在背景算出 −4 到 +4 半音的 8 個音高版本。右側面板會顯示「pitch versions n/9 ready」；30 秒的音檔約 3 秒算完。算好的版本會存進 `.cache/`，同一首歌下次載入會直接讀取。
- 音高版本還沒算好時，可以先做手勢，等版本好了就會自動切換。
- 建議展示音檔長度在 2 分鐘以內，載入比較快。
- 沒有音檔時，可以執行 `python tools/make_demo_wav.py` 產生 32 秒的測試 loop（鼓、bass、和弦、旋律）。

---

## 3. 介面

```
┌──────────── 鏡像攝影畫面 ────────────┐┌──── 右側面板 ────┐
│ Speed          │ Reverb               ││ ADJUSTING        │
│────────────────┼──────────────────────││ Wah-wah          │
│ Delay          │ Saturation           ││   (半圓儀表)     │
│────────────────┼──────────────────────││  1,350 Hz        │
│ Distortion     │ Wah-wah              ││ Volume │ Pitch   │
└──────────────────────────────────────┘└──────────────────┘
[Import WAV] [Play]  ────●────────  0:12 / 0:32   [Record] [Reset all]
```

- 手移到格子上，格子會反白（只有反白，不會改任何值）。
- 鎖定的格子會出現深綠色粗框，手的周圍會出現一圈旋鈕刻度。
- 右側儀表顯示「正在調整」或「最後調整」的項目。每格左上角是目前的值，`OFF` 表示旁路。
- 手部骨架的顏色：白色＝待機，深綠＝正在轉旋鈕，橘色＝捏合中（音量／音高）。

---

## 4. 手勢

### 4.1 六格效果：握罐子＋轉動

1. **手掌朝向鏡頭**，五指彎成 C 形，好像從正面抓住一個直徑約 6–7 cm 的小罐子（罐裝咖啡、養樂多的粗細）。拇指和其他手指之間要留出「罐子」的空間，不要捏起來，也不要握成拳頭。
2. 讓掌心停在想調的格子上。手中央會出現一圈逐漸填滿的進度環，滿了就鎖定（約 4 幀，0.15 秒）。
3. **在螢幕平面上轉手**，就像轉一個朝向你的旋鈕：
   - 順時針（以螢幕上看到的方向為準）→ 數值變大
   - 逆時針 → 數值變小
   - 先有 4° 死區；之後轉 60° 就是從最小到最大。
4. 鎖定期間，手移過其他格子也不會換格。
5. **張開手**（或握成拳）就會放開，數值保留。手腕轉不過去時，張開手、轉回來、重新握住再繼續轉，就像轉真的旋鈕一樣。
6. 手離開畫面也會放開，數值保留。

效果第一次被「轉動」時才會打開（從 `OFF` 變成有數值）。只是握住、沒有轉，效果不會打開。

| 格子 | 調整的參數 | 範圍 | 重設後 |
|---|---|---|---|
| Speed | 播放速度（音高會跟著變） | 0.75× – 1.5× | 1.00× |
| Reverb | 濕聲比例 m | 0 – 60 % | OFF |
| Delay | 濕聲比例（250 ms、回授 0.35） | 0 – 50 % | OFF |
| Saturation | 驅動增益 g（tanh） | 1× – 4× | OFF |
| Distortion | 驅動增益 g（夾在 ±0.45） | 1× – 8× | OFF |
| Wah-wah | 帶通中心頻率（對數刻度） | 350 – 2,500 Hz | OFF |

Saturation 和 Distortion 在 1× 時等於旁路，驅動加大時會逐漸混入。輸出位準以振幅 0.5 的輸入為基準對齊，所以聽到的差異主要是音色，不是音量。

### 4.2 音量與音高：捏合＋移動（不用按按鈕）

1. 在畫面任何位置**捏合拇指與食指**，骨架會變橘色。
2. 接著：
   - **手往鏡頭靠近 → 音量變大；往後退 → 變小**。掌寬變化 30 % 約等於 12 dB，範圍 −24 到 0 dB。一開始是 0 dB，所以要先往後退才會變小。
   - **手往上 → 升調；往下 → 降調**。移動畫面高度的 18 % 約等於 4 個半音，範圍 −4 到 +4 半音，以半音為單位切換。
3. 同一次捏合，**先出現的明顯動作決定這次調什麼**。手中央的文字會顯示 `Volume …` 或 `Pitch …`。想換另一項，就放開再捏一次。
   - 想同時調兩項，把 `config.py` 的 `PINCH_AXIS_LOCK` 改成 `False`。
4. 鬆開手指就放開，數值保留。
5. 手掌側轉時，掌寬會突然變小，這時程式會暫停改音量，避免誤判成「往後退」。

### 4.3 單格重設：彈指（只用鏡頭）

1. 一隻手（畫面中只有這一隻手）停在要重設的格子上。
2. 先把拇指尖和中指尖貼在一起（彈指的預備動作）。
3. 彈指：中指打到掌心、拇指彈開。
4. 右側會出現 `Snap: reset <效果名>`，該格回到預設值。

說明與限制：
- 程式用「預備姿勢」加上「0.25 秒內變成彈完的姿勢」來判斷，只是慢慢張開手指不會觸發。
- 彈指很快，鏡頭偶爾會有一兩幀模糊、看不到手；判斷時間窗已經包含這種情況。
- 預備和彈完都要在**同一格**。正在捏合或轉旋鈕時不會判斷彈指。
- 判斷不到時，按 `D` 打開 debug 數值看 `thumb-mid` 和 `mid curl`，再照第 8 節調整。真的不穩定時，展示可以用鍵盤 `1`–`6` 代替。

### 4.4 全部重設：拍手

1. 雙手都在畫面中，先**分開**（距離超過 2 個掌寬）。
2. 在 0.35 秒內**快速合攏**（距離小於 0.7 個掌寬）。
3. 速度回到 1×、音量 0 dB、音高 0 半音，六個效果全部旁路，並從目前位置繼續播放。

雙手貼在一起時，偵測器有時會把兩隻手看成一隻；程式也會把這種情況算成拍手。拍完後要再分開，才能拍下一次。拍手的優先順序高於彈指。

---

## 5. 滑鼠與鍵盤

| 操作 | 功能 |
|---|---|
| `Import WAV` / `O` | 選音檔 |
| `Play` / 空白鍵 | 播放／暫停 |
| 點進度列 / `,` `.` | 跳到該位置 / 倒退、快轉 5 秒 |
| `Record` / `C` | 開始／停止錄音（見第 6 節） |
| `Reset all` / `R` | 全部重設 |
| `1`–`6` | 重設單格（Speed、Reverb、Delay、Saturation、Distortion、Wah-wah），手勢的備用方案 |
| `D` | 顯示／隱藏 debug 數值（調門檻用） |
| `Q` / `Esc` | 離開 |

---

## 6. 錄音與報告用的圖

按 `Record` 開始、再按一次停止。`recordings/` 裡會出現：

- `airdj_<時間>_dry.wav`：效果前的訊號（已經套用速度、音高）
- `airdj_<時間>_wet.wav`：效果與音量之後的訊號
- `airdj_<時間>_gestures.csv`：每一幀的手勢控制量（原始值、平滑後）與參數值

兩個 WAV 逐點對齊，可以直接拿來試聽比較。接著執行：

```bash
python tools/analyze_recording.py                 # 分析最新的一筆
python tools/analyze_recording.py recordings/airdj_20261221_140000
```

會產生：
- `_compare.png`：處理前後的波形與時頻圖
- `_gestures.png`：原始控制量與移動平均，加上參數變化。終端機也會印出逐幀抖動量，可以用來比較 proposal 提到的平滑設定。比較方法：改 `config.py` 的 `SMOOTH_N`，各錄一段手停住的畫面，比較抖動量和反應延遲。

---

## 7. 驗證 DSP（報告用）

```bash
python tools/verify_dsp.py
```

不需要鏡頭。會印出 11 項 PASS/FAIL，並把圖存到 `figures/`：

| 檢查 | 內容 | 圖 |
|---|---|---|
| Reverb | 單一脈衝的濕聲等於 h；512 點區塊 overlap-add 和 `scipy.signal.oaconvolve` 的誤差約 1e-15 | `reverb.png` |
| Delay | 回聲出現在 250、500、750… ms，每次是上一次的 0.35 倍 | `delay.png` |
| Saturation / Distortion | 正弦波通過不同增益的波形與諧波 | `saturation_distortion.png` |
| Wah-wah | 白噪音在中心頻率 350 → 2500 Hz 掃頻時的時頻圖 | `wah.png` |
| Speed | 1.5× 時，有／沒有抗混疊低通的 chirp 時頻圖 | `speed_alias.png` |
| Pitch | 440 Hz 移 ±4 半音，量到的頻率誤差在 0.1 cent 以內，長度不變 | `pitch.png` |
| Volume | −6 dB = 0.501 倍，20 ms 斜坡 | — |

---

## 8. 調整手勢門檻（展示前一定要做）

手勢門檻是第一輪的起點（proposal 4.1.2），還沒有用真人、真鏡頭校正過。每個人的手、光線、和鏡頭的距離都不同，**展示前請在現場的光線下調一次**。

1. `python main.py`，按 `D`。畫面左下角會顯示每隻手的即時數值：
   - `curl`：四指平均彎曲比例（指尖到手腕 ÷ 掌指關節到手腕）。手攤平約 1.9，握罐子約 1.3–1.6，握拳約 1.0。
   - `grip gap`：拇指尖到食指尖、中指尖距離的較小值 ÷ 掌寬。捏合 < 0.3，握罐子約 0.6–1.4。
   - `thumb-idx`、`thumb-mid`、`mid curl`：判斷捏合和彈指用。
   - 中括號是目前的門檻。
2. 擺出每種手勢，記下數值，再修改 `airdj/config.py`：

| 問題 | 調整 |
|---|---|
| 握罐子鎖不住 | 看握著時的 `curl`、`grip gap`，放寬 `GRIP_CURL_MIN/MAX`、`GRIP_GAP_MIN/MAX` |
| 手只是放鬆就鎖定格子 | 放鬆時 `curl` 多半 ≥ 1.7：把 `GRIP_CURL_MAX` 調低一點，或把 `GRIP_DWELL_FRAMES` 調高 |
| 轉太敏感／太鈍 | `KNOB_FULL_RANGE_DEG`（預設 60°）、`KNOB_DEADZONE_DEG` |
| 停住時數值還在跳 | `SMOOTH_N` 調高（反應會變慢） |
| 捏合判斷不到或太容易觸發 | `PINCH_ON`、`PINCH_OFF` |
| 音量太敏感 | `VOL_DB_PER_REL`；側轉誤判就調 `VOL_SIDE_TURN_TOL` |
| 音高太敏感 | `PITCH_FULL_FRAC`（越大越不敏感） |
| 彈指判斷不到 | 預備時看 `thumb-mid` 是否 < `SNAP_READY_GAP`；彈完看 `mid curl` 是否 < `SNAP_MIDDLE_CURL`、`thumb-mid` 是否 > `SNAP_FIRED_GAP`；也可以加長 `SNAP_WINDOW_S` |
| 彈指誤觸 | 縮短 `SNAP_WINDOW_S`、提高 `SNAP_FIRED_GAP` |
| 拍手判斷不到 | 加長 `CLAP_WINDOW_S`，或提高 `CLAP_TOGETHER` |

鏡頭穩定度建議：光線從前方照、背景不要太雜、手離鏡頭約 40–70 cm。偵測器在畫面約 25–30 fps 時表現最好，右下角有顯示 fps。

---

## 9. 建議的展示流程

1. 播放原音（全部 OFF），按 `Record` 開始錄。
2. 握 Reverb 轉到約 35 %，張開手 → 握 Delay 轉一點 → 示範「鎖定時跨格也不會換格」。
3. 握 Wah-wah 左右來回轉，讓觀眾聽到頻帶移動。
4. 握 Saturation，再握 Distortion，比較軟削波和硬削波。
5. 捏合往後 → 音量變小；捏合往上 → 升兩個半音。
6. 握 Speed 加速到 1.3×。
7. 在 Reverb 格上彈指，只重設 Reverb。
8. 拍手 → 全部重設，音樂從目前位置繼續播放。
9. 停止錄音，執行 `tools/analyze_recording.py`，展示處理前後的波形和時頻圖。

---

## 10. 疑難排解

| 狀況 | 處理 |
|---|---|
| 畫面全黑或顯示 “No camera image” | 程式啟動時會自動跳過沒有畫面的鏡頭，終端機會印出 `[camera] using camera N`。附近有 iPhone 時，鏡頭 0 常常是 iPhone 的「接續互通相機」，只會送出黑畫面，內建的 FaceTime 鏡頭就會變成 1。如果還是選錯，用 `--camera 0`／`1` 手動指定。其他可能原因：鏡頭權限（第 1 節）沒開，或其他 App（Zoom、FaceTime）正在使用鏡頭 |
| 沒有聲音 | 檢查是否按了 Play；用 `python -m sounddevice` 看裝置，再用 `--device N` 指定 |
| 聲音有爆音、斷續 | 把 `config.py` 的 `AUDIO_LATENCY` 調到 0.1；或關掉其他耗 CPU 的程式 |
| fps 很低 | 關閉 debug；接上電源；`CAM_VIEW_W/H` 調小（例如 704×396） |
| 改了音高沒反應 | 右側顯示 “waiting for …”，代表那個音高版本還在算 |
| 檔案選單沒跳出（Windows／Linux） | 改用指令列帶檔名：`python main.py song.wav` |

---

## 11. 程式架構（對應 proposal 章節）

```
main.py                    進入點
airdj/config.py            所有門檻、範圍、效果參數
airdj/params.py            手勢端與音訊端共用的參數狀態
airdj/app.py               主迴圈：鏡頭 → 關鍵點 → 手勢 → 參數 → 畫面
airdj/ui.py                介面繪製、滑鼠按鈕（Fig. 2）
airdj/vision/tracker.py    MediaPipe Hand Landmarker，掌心、掌寬、彎曲度等特徵（4.1）
airdj/vision/gestures.py   握罐旋鈕、捏合音量／音高、彈指、拍手（4.1.1、4.1.2）
airdj/audio/engine.py      即時播放、效果串接順序、錄音（3.1、4.2）
airdj/audio/effects.py     Reverb、Delay、Saturation、Distortion、Wah-wah、Volume（4.2）
airdj/audio/speed.py       小數讀取指標＋線性插值＋抗混疊低通（4.2.2 Speed）
airdj/audio/pitch.py       自寫 phase vocoder＋重取樣，背景預先產生 −4～+4 半音（4.2.2 Pitch）
tools/verify_dsp.py        各效果的驗證與作圖
tools/analyze_recording.py 錄音前後比較、手勢平滑分析
tools/make_demo_wav.py     產生測試用 loop
```

音訊端每 512 點（11.6 ms）為一個區塊：讀取對應音高版本 → 依速度插值 → Saturation → Distortion → Wah-wah → Delay → Reverb → Volume。參數改變時都用斜坡或交叉淡化；Delay、Reverb、濾波器的狀態會延續到下一個區塊。手勢端與音訊端各用自己的速率更新：音訊端在每個區塊開頭讀取最新的目標值。
