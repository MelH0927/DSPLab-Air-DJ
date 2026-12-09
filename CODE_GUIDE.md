# Air DJ 程式導覽：哪個檔案做什麼

給組員看的程式地圖。想改某個功能時，先在這裡找到要打開哪個檔案、哪個函式。

- 怎麼操作、怎麼擺手勢 → [GUIDE.md](GUIDE.md)
- 怎麼安裝、DSP 原理 → [README.md](README.md)
- **程式碼在哪、誰呼叫誰、改東西要注意什麼 → 這份**

---

## 1. 一張圖看懂

```
                         ┌───────────── 主執行緒（約 30 fps）─────────────┐
 鏡頭 ──► app.fit_view ──► tracker.HandTracker.detect ──► gestures.GestureController.update
          鏡像＋裁切         21 個關鍵點 → Hand 特徵          狀態機：旋鈕／捏合／彈指／拍手
                                                                     │ 寫入目標值
                                                                     ▼
                         ui.UI.draw ◄──── 讀取 ──────────────── params.Params
                         畫面、按鈕                                   │ 讀取
                                                                     ▼
                         ┌──── 音訊執行緒（sounddevice callback，每 512 點）────┐
                         engine.AudioEngine.render_block
                           _read：pitch.PitchBank 的音高版本 → speed.SpeedReader 變速
                           → effects：Saturation → Distortion → Wah → Delay → Reverb → Volume
                           → 喇叭／耳機
```

`params.Params` 是兩邊唯一的交會點：手勢端寫、音訊端讀，不直接呼叫對方。

---

## 2. 逐檔說明

### 進入點

| 檔案 | 做什麼 |
|---|---|
| [main.py](main.py) | 只呼叫 `airdj.app.main()`。`if __name__ == "__main__"` **不能拿掉**：音高版本用 spawn 開新 process 計算，少了這行會無限重開程式。 |

### `airdj/`：主程式

| 檔案 | 做什麼 | 主要內容 |
|---|---|---|
| [config.py](airdj/config.py) | **所有數字都在這裡**：取樣率、區塊大小、效果範圍、Reverb／Delay 參數、畫面尺寸、所有手勢門檻 | `EFFECTS` 清單決定六格的順序、範圍、預設值 |
| [params.py](airdj/params.py) | 參數的「目前值」，手勢端和音訊端共用 | `EffectParam`：一個效果的值、是否啟用、0–1 正規化（Wah 用對數刻度）、顯示文字。`Params`：六個效果＋`volume_db`＋`semitone`＋`focus`（右側儀表顯示誰）＋`reset_serial`（全部重設時通知音訊端清掉尾音） |
| [app.py](airdj/app.py) | 主迴圈，把所有東西接起來 | `main()`：讀參數、建立各物件、開鏡頭、跑迴圈、處理鍵盤滑鼠。`open_camera()`：自動跳過黑畫面的鏡頭。`fit_view()`：鏡像＋裁切。`pick_file()`：開檔案選單（另開 process）。`toggle_record()`：開始／停止錄音，停止時寫出 `_gestures.csv`。`toggle_features()`：按 `F` 開始／停止記錄手部特徵，寫出 `_features.csv` |
| [ui.py](airdj/ui.py) | 用 OpenCV 畫整個視窗、判斷滑鼠點到哪 | `cell_of()`：掌心座標 → 哪一格（手勢端也用它）。`hit()`：滑鼠點到哪個按鈕。`draw()` → `_camera()`（格子、手部骨架、旋鈕環）、`_panel()`（右側儀表、Volume／Pitch 卡片、提示）、`_bar()`（播放列）。按 `D` 時的 debug 數值也在 `_hand()` 裡畫 |

### `airdj/vision/`：影像 → 手勢

| 檔案 | 做什麼 | 主要內容 |
|---|---|---|
| [tracker.py](airdj/vision/tracker.py) | 包裝 MediaPipe，把 21 個關鍵點算成手勢要用的特徵 | `Hand`：`center`（掌心）、`palm_w`（掌寬，量前後）、`curl`（彎曲度）、`gap_ti`／`gap_tm`（拇指到食指／中指的距離）、`orientation()`（旋鈕角度）。`HandTracker.detect()`：一幀畫面 → `Hand` 清單。`ensure_model()`：模型不在就下載 |
| [gestures.py](airdj/vision/gestures.py) | 手勢狀態機：特徵 → 改 `Params` | `update()`：每幀先判斷拍手，再逐手呼叫 `_hand()`。`_hand()`：依 `idle`／`knob`／`pinch` 分流。旋鈕：`_grip_ok()`、`_start_knob()`、`_knob()`（角度累加、移動平均、死區）。捏合：`_start_pinch()`、`_pinch()`（音量／音高、軸鎖定）。`_snap()`：彈指（含「短捏合其實是彈指」的還原）。`_clap()`、`_fire_clap()`：拍手（含合攏那幀手消失的備援）。`_log()`：錄音時記下每幀控制量。`_trace_features()`：按 `F` 時記下每幀手部特徵 |

### `airdj/audio/`：DSP

| 檔案 | 做什麼 | 主要內容 |
|---|---|---|
| [engine.py](airdj/audio/engine.py) | 即時音訊引擎：播放、效果串接、錄音 | `load_audio()`：讀檔 → 單聲道 → 重取樣到 44.1 kHz → 正規化。`AudioEngine.load()`：建立 `PitchBank`，重建效果串。`_callback()`：sounddevice 每次要聲音時呼叫。**`render_block()`：一個區塊的完整處理，效果順序在這裡**。`_read()`：從目前的音高版本變速讀取，換音高時交叉淡化。`toggle_record()`：寫出 `_dry.wav`／`_wet.wav` |
| [effects.py](airdj/audio/effects.py) | 六種效果，每個類別自己保存跨區塊的狀態 | `Reverb`（FFT overlap-add 摺積，`make_reverb_ir()` 產生脈衝響應）、`Delay`（環形緩衝＋回授）、`saturate()`／`hard_clip()`＋`Waveshaper`（混入比例、位準對齊）、`Wah`（RBJ 帶通，`bandpass_coeffs()`）、`Volume`（dB → 倍數，20 ms 斜坡）。`ramp()`：參數變化時逐點內插，避免爆音 |
| [speed.py](airdj/audio/speed.py) | 變速讀取 | `SpeedReader.read()`：小數讀取指標＋線性插值。`_filtered()`：速度 > 1 時先用 8 階 Butterworth 低通（截止 0.92·Fs/2s）避免混疊，濾波器狀態會延續 |
| [pitch.py](airdj/audio/pitch.py) | 音高：phase vocoder＋重取樣 | `stft()`、`time_stretch()`（phase vocoder 核心）、`pitch_shift()`（伸縮後 `resample_poly`）。`PitchBank`：載入時用 2 個 process 在背景算 −4～+4 半音，存到 `.cache/`，先算離 0 近的 |

### `tools/`：獨立執行的腳本（不用開 app）

| 指令 | 輸入 | 輸出 | 什麼時候用 |
|---|---|---|---|
| `python tools/verify_dsp.py` | 無（自己產生測試訊號） | 終端機 11 項 PASS/FAIL；`figures/*.png` | 改了任何 DSP 程式之後；報告要放驗證圖時 |
| `python tools/analyze_recording.py [路徑]` | `recordings/` 裡的一組錄音（預設最新一筆） | `_compare.png`（處理前後波形＋時頻圖）、`_gestures.png`（原始 vs 平滑控制量）、終端機印出抖動量 | 在 app 錄完音之後 |
| `python tools/make_demo_wav.py` | 無 | `assets/demo_loop.wav`（32 秒，120 BPM） | 測試音檔不見或想重做時 |

`verify_dsp.py` 直接 import `airdj/audio/` 裡的類別，所以它測的就是 app 實際在跑的程式碼。

---

## 3. 追一個值：轉 Reverb 旋鈕時發生什麼

1. **app.py** `main()` 迴圈讀一幀，`fit_view()` 鏡像裁切。
2. **tracker.py** `detect()` 回傳一個 `Hand`，算好 `curl`、`grip_gap`、`center`。
3. **gestures.py** `_hand()`：手在 Reverb 格上（`ui.cell_of()`）、`_grip_ok()` 成立，連續 4 幀 → `_start_knob()` 記下起始角度與起始值。
4. 之後每幀 `_knob()`：`orientation()` 算角度 → 累加變化量 → 3 幀平均 → 扣 4° 死區 → 除以 60° → 寫入 `params.effects["reverb"].value`，並把 `active` 設成 `True`。
5. **ui.py** `draw()` 讀同一個值，畫出旋鈕環與右側儀表。
6. 音訊執行緒下一次呼叫 **engine.py** `render_block()`，讀到新的濕聲比例，交給 **effects.py** `Reverb.process()`；`ramp()` 讓比例在 512 點內平滑變過去。
7. 如果正在錄音，`render_block()` 把處理前後的區塊存起來，`gestures._log()` 記下這一幀的控制量。

音量／音高走的路一樣，只是第 3–4 步換成 `_start_pinch()`／`_pinch()`，寫入 `volume_db`／`semitone`；音高的變化在 `engine._read()` 裡切換音高版本。

---

## 4. 我想要……要改哪裡

| 想做的事 | 打開 | 備註 |
|---|---|---|
| 調手勢門檻、靈敏度 | `config.py` 的 gestures 區 | 先在 app 按 `D` 看實際數值，對照 GUIDE.md 第 8 節 |
| 改效果的範圍、預設值 | `config.EFFECTS` | 見第 6 節「EFFECTS 的順序」 |
| 改 Reverb 的聲音 | `config.REVERB_*`、`effects.make_reverb_ir()` | |
| 改 Delay 時間、回授 | `config.DELAY_SAMPLES`、`DELAY_FEEDBACK` | `DELAY_SAMPLES` 是樣本數，改 `FS` 時要跟著改 |
| 改效果串接順序 | `engine.render_block()` | |
| 新增一種效果 | `effects.py` 加類別 → `engine._build_chain()` 建立 → `render_block()` 接進去 → `config.EFFECTS` 加一行並調 `GRID_ROWS`／`GRID_COLS` | `params.py`、`ui.py` 會自動跟著 `EFFECTS` 長出新的一格 |
| 改音高演算法或 `PV_NFFT`／`PV_HOP` | `pitch.py`、`config.py` | **一定要改 `pitch.ALGO_VERSION` 或刪掉 `.cache/`**，見第 6 節 |
| 改變速的插值或抗混疊 | `speed.py` | 改完跑 `verify_dsp.py` 看 `speed_alias.png` |
| 新增一種手勢 | `tracker.Hand` 加特徵 → `gestures._hand()` 加判斷 → `ui._hand()` 的 debug 行加數值 | |
| 改平滑方式（移動平均以外的濾波器） | `gestures._knob()`、`_pinch()` 裡的 `hist`／`vhist`／`yhist` | 長度由 `config.SMOOTH_N` 控制 |
| 改畫面配置、顏色 | `ui.py` 開頭的常數；`config.py` 的 camera / UI 區 | |
| 加鍵盤快捷鍵 | `app.main()` 迴圈裡的 `k == ord(...)` | |
| 鏡頭選錯 | `app.open_camera()`，或直接 `--camera N` | |
| 錄音多存一些東西 | 音訊：`engine.render_block()`；手勢：`gestures._log()` 與 `app.toggle_record()` 的 CSV 欄位 | |
| 爆音、斷續 | `config.AUDIO_LATENCY`；檢查 `render_block()` 有沒有變慢 | |
| 產生報告用的圖 | `tools/verify_dsp.py`（理論驗證）、`tools/analyze_recording.py`（實際錄音） | 新的驗證可以照 `check()` 的寫法加在 `verify_dsp.py` 最後 |

---

## 5. 誰在哪裡執行

| 執行單位 | 跑什麼 | 注意 |
|---|---|---|
| 主執行緒 | `app.main()` 迴圈：鏡頭、MediaPipe、手勢、畫面、鍵盤 | fps 受 MediaPipe 速度限制 |
| 音訊 callback 執行緒（sounddevice 建立） | `engine._callback()` → `render_block()` | **每 11.6 ms 一定要交出 512 點**。不要在這裡 print、讀檔、配置大量記憶體 |
| 載入執行緒 | `engine.load()`：讀檔、建立 `PitchBank` | 所以載入時畫面不會卡住 |
| 2 個 pitch worker process | `pitch._render()`：算一個音高版本並存成 `.npy` | 算好後由 `PitchBank._done()` 放進 `versions` |
| 檔案選單 process | `app.pick_file()`（macOS 用 `osascript`，其他系統用 tkinter） | 和 OpenCV 的視窗分開，避免互相卡住 |

手勢端與音訊端之間不用 lock：CPython 中單一屬性的寫入是原子操作，音訊端每個區塊開頭讀一次最新值（見 `params.py` 開頭說明）。`AudioEngine._lock` 只用來保護載入新檔和跳轉進度。

---

## 6. 會讓人踩到的地方

- **`EFFECTS` 的順序**決定：格子位置（左上起，一列兩格）、鍵盤 `1`–`6` 對應哪一格。另外 `engine._build_chain()` 用 `C.EFFECTS[3][3]`、`C.EFFECTS[4][3]` 取 Saturation／Distortion 的最大驅動值，**調換順序會拿錯數字**。
- **音高快取不會因為參數改變而失效**：`.cache/` 的檔名只包含「音檔雜湊＋`ALGO_VERSION`＋半音數」。改了 `PV_NFFT`、`PV_HOP` 或 `pitch.py` 後，如果沒改 `ALGO_VERSION`（例如改成 `"pv2"`）或刪掉 `.cache/`，聽到的還是舊版本。
- **效果第一次被轉動才啟用**（`active = True`）。只是握住、沒轉，`render_block()` 會讓它旁路。
- **變速的抗混疊濾波器只在速度 > 1.005 時開啟**；減速不需要。
- **錄音的 dry 不是原始檔**：它是變速、移調之後、效果之前的訊號。要比較變速／移調本身，請另外拿原始音檔來比。
- **`render_block()` 最後輸出會被夾在 ±1**（`_callback()` 裡的 `np.clip`），音量很大時聽到的失真可能來自這裡，不是 Distortion。

---

## 7. 產生的檔案

| 位置 | 誰寫的 | 可以刪嗎 |
|---|---|---|
| `.cache/*.npy` | `pitch.PitchBank` | 可以，下次載入會重算 |
| `recordings/` | `engine.toggle_record()`（WAV）、`app.toggle_record()`（CSV）、`analyze_recording.py`（PNG） | 報告素材，刪前先確認 |
| `figures/` | `verify_dsp.py` | 可以，重跑就有 |
| `models/hand_landmarker.task` | `tracker.ensure_model()` | 可以，會重新下載（約 8 MB） |
| `assets/demo_loop.wav` | `make_demo_wav.py` | 有進 git，不建議刪 |

以上除了 `assets/` 都在 `.gitignore` 裡。
