# Air DJ

用筆電鏡頭的手勢即時控制音檔效果的 DSP 效果器。
EE366200 數位訊號處理實驗 期末專題，第五組（蔡佳真、何宇恆、林映君）。

- 手擺成**握小罐子**的姿勢，停在畫面六格中的一格上，像轉旋鈕一樣轉動，就能調 Speed、Reverb、Delay、Saturation、Distortion、Wah-wah
- 在任意位置**捏合**（拇指＋食指）後：手往前、往後移動 → 調音量；手往上、往下移動 → 調音高
- 在某一格上**彈指** → 只重設那一格；雙手**拍手** → 全部重設

> 怎麼操作、怎麼擺手勢、怎麼調門檻，請看 **[GUIDE.md](GUIDE.md)**。
> 這份 README 說明**怎麼安裝**和**程式怎麼運作**。
> 想知道**哪個檔案、哪個函式負責什麼**，改功能時要動哪裡，請看 **[CODE_GUIDE.md](CODE_GUIDE.md)**。

---

## 快速開始

需要 Python 3.10 – 3.12，macOS 或 Windows。

```bash
git clone <repo-url> air-dj && cd air-dj
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                     # 載入 assets/demo_loop.wav
python main.py 你的歌.wav           # 或指定音檔
python main.py --layout stacked    # 展示用：視窗佔右半個螢幕，左半邊放簡報
python main.py --pitch offline     # 改用預先算好的音高版本（執行中按 P 也能切換）
```

- 第一次執行時，會自動下載 MediaPipe 手部模型（約 8 MB）到 `models/`。
- macOS 要允許 Terminal 或 VS Code 使用相機（系統設定 → 隱私權與安全性 → 相機），設定後要重開那個 App。
- `--layout stacked`：鏡頭畫面在上、數值面板在中間、播放列在最下面。視窗大小依主螢幕自動算成半個螢幕，並移到右半邊（`--dock left` 放左半邊，`--dock none` 不移動）。鏡頭畫面會比較接近 4:3，所以左右兩側會裁掉一點。想預設就用這個版面，把 `config.py` 的 `LAYOUT` 改成 `"stacked"`。
- 預設用 Mac 內建的 FaceTime 鏡頭，就算 iPhone 的接續互通相機在旁邊也不會抓到手機。內建鏡頭沒有畫面時，才改用第一個有畫面的鏡頭。也可以用 `--camera N` 指定鏡頭；不想優先用內建鏡頭，把 `config.py` 的 `CAMERA_PREFER_BUILTIN` 改成 `False`。
- 不用鏡頭也能確認 DSP 是否正確：`python tools/verify_dsp.py`（12 項檢查，圖存在 `figures/`）。

---

## 運作原理

### 整體架構

程式分成兩條各自執行的流程，透過共用的參數物件 `Params` 傳遞數值：

```
 主迴圈（約 30 fps，跟著鏡頭）                       音訊 callback（每 512 點 ≈ 11.6 ms）
 ───────────────────────────                          ─────────────────────────────────────
 鏡頭畫面 → 左右鏡像、裁切                             讀取 Params 中最新的目標值
   → MediaPipe 21 個手部關鍵點                         → 依速度讀樣本 → Pitch（串流 phase vocoder）
   → 手部特徵（掌心、掌寬、彎曲度…）                    → Saturation → Distortion → Wah-wah
   → 手勢狀態機          ── 寫入 ──►  Params  ── 讀取 ──►  → Delay → Reverb → Volume
   → 繪製介面                                          → Limiter → 喇叭／耳機（sounddevice）
```

- 手勢端只負責寫入「目標值」，音訊端在每個區塊開頭讀取。兩邊的更新速率不同，彼此不會互相卡住。
- 參數變化時，音訊端會用短斜坡或交叉淡化處理，所以手勢就算一幀一幀地跳，聲音也不會爆音。
- 濾波器、延遲線、混響尾音的狀態都會延續到下一個區塊。

### 影像端：從關鍵點到手勢（`airdj/vision/`）

**特徵**（`tracker.py`）。每隻手、每一幀計算：

| 特徵 | 計算方式 | 用途 |
|---|---|---|
| 掌心 | 手腕與四個掌指關節的平均（像素座標） | 判斷在哪一格、上下移動 |
| 掌寬 | 食指掌指關節到小指掌指關節的距離（像素） | 前後移動（越近越大）、尺度 |
| 彎曲度 `curl` | 指尖到手腕 ÷ 掌指關節到手腕，四指平均（3D world landmarks） | 判斷手攤開、握罐、握拳 |
| `gap` | 拇指尖到食指尖／中指尖的距離 ÷ 掌寬（3D） | 判斷捏合、握罐、彈指 |
| 手的角度 | 手腕→中指掌指關節、食指→小指掌指關節兩個向量的 atan2 | 旋鈕的轉角 |

形狀判斷用 MediaPipe 的 3D world landmarks，所以手轉向、和鏡頭距離改變時，比例都差不多。位置判斷則用畫面像素座標。

**手勢狀態機**（`gestures.py`）。每隻手各自有狀態：`idle`（待機）、`knob`（旋鈕）、`pinch`（捏合）。

- **旋鈕**：手是握罐姿勢（`curl` 和 `gap` 都在範圍內），而且停在同一格 4 幀 → 鎖定該格。
  - 之後累加每幀的角度變化，處理 ±180° 的跳變，再取 3 幀移動平均。
  - 扣掉 4° 死區後，轉 60° 等於該參數的全幅。
  - 轉到上下限時會重新設定基準，往回轉就會馬上有反應。
  - 姿勢消失 3 幀 → 放開，數值保留。
- **捏合**：拇指－食指 gap < 0.25 → 進入捏合；> 0.35 → 放開（遲滯，避免在門檻邊界反覆切換）。
  - 以捏合當下的掌寬和高度為基準，比較之後的變化。
  - 先出現的明顯動作決定這次調音量還是音高（`PINCH_AXIS_LOCK`）。
  - 手掌側轉時（掌寬／掌長比例突然改變）暫停調音量。
- **彈指**（只用影像）：先看到「拇指尖貼中指尖」，0.25 秒內變成「中指打到掌心、拇指離開」→ 重設掌心所在的格子。只是慢慢張開手指，時間會超過，不會觸發。
- **拍手**：兩手先分開超過 1.5 個手掌大小，0.5 秒內靠近到 1 個手掌大小以內 → 全部重設。手掌大小取掌寬和掌長的較大值，因為拍手時掌心朝側面，掌寬會縮得很小。雙手貼在一起、被偵測成同一隻手或短暫消失時，只要剩下的手在原本兩手的中點附近，也算拍手。

所有門檻都在 `airdj/config.py`。在 app 裡按 `D` 可以看到每隻手的即時數值。

### 音訊端：效果的 DSP（`airdj/audio/`）

| 效果 | 作法 | 檔案 |
|---|---|---|
| Speed 0.75–1.5× | 小數讀取指標 p，每點加 s，用線性插值讀值；s > 1 時先用 8 階 Butterworth 低通濾到 Fs/(2s) 以下，避免混疊 | `speed.py` |
| Pitch −4～+4 半音 | 自己寫的 phase vocoder：先 time-stretch 成 P = 2^(p/12) 倍長（音高不變），再重取樣回原長度（所有頻率 ×P）。預設 **realtime**：邊播邊算，可連續調整，延遲 46.7 ms。另有 **offline**：載入時預先算好整數半音的版本。演算法和兩者比較見下一節 | `realtime_pitch.py`、`pitch.py` |
| Saturation 1–4× | y = tanh(g·x)，以輸入 0.5 為基準對齊輸出位準 | `effects.py` |
| Distortion 1–8× | y = clip(g·x, ±0.45)，以同樣方式對齊位準 | `effects.py` |
| Wah-wah 350–2500 Hz | 二階 IIR 帶通（RBJ，Q = 2）。中心頻率用對數刻度，每 64 點平滑一次並更新係數，保留濾波器狀態 | `effects.py` |
| Delay 0–50 % | 11,025 點環形緩衝（250 ms），e = buf[p]、buf[p] = x + 0.35·e | `effects.py` |
| Reverb 0–60 % | 0.6 s 脈衝響應 h（12／24／38 ms 早期反射，加上指數衰減的白噪音），用 FFT overlap-add 做區塊摺積 | `effects.py` |
| Volume −24～+6 dB | g = 10^(G/20)，20 ms 線性斜坡 | `effects.py` |
| Limiter | 效果串最後一級。每個區塊算出讓峰值降到 0.9 的增益：要降時一個區塊內降完（attack），要升時以 0.15 s 慢慢回升（release）；剩下仍超過 0.9 的樣本用 tanh 軟膝壓到 1 以下。訊號沒超過 0.9 時完全不改動 | `effects.py` |

`tools/verify_dsp.py` 會逐項檢查（圖存在 `figures/`）：
- Reverb 的區塊摺積和 `scipy.signal.oaconvolve` 的誤差約 1e-15
- Delay 的回聲間隔與衰減比例
- Pitch 的頻率誤差小於 0.1 cent
- Speed 的抗混疊效果
- Wah-wah 頻帶有沒有跟著移動
- Volume 的斜坡
- Limiter：+6 dB 時沒有樣本超過 1，小訊號不被改動

### Pitch：即時（realtime）phase vocoder（`airdj/audio/realtime_pitch.py`）

**基本想法**：要把音高提高 p 半音、長度不變，可以分成兩步：

1. 用 phase vocoder 把聲音 time-stretch 成 P = 2^(p/12) 倍長，音高不變；
2. 把拉長的聲音以 P 倍速播放（重取樣），長度回到原本，所有頻率都乘上 P。

offline 版本對整首歌各做一次這兩步。realtime 版本把兩步拆成每 512 點（一個 hop，h = 512）做一次：
**每吃進 h 點，先產生 step = h·P 點「拉長但音高不變」的聲音，再把這 step 點壓回 h 點輸出。**
參數：N = 2048（Hann window），h = 512，Fs = 44.1 kHz，一個 bin 是 21.5 Hz。

每個 hop m 的步驟：

| 步驟 | 做法 |
|---|---|
| 0. 決定這個 hop 的 step | 目前的音高 p 每個 hop 往目標值走 35 %（`PITCH_GLIDE`，時間常數約 27 ms），所以手勢一幀一幀跳也不會有階梯。step = round(h·2^(p/12) + r)，r 是上一次四捨五入留下的餘數，下一次補回去，所以平均下來 step 剛好等於 h·P，小數半音也準。例：+4 半音 step = 645，−4 半音 step = 406 |
| 1. 分析（STFT） | 把 h 個新樣本推進長度 N 的緩衝區，乘 Hann window 後做 rFFT，得到每個 bin 的大小 \|X_k\| 和相位 ∠X_k。analysis hop 固定是 h |
| 2. 相位推進 | 每個 bin 在 h 點內「預期」會轉 ω_k·h = 2πkh/N。實際的相位差扣掉預期值，wrap 到 [−π, π]，得到偏差 δ_k，所以這個 bin 真正的頻率是 ω_k + δ_k/h。合成時這一幀要放在上一幀之後 step 點，相位就要推進 φ_k[m] = φ_k[m−1] + (ω_k·h + δ_k)·step/h。這樣每個正弦波在相鄰兩幀的接縫上相位連續，疊起來才不會互相抵消（`tools/plot_pitch_figures.py` 有畫出不推進相位時的結果） |
| 3. 合成（overlap-add） | irFFT(\|X_k\|·e^{jφ_k}) 再乘一次 Hann window，疊加到輸出緩衝區，同時累加 window²，輸出前除以它（weighted overlap-add，任何 step 都能正規化）。每個 hop 取出最前面 step 點，緩衝區往前移 step 點 |
| 4. 重取樣 step → h | 在 n·step/h（n = 0…h−1）的位置讀值，用 24 tap 的 windowed sinc 內插。step > h（升調）時 sinc 的截止頻率降到 h/step，先濾掉會混疊的高頻。內插中心延後 12 點，讓所有 tap 都只用到過去的樣本。step 點變 h 點，頻率就乘上 step/h = P。step = h 時這一步只是延遲 |
| 5. 回到 0 半音 | 調過音高後，每個 bin 的合成相位和分析相位之間會留下各自不同的偏移。回到 0 半音時，這些偏移不會消失，效果像一個每個 bin 相位都亂掉的 all-pass，鼓聲等瞬態會糊掉約 10 ms。所以音高穩定停在 0 時：輸出用 4 個 hop 淡回延遲相同的原訊號，同時把合成相位重設成分析相位（re-lock）。再過 N/h = 4 個 hop，overlap-add 緩衝區裡就只剩重設後的幀，vocoder 輸出和原訊號逐點相同（差異 −300 dB）。之後再動音高，就直接從 vocoder 開始，不用再淡入。捏合調音高時 0 附近有 ±0.15 半音的吸附區（`PITCH_ZERO_DETENT`），讓手放回原位時一定會觸發 re-lock |
| 6. 跳轉／開始播放 | 先把播放位置前面 N + h 點送進去「暖機」，所以跳轉後不會有 47 ms 的靜音 |

- **延遲**：分析幀 N = 2048 點 + sinc 的 12 點 − 1 = 2059 點 = **46.7 ms**（`tools/verify_realtime_pitch.py` 實測）。0 半音時原訊號也延遲同樣的量，所以切換時不會跳。
- **運算量**：每個 512 點區塊 p95 0.31 ms、最多 0.64 ms，預算是 11.6 ms（這台 Mac 實測）。
- **準確度**：440 Hz 正弦波，−4 半音 349.24 Hz（理論 349.23），+0.5 半音 452.87 Hz（理論 452.89），+4 半音 554.48 Hz（理論 554.37）；從 −4 連續滑到 +4 時頻率一路單調上升。

### Pitch：realtime vs. 預先計算（offline）

兩種模式用同一個 phase vocoder 原理、同樣的 N、h 和 window。執行中按 `P` 可以切換（一個區塊的交叉淡化），方便現場 A/B 比較。

最大的差別在「哪一邊的 hop 是固定的」：
- **offline**：synthesis hop 固定是 h。analysis 位置每次前進 h/P，會落在兩幀之間，所以 \|X\| 要在相鄰兩幀之間線性內插。因為整首歌都已經在記憶體裡，可以用前後的幀（non-causal）。
- **realtime**：analysis hop 固定是 h，只用已經收到的樣本（causal）。改成讓 synthesis hop（step）跟著音高變，所以 P 每個 hop 都可以不同，不用內插大小。

| | realtime（預設） | offline（`--pitch offline` 或按 `P`） |
|---|---|---|
| 什麼時候算 | 播放時，在 audio callback 裡每 512 點算一次 | 載入時，用 2 個背景 process 算出 −4…+4 共 8 個版本，存進 `.cache/` |
| 音高解析度 | 連續（小數半音），0 附近 ±0.15 半音吸附 | 只有整數半音，用 0.62 半音的遲滯避免在兩個半音之間來回跳 |
| 改變音高時 | 每個 hop 滑過去（τ ≈ 27 ms），中間的音高都聽得到 | 在兩個版本之間交叉淡化一個區塊（11.6 ms），是跳過去的 |
| 延遲 | 整條訊號晚 46.7 ms（約 1.4 個鏡頭幀） | 0（只是讀陣列） |
| 載入後要等多久 | 0，任何音檔馬上能調 | 30 秒的音檔約 3 秒，時間和歌長成正比；還沒算好的版本不能用。同一首歌下次直接讀快取 |
| 記憶體 | 幾個長度 2048 的緩衝區 | 8 份完整音檔（float32）：每秒音檔約 1.4 MB，4 分鐘的歌約 340 MB，磁碟快取也一樣大 |
| 播放時 CPU | 每區塊 p95 0.31 ms | 幾乎 0 |
| 重取樣 | 24 tap windowed sinc，比例每個 hop 可以不同 | `resample_poly`（polyphase FIR，比例近似成分母 ≤ 200 的分數），整首一次做完，濾波器較長 |
| 0 半音 | 淡回原訊號並 re-lock 相位，和（延遲後的）原訊號逐點相同 | 直接用原始陣列 |
| 適合 | 現場展示、連續的手勢、換歌馬上能用 | 想要零延遲，或需要和 realtime 對照時 |

我們選 realtime 當預設：47 ms 延遲和一個鏡頭幀（33 ms）差不多，手勢本身的偵測和平滑延遲更大，聽起來不明顯；換來的是音高可以連續滑動、換歌不用等、記憶體不會隨歌長增加。

---

## 專案結構

```
main.py                     進入點
requirements.txt
GUIDE.md                    使用指南（手勢、操作、調門檻、展示流程、疑難排解）
CODE_GUIDE.md               程式導覽（每個檔案做什麼、改功能要動哪裡）
proposal.pdf                專題提案
airdj/
  config.py                 ★ 所有門檻、範圍、效果參數都在這裡
  params.py                 手勢端與音訊端共用的參數狀態
  app.py                    主迴圈、鏡頭選擇、鍵盤滑鼠、錄音
  ui.py                     介面繪製（依 proposal 圖 2）
  vision/tracker.py         MediaPipe 包裝與手部特徵
  vision/gestures.py        手勢狀態機
  audio/engine.py           即時音訊引擎（sounddevice）、效果串接、錄音
  audio/effects.py          Reverb / Delay / Saturation / Distortion / Wah / Volume
  audio/speed.py            變速讀取與抗混疊
  audio/realtime_pitch.py   串流 phase vocoder（realtime 模式）
  audio/pitch.py            Phase vocoder 與音高版本的背景計算（offline 模式）
tools/
  verify_dsp.py             DSP 驗證與報告用圖
  verify_realtime_pitch.py  realtime 音高的頻率、0 半音還原、延遲、切換模式檢查
  analyze_recording.py      錄音前後的波形與時頻圖、手勢平滑（抖動）分析
  make_demo_wav.py          產生測試用的 32 秒 loop（assets/demo_loop.wav）
  make_listening_demos.py   試聽檔：Speed 抗混疊前後、音高倍率 vs 頻移（figures/audio/）
  plot_reverb_ir.py         Reverb 脈衝響應的時域／頻域圖與試聽檔
  plot_slide_figures.py     簡報用的各效果時域／頻域圖（figures/slides/）
  plot_pitch_figures.py     簡報用的 realtime pitch 分步驟圖（切幀、FFT、相位推進、overlap-add、重取樣）
assets/demo_loop.wav
```

不會進 git 的檔案（見 `.gitignore`）：`.venv/`、`.cache/`、`recordings/`、`figures/`、`models/*.task`。這些都可以重新產生。

---

## 給組員的開發說明

- **調門檻**：只改 `airdj/config.py`。改之前先在 app 裡按 `D` 看實際數值。改了哪些、為什麼，請寫在 commit 訊息裡，之後寫報告比較好整理。
- **改了 DSP**：改完先跑 `python tools/verify_dsp.py`，確認 12 項都 PASS。改了 realtime pitch 再跑 `python tools/verify_realtime_pitch.py`（頻率、0 半音還原、延遲、切換模式、每區塊耗時）。
- **新增效果**：
  1. 在 `effects.py` 寫一個有 `process(x, ...)` 的類別（自己保存狀態，x 是一個區塊）。
  2. 在 `engine.py` 的 `render_block` 把它接進效果串。
  3. 在 `config.EFFECTS` 加一行。如果要放進格子，也要調整 `GRID_ROWS`／`GRID_COLS`。
- **報告素材**：app 裡按 `Record`（或 `C`）錄音，再用 `python tools/analyze_recording.py` 產生處理前後的比較圖。
- **音訊 callback 裡不要做慢的事**（讀檔、print、大量配置記憶體），否則會爆音。慢的工作放到背景執行緒或背景 process。

## 待辦

- [ ] 用真人、真鏡頭校正手勢門檻（握罐、捏合、彈指），特別是「手放鬆時會不會被誤判成握罐」
- [ ] 測試彈指在 30 fps 下的偵測率，以及敲桌、揮手會不會誤觸
- [ ] 比較不同 `SMOOTH_N` 的參數抖動和反應延遲（proposal 第 2 節）
- [ ] 準備展示用音檔，錄下原音和效果後的片段
