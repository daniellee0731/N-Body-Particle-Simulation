# A100 v2 複測結果與粒子清單

分析日期：2026-11-28。來源：`C:\Users\Zhang\Downloads\analysis`。本次只分析既有 CSV，沒有跑 GPU、沒有上傳 GitHub，也沒有改原始下載檔。

## 先回答：GPU 跑過哪些粒子數？

這份 v2：共 9 種不同 N、17 組 scene/N，每組跑三個 allocations、各設定10輪，共5,790筆 timing；另有51組初始BH誤差。

|場景|粒子數 N|組數|
|---|---|---|
|plummer|8,192, 32,768, 49,152, 57,344, 65,536, 73,728, 131,072, 262,144, 1,048,576|9|
|disk|32,768, 65,536, 262,144, 1,048,576|4|
|collapse|32,768, 65,536, 262,144, 1,048,576|4|

先前第一輪大 sweep：21種 N，從1,024到1,048,576；清單為 1,024、1,536、2,048、3,072、4,096、6,144、8,192、12,288、16,384、24,576、32,768、49,152、65,536、98,304、131,072、196,608、262,144、393,216、524,288、786,432、1,048,576。v2 新加57,344、73,728細看交叉點。兩份資料不合併成同一統計母體。

## 量了哪些版本？

每組固定B256量 original naive/tiled、packed naive/tiled、branchless、fused，BH θ=.375/.5/.75。
Plummer 另有事先選定的 block 候選。Register blocking、shuffle、SoA 是上次探索的版本，本次沒有重新測。

## 完整性與硬體

51/51工作完成，5790筆timing、579組session-setting medians、51筆accuracy。實際最短timed sample=1000.046933ms，全部達1000ms。
已重新核對raw平均分母、fixed K=4、各設定10輪、所有原始中位數、1392筆paired中位數與464筆跨session摘要。檢查數見AUDIT.json。

|Session|Host|GPU UUID（縮寫）|
|---|---|---|
|0|v330-004.ls6.tacc.utexas.edu|GPU-821a694c-0384-f1…|
|1|v330-004.ls6.tacc.utexas.edu|GPU-821a694c-0384-f1…|
|2|v330-003.ls6.tacc.utexas.edu|GPU-ba4ff72f-5f71-7d…|

**三次allocation實際用了2張A100**：session0/1同一張，session2另一張；全為A100-PCIE-40GB、driver570.195.03。不能寫成三張不同GPU或30次獨立硬體實驗。跨session圖帶是min/max，不是95%CI。
目前下載只有analysis資料，沒有遠端凍結source/config、build_status、binary或telemetry；因此這次能重算CSV統計與核對準備設定，不能獨立重驗遠端binary/source hash或判斷clock/power變化。

## Exact：結論大致重現，最佳版本隨N改變

|Plummer N|調過 block 的 naive|最快觀察 exact|時間 ms/步|對調過 block naive 的加速|
|---|---|---|---|---|
|8,192|orig-naive:64:0|packed-tiled:128:0|0.623|1.631x|
|32,768|orig-naive:128:0|packed-naive:128:0|2.994|1.334x|
|49,152|orig-naive:64:0|packed-tiled:512:0|5.416|1.107x|
|57,344|orig-naive:128:0|packed-tiled:128:0|8.581|1.119x|
|65,536|orig-naive:128:0|packed-tiled:128:0|9.783|1.126x|
|73,728|orig-naive:128:0|packed-tiled:256:0|12.449|1.195x|
|131,072|orig-naive:128:0|packed-tiled:256:0|35.496|1.126x|
|262,144|orig-naive:512:0|packed-tiled:128:0|133.158|1.102x|
|1,048,576|orig-naive:512:0|fused:512:0|2,015.018|1.074x|

時間是先每個session取10輪median，再取3個session median的median。加速比是每輪baseline/candidate，再每session取median，最後取3個session的median；兩者不一定剛好等於表上兩個時間相除。
上述最快版本是看完新資料後的描述性勝者，不是獨立預先選定的單一勝者。公平基準用同樣調block的naive。固定B256的比較在圖01；逐策略的匹配比較在圖02。
原始tiling在小N有益，在1M反而較慢。Packed設計與packed-tiled較穩定；移除self branch不保證更快；fusion要和相同block的branchless比較，不能把整組packed+branchless+fusion的收益都說成fusion單項功勞。所有exact仍是O(N²)。

## BH：大N有效，必須同時交代誤差

一百萬粒子：

|場景|θ|時間 ms/步|預先 direct|paired 加速|三次範圍|初始 NRMS|p95|
|---|---|---|---|---|---|---|---|
|plummer|0.375|1,012.588|fused:512:0|1.99x|1.99–2.01x|0.175%|0.483%|
|plummer|0.5|463.600|fused:512:0|4.36x|4.35–4.38x|0.320%|0.769%|
|plummer|0.75|133.714|fused:512:0|15.11x|15.01–15.23x|0.784%|1.725%|
|disk|0.375|162.790|fused:256:0|12.57x|12.57–12.71x|0.557%|1.086%|
|disk|0.5|84.075|fused:256:0|24.31x|24.27–24.58x|1.050%|1.925%|
|disk|0.75|27.986|fused:256:0|73.09x|72.71–73.93x|2.659%|4.799%|
|collapse|0.375|1,038.086|fused:256:0|1.97x|1.96–1.99x|0.175%|0.474%|
|collapse|0.5|488.832|fused:256:0|4.18x|4.17–4.21x|0.329%|0.794%|
|collapse|0.75|141.437|fused:256:0|14.41x|14.41–14.51x|0.919%|1.718%|

這次BH/direct在同一scene/N/round/allocation，比上次跨unit的描述性ratio更公平。Plummer參考事先指定的舊production候選；disk/collapse參考事先指定fused B256，不聲稱它是所有可能direct的最佳。所有BH都B256，包含每步重建樹。
Disk在1M、θ=.5的NRMS約1.05%，不能沿用Plummer約.32%的精度宣稱。選θ時先定義NRMS/p95需求；θ不是全場景通用的誤差保證。

## 交叉點是否更清楚？

|場景|θ|前一個 N|三次都較快的首個已測 N|
|---|---|---|---|
|plummer|0.375|262144|1048576|
|plummer|0.5|49152|57344|
|plummer|0.75|8192|32768|
|disk|0.375|無更小已測點|32768|
|disk|0.5|無更小已測點|32768|
|disk|0.75|無更小已測點|32768|
|collapse|0.375|262144|1048576|
|collapse|0.5|32768|65536|
|collapse|0.75|無更小已測點|32768|

Plummer θ=.5：49,152對預先基準仍慢；新增57,344在三次都快，median加速1.142x，session範圍1.141–1.167x。這比上次只看到65,536略快更有資訊。
仍只能說測到的由慢轉快區間是49,152→57,344，不能聲稱有精確且唯一的門檻。曲線不完全單調、block基準也會隨N變動；圖04分別標出預先基準與固定B256的比較。

## 計時和誤差到底代表什麼？

每batch reset同一初始狀態，2步不計時、固定4步計時；實際timed spans至少累積1秒。Wall包含CPU派送、events、同步physics；BH含build/force/integration。不含allocation、upload/reset、warmup、readback、recording、rendering，不能當作FPS或完整應用的端到端加速。
Fused force_ms包含integration；integration_ms只是殘餘event span。此版本沒有新的profiling；不要把舊NCU counter當成這次又重測過。
BH誤差在initial snapshot抽256個targets，各自對N個sources做獨立CPU FP64。NRMS=sqrt(sum|error|²/sum|reference|²)，乘100為百分比；p95為抽樣個別相對誤差的第95百分位。不是所有粒子的上限，也不是第3–6步或長軌跡的同步誤差保證。沒有新的長期energy/angular-momentum檢查。
資料沒有CPU performance baseline，這些speedup不能說成GPU對CPU。也不能直接將舊3050Ti資料除以這次A100時間來證明硬體加速。

## 建議報告怎麼講

“The integrated CUDA implementation completed three allocations on two physical A100 GPUs. We measured 17 scene–particle-count combinations and collected 5,790 timing samples. Every sample accumulated at least one second of actual timed physics updates. Exact optimizations provided size-dependent gains. Barnes–Hut provided larger gains at large N, with scene-dependent approximation error. Matched comparisons and the added counts near the crossover confirmed that no optimization is universally best.”

## 檔案

START_HERE.html可用瀏覽器直接開；figures含6張PNG與SVG；tables含hardware、exact、BH、策略比較與交叉點。AUDIT.json記下輸入hash、檢查結果與分析限制。analyze_a100_v2.py為重現程式（Python/NumPy/Matplotlib；不呼叫CUDA）。原始CSV留在Downloads/analysis。

## 逐張圖

### 固定 block 的 exact 比較

![固定 block 的 exact 比較](figures/01_exact_B256.png)

所有方法固定 B256，較能避免 block 差異混入。時間越低越好；加速比 >1 才較快。陰影是三次 session 的範圍，不是跨 session 的 95% 信賴區間。

### 單項與疊加策略怎麼比較

![單項與疊加策略怎麼比較](figures/02_strategy_ablation.png)

Original tiling：orig-naive→orig-tiled；packed：orig-naive→packed-naive；packed 後 tiling：packed-naive→packed-tiled；branch removal：packed-naive→branchless；fusion：branchless→fused。Packed 是資料布局與 restrict 的組合，仍不能拆成各自的因果收益。

### BH 配對加速與交叉點

![BH 配對加速與交叉點](figures/03_bh_speedup.png)

Plummer 的 direct 基準事先從舊 A100 production 候選結果指定；disk/collapse 固定 fused B256，不稱為所有 direct 方法中的最佳。每組配對在同一 session/round，三次結果分開計算。

### 交叉點附近的細看

![交叉點附近的細看](figures/04_crossover_detail.png)

θ=.5 在 49,152 對預先基準仍較慢，在 57,344 三次都較快。這是離散觀察，不能聲稱精確或唯一的門檻；曲線也不完全單調。右圖固定 packed-tiled B256，和左圖的預先指定 block 基準不同，刻意標明以免混淆。

### BH 初始力誤差

![BH 初始力誤差](figures/05_bh_accuracy.png)

抽出 256 個 targets，每個都對全部 N 個來源做 CPU FP64 reference。NRMS 是向量整體 RMS 誤差比例；p95 是粒子個別相對誤差的第95百分位。不是每一顆粒子的上限，也不是長期 trajectory 誤差。

### 一百萬粒子的速度與精度取捨

![一百萬粒子的速度與精度取捨](figures/06_bh_speed_accuracy.png)

向左誤差更小，向上更快。同一 θ 在不同場景的時間與誤差差很多；不能以 Plummer 的 0.32% 誤差保證 disk 同樣精確。圖中用的是每場景各自的預先 direct 基準。

