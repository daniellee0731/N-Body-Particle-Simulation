# GPU 整合與測試

本分支以 main `f227e000d2939f6d943de4bd5ce3d810fac38a6b` 為底，保留 CPU、milky_way 與新版 viewer。GPU 數學核心沿用已在 A100 完成 v2 複測的版本。資料夾與介面整合後的分支仍需要下列驗證，不能把舊 v2 數據當成這個新 binary 已重新測量。

## 放在哪裡

| 內容 | 路徑 |
|---|---|
| GPU 核心 | `src/solvers/cuda/GpuKernels.cu` |
| 正式 Solver 適配、GPU 狀態常駐與同步 | `src/solvers/cuda/IntegratedCudaSolver.cpp` |
| GPU 引擎介面 | `include/nbody/detail/GpuKernels.h` |
| 計時停止條件 | `include/nbody/GpuBenchmarkProtocol.h` |
| 複測與錄影檢查程式入口 | `src/apps/gpu_recheck.cpp`、`recording_inspect.cpp` |
| 複測設定 | `experiments/configs/gpu_recheck_focus.json` |
| 三幀錄影設定 | `experiments/configs/gpu_smoke.json` |
| Slurm/Python 工作流程 | `scripts/tacc_gpu_recheck.sbatch`、`*_gpu_recheck.py`、`gpu_recheck_*.py` |
| 已測資料與圖表 | `experiments/results/gpu/` |

原本的 `CudaSolver.cu` 保留參考，CMake 改為編譯共用引擎與新 adapter，避免重複實作同一個 factory。未新增根目錄的 tools/configs/slurm。

## GPU 選項

`cuda-naive`、`cuda-tiled`、`cuda-packed-naive`、`cuda-packed-tiled`、`cuda-fused`、`cuda-bh`。

GPU 使用 semi-implicit Euler。原本場景 config 多數為 leapfrog；手動使用 GPU 時明確加 `--integrator semi-implicit-euler`。BH 使用 `--theta 0.5` 等設定。Block 可以選 64/128/256/512。

位置、速度與質量保留在 GPU；呼叫 `Simulation.particles()` 才下載。Viewer 與 writer 都沿用這個邊界。`.nbody` 保持 v4 固定格式；長 backend 名稱用短標籤保存，reader 還原名稱，`.run.json` 另外保存完整 backend/theta/block。這不是 CUDA/OpenGL 零拷貝。

## 1. 本機先測 CPU 與不需要 GPU 的程式

Windows 建議在 Visual Studio 的 Developer PowerShell 中執行。需有 C++ 編譯器、CMake；Python 工作流程測試只用標準函式庫。

```bash
cmake -S . -B build/cpu -DNBODY_ENABLE_CUDA=OFF -DNBODY_ENABLE_OPENGL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu --config Release --parallel 4
ctest --test-dir build/cpu -C Release --output-on-failure
python -m unittest discover -s tests -p test_gpu_recheck_workflow.py -v
```

預期 CTest 4 項通過；Python 工作流程測試 14 項通過。這一步不驗證 GPU 運算。

## 2. LS6：先只驗證整合，不跑效能 sweep

從 GitHub 取得這個分支，放在新資料夾，避免覆蓋既有 multi_final：

```bash
cd "$WORK"
git clone --branch gpu/integrated-a100-results https://github.com/daniellee0731/N-Body-Particle-Simulation.git nbody-gpu-integrated
cd nbody-gpu-integrated
module load gcc/13.2.0 cuda/12.8 cmake/4.1.1 python/3.12.11
gpu_check_run="$WORK/nbody-integrated-check-$(date +%Y%m%d-%H%M%S)"
python3 scripts/submit_gpu_recheck.py --account TRA25006 --out "$gpu_check_run" --check-only --submit
```

若 LS6 無法登入私人 GitHub，可從本機上傳整合分支的 source tar.gz，解壓成新的資料夾後執行最後四行。套件不需要 .git 才能提交；每個 run 都會保存 source snapshot 與檔案 hash。

`--check-only` 只提交一個 GPU build 工作，上限一小時。實際多久依排隊、編譯與節點狀況而定。它會：

1. 以 Release、sm_80、CUDA12.8 編譯，GPU compiler 缺少時明確失敗。
2. 跑團隊 CPU 科學／Solver 測試、計時協定與 metadata 回歸測試。
3. 跑 GPU force/step/reset 對獨立 FP64 reference、參數改變和資料同步驗證。
4. 用六個正式 GPU backend 產生三幀錄影，再由同一 reader 檢查。
5. 補一個 milky_way + GPU BH 的小型錄影測試。
6. 跑 Python 工作流程測試。

GPU 不存在是失敗，不是成功 skip。不在 login node 直接執行 GPU 程式；不用另開 idev，不用安裝 NumPy，也不使用 MPI/ibrun。

查看：

```bash
squeue -u "$USER"
python3 scripts/check_gpu_recheck.py --run "$gpu_check_run"
cat "$gpu_check_run/build_status.json"
```

成功條件：build Slurm job `COMPLETED`、`ExitCode 0:0`，且 `build_status.json` 的 `complete` 為 `true`。Check-only 沒有 benchmark CSV 或 `analysis/STATUS.json`，這是正常的。

失敗時保存並查看 `configure.log`、`build.log`、`validation.log`、`workflow_tests.log`、`smoke/*.log` 與 `slurm/*.err`。不要略過驗證或刪除舊 run 來假裝成功。

## 3. 需要重新測效能時，另提交完整 sweep

測整合功能不需要先跑這一項。舊 v2 結果已在 repo 保存。

```bash
gpu_full_run="$WORK/nbody-integrated-full-$(date +%Y%m%d-%H%M%S)"
python3 scripts/submit_gpu_recheck.py --account TRA25006 --out "$gpu_full_run" --submit
python3 scripts/check_gpu_recheck.py --run "$gpu_full_run"
```

會依序排 build -> 3 個獨立 allocation（一次一個）-> collect。預計 5,790 筆 timing 與 51 組 sampled accuracy。成功需所有工作 `COMPLETED 0:0`，以及 `analysis/STATUS.json complete=true`。

計時固定每 batch reset、2 步不計時、4 步計時；sample 實際累計至少 1,000 ms。包含同步 physics 和 BH 每步重建樹，不含 allocation、upload/reset、暖機、readback、錄影、rendering。三次 allocation 可能使用同一張卡；GPU UUID 會記錄。不能把 30 rounds 當成 30 次獨立硬體實驗。

## 4. 測試畫面／錄影

Check-only 成功後，`$gpu_check_run/smoke/` 有六個 GPU 錄影與 milky_way 小錄影。下載 `.nbody` 與對應 `.run.json` 到有 viewer 的電腦播放：

```bash
nbody_viewer --playback cuda-packed-tiled.nbody
```

小型 smoke 只有三幀，重點是資料流正確，不是展示動畫品質。

有 CUDA 與 OpenGL/GLFW/GLEW 的電腦可編譯 viewer，再手動測即時模擬：

```bash
nbody_viewer --backend cuda-packed-tiled --block-size 128 --scenario plummer --particles 8192 --integrator semi-implicit-euler
nbody_viewer --backend cuda-bh --theta 0.5 --block-size 256 --scenario milky_way --particles 8192 --integrator semi-implicit-euler
```

Windows 的執行檔可能位於 `build/Release/`，需使用實際路徑。TACC check-only 預設關閉 OpenGL，不需要螢幕；實際視窗操作仍需在有圖形環境的電腦確認。

## 5. 重現已保存 v2 圖表（選用，CPU only）

```bash
python -m pip install -r scripts/requirements_gpu_analysis.txt
python scripts/analyze_a100_v2.py --output build/gpu-analysis
```

此工具只用於已保存的 5,790-sample v2 資料集，不是任意 sweep 的通用分析器。原始 CSV 不改寫，新分析輸出在被 Git 忽略的 build/。遠端提交／收集不依賴這些繪圖套件。

TACC 操作依據：[Lonestar6 User Guide](https://docs.tacc.utexas.edu/hpc/lonestar6/)。
