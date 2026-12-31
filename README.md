# `wddm-cuda-probe`

A zero-dependency, native Windows 10/11 x64 diagnostic CLI (`~311 KB`) that exposes the hidden **WDDM kernel version & VRAM budget**, **exact per-process Dedicated + Shared VRAM & external spillover detection**, **HAGS async stream overlap**, **L2-only (`.cg`) / Cold-DRAM (`.cs`) / Pinned + Pageable + Bidirectional PCIe rooflines**, **live `--watch` spillover monitoring**, **empirical PCIe spillover cliff detection**, and a **native `< 3 ms` `--gguf` Zero-Spill Planner**.

Built specifically for local LLM users and engine maintainers (`llama.cpp`, `ik_llama.cpp`, `ninfer-all`, `PolyStrata`, `vLLM`, `Ollama`, `LM Studio`, `KoboldCpp`, `ExLlama`).

---

## Why `wddm-cuda-probe` Exists on Windows WDDM

1. **The Free-VRAM Illusion & Silent `27×–30×` Spillover Cliff:** `nvidia-smi` reports raw physical GPU memory via NVML rather than the per-process **WDDM Local Video Memory Budget** enforced by `dxgmms2.sys` (`IDXGIAdapter3::QueryVideoMemoryInfo`). When an LLM allocates past the WDDM budget, Windows silently demotes pages into system RAM over PCIe without returning `CUDA_ERROR_OUT_OF_MEMORY` — collapsing read bandwidth from `345 GB/s` (GDDR6) straight down to `12.4 GB/s` (PCIe Gen3 x16).
2. **`N/A` Per-Process VRAM & Hidden External Spillover:** `nvidia-smi` prints `[N/A]` for WDDM graphics processes and cannot tell you when another running process is already spilling into Shared RAM. `wddm-cuda-probe` queries Windows' inbox **PDH `\GPU Process Memory(*)` (`Dedicated Usage` + `Shared Usage`)** matched by exact 8-byte `AdapterLuid` — showing real MiB per process, flagging `[SPILLING OVER PCIe!]` live, and working without admin rights even in **DXGI-Only Mode** on AMD/Intel GPUs.
3. **Native `< 3 ms` `--gguf` Zero-Spill Planner:** Unlike static model-fit calculators, `--gguf <file|folder>` parses real GGUF v2/v3 tensor headers (Dense GQA, MoE, Hybrid Recurrent/DeltaNet `qwen35`, DeepSeek MLA, SWA, multi-shard splits, and Ollama `sha256-*` blobs) and intersects them with **your live `dxgmms2.sys` WDDM budget & measured silicon bandwidth** to emit exact `Max Safe Context`, `FP16 vs Q8_0 KV` matrices, `-ngl` / `-ot ".ffn_.*_exps.=CPU"` commands, and `tok/s` estimates.
4. **Zero-Toolkit Diagnostics:** `wddm-cuda-probe.exe` never links `cuda.lib` or `cudart.lib`. It loads `nvcuda.dll` (and optional `nvml.dll`) dynamically from `System32`, runs handwritten **PTX `.version 7.0` / `.target sm_50`** kernels (JIT-compiled across Maxwell through Blackwell, `sm_50..sm_120`), and falls back gracefully to **DXGI-Only Mode** when no NVIDIA driver is present.

---

## Key Engineering Highlights

- **Zero CUDA Toolkit & Zero External Dependencies:** Compiles in `< 5s` with bare MSVC/CMake (`/MD /O2 /EHsc /W4 /WX /utf-8 /permissive- /guard:cf /Brepro`). Links only inbox Win32 libraries (`dxgi.dll`, `advapi32.dll`, `pdh.dll`, `shell32.dll`). No `FetchContent`, no submodules, no `nvcc`.
- **Exact 8-Byte `AdapterLuid` Pairing + Kernel WDDM & Optimus Role:** Matches `IDXGIAdapter3` (`DXGI_ADAPTER_DESC1::AdapterLuid`) to `cuDeviceGetLuid` via 8-byte `std::memcmp`, queries exact kernel WDDM version (`WDDM 2.0..3.3`) via `D3DKMTQueryAdapterInfo` (`gdi32.dll`), and identifies `High-Performance dGPU` vs `Power-Saving iGPU` via `IDXGIFactory6::EnumAdapterByGpuPreference`.
- **Active-Load (`P0`) PCIe Verification:** Re-queries PCIe link generation/width *after* active GPU transfers so idle ASPM (`Gen1`/`Gen2`) never triggers false alarms while genuine `P0` Gen/Width degradation is caught immediately.
- **WDDM TDR Safe (`<= 25 ms` per launch) & Full UTF-16 Unicode CLI:** Pilot-calibrates every GPU kernel launch, uses `SetConsoleCtrlHandler` + C++20 RAII wrappers, and parses `GetCommandLineW` / `CommandLineToArgvW` for lossless Greek/CJK/Unicode file paths.
- **Host CPU Compatibility (`AVX1`-safe) & Defender/OpSec Hygiene:** Deliberately omits `/arch:AVX2` / `/arch:AVX512` (safe on Ivy Bridge-E / Xeon E5 v2), never uses UPX, embeds `VS_VERSION_INFO` + UTF-8 manifest, strips process & model paths to basenames (`--redact-procs`), and runs automated `test_binary_hygiene` + `test_gguf_planner` (including 8 adversarial fuzz fixtures) + `MpCmdRun.exe` Defender scanning in CI.

---

## Sample Live Output (RTX 3060 12GB, Windows 11 25H2, Driver `610.88`, `--redact-procs`)

### Default Diagnostic + `--gguf qwen3-14b-Q4_K_M.gguf --ctx 8192`

```text
wddm-cuda-probe v1.0.0  (Windows WDDM / DXGI / Dynamic CUDA Diagnostic)
==============================================================================
[1] OS, WDDM, HAGS & TDR Environment
  OS Build        : Windows 11 25H2 (Build 26200.10251)
  HAGS State      : OS Default (Enabled on Win11 22H2+ / WDDM 3.x)
  TDR Config      : TdrDelay=2s (default), TdrDdiDelay=5s (default)
  Host RAM        : 20.1 / 31.9 GiB free  (Commit free: 24.3 GiB)
  Driver Mode     : Dynamic nvcuda.dll + nvml.dll | Driver 610.88 (CUDA API 13.3)

------------------------------------------------------------------------------
Adapter [DXGI #0]: NVIDIA GeForce RTX 3060  [WDDM 3.2 | High-Performance dGPU]
  AdapterLuid     : 0x000000000000e13c <-> CUDA Device 0 (sm_86) [8-byte LUID matched]
  Features        : VMM=YES | PTX v7.0/sm_50 JIT=OK
  PCIe / BAR1     : 0000:01:00.0 | Gen3 (idle Gen2 -> active Gen3, max Gen3) x16 (max x16) | BAR1=256 MiB (0.25 GiB) (ReBAR=OFF)
  Live Telemetry  : P2 | 57 C | 35.2 W | GPU=8%

[2] WDDM VRAM Budget vs nvidia-smi Free Illusion
  Physical Dedicated : 12110 MiB (11.83 GiB)
  Shared System RAM  : 16353 MiB (15.97 GiB)
  DXGI Local Budget  : 11342 MiB (11.08 GiB)  (OS/WDDM reserve: 945 MiB (0.92 GiB))
  DXGI Local Usage   : 92 MiB (0.09 GiB) (this process)
  DXGI NON_LOCAL Use : 74 MiB (0.07 GiB) [clean — CUDA ctx baseline]
  NVML Memory        : used 1216 MiB (1.19 GiB) | free 10894 MiB (10.64 GiB) | rsvd 178 MiB (0.17 GiB)
  cuMemGetInfo Free  : 11250 MiB (10.99 GiB) (external used: 945 MiB (0.92 GiB))
  Instant Safe Ceiling: 10994 MiB (10.74 GiB)  (right now, incl. 256 MiB DWM margin)
  Max Foreground Ceil : 11086 MiB (10.83 GiB)  (if background apps are closed / evicted)
  CUDA/SMI Over-Report: 256 MiB (0.25 GiB)  (allocations in this red zone risk silent WDDM spillover)
  Active GPU Procs   : 21 total (showing top 8, PDH Dedicated + Shared, basenames only)
    - System / Protected PID     pid=1716   graphics+compute  545.4 MiB ded |   4.2 MiB shr
    - proc_10                    pid=11052  graphics+compute  444.6 MiB ded |  13.3 MiB shr
    - proc_15                    pid=15600  graphics+compute  115.1 MiB ded |   4.7 MiB shr
    - proc_4                     pid=8548   graphics+compute   75.6 MiB ded |   1.9 MiB shr
    - proc_12                    pid=12552  graphics+compute   26.1 MiB ded |   0.3 MiB shr
    - proc_2                     pid=6688   graphics+compute   25.2 MiB ded |   0.4 MiB shr
    - System / Protected PID     pid=1140   wddm               20.8 MiB ded |   0.0 MiB shr
    - proc_9                     pid=10080  graphics+compute   14.0 MiB ded |   0.3 MiB shr

[3] HAGS Async Copy vs Compute Stream Overlap
  Timings (16 MiB x 10) : T_compute=15.43 ms | T_copy=13.75 ms | T_both=15.57 ms
  Overlap Ratio         : 0.99  -> CONCURRENT (Healthy Async DMA + Compute)

[4] L2, Cold-DRAM Roofline & Pinned PCIe Bandwidth
  GPU Memory Specs      : L2=2.25 MiB | Bus=192-bit | MemClk=7501 MHz | SMs=28 | DMA=1 | Peak=360.0 GB/s
  Pinned PCIe (32 MiB)  : HtoD=12.14 GB/s | DtoH=13.10 GB/s | Bidir=12.55 GB/s
  Pageable Host (16 MiB): HtoD=5.38 GB/s
  Host System RAM (MT)  : 29.1 GB/s  (64 MiB, 12 threads)
  L2-Resident (.cg)     : 883.5 GB/s  (1.69 MiB, 3.77 ms)
  Cold-DRAM (.cs)       : 312.5 GB/s  (86.8% of 360.0 GB/s peak, 64 MiB, 15.25 ms)

[6] Actionable Local LLM Prescriptions
  Theoretical 1-tok/s Decode Ceiling (dense weights, DRAM vs spilled PCIe):
    -  4 GiB model : FITS | in-VRAM ~72.8 tok/s | if spilled ~2.8 tok/s
    -  8 GiB model : FITS | in-VRAM ~36.4 tok/s | if spilled ~1.4 tok/s
    - 10 GiB model : FITS | in-VRAM ~29.1 tok/s | if spilled ~1.1 tok/s
  * Target VRAM cap <= 10994 MiB (ratio 0.89) for llama.cpp/ik_llama.cpp (--fit / -ngl), vLLM (--gpu-memory-utilization 0.89), ninfer-all, PolyStrata, or Ollama/LM Studio.
  * Closing the top 3 non-system GPU apps would reclaim ~635 MiB (0.62 GiB) of dedicated VRAM.

------------------------------------------------------------------------------
[7] GGUF Zero-Spill Execution Plan (--gguf)
  Model File        : qwen3-14b-Q4_K_M.gguf
  Architecture      : qwen3 | Quant=Q4_K | Layers=40
  Weights Footprint : 8841 MiB (8.63 GiB)
  KV Cache (f16)  : 1280 MiB (1.25 GiB) @ ctx=8192 x parallel=1
  Compute Scratch   : 480 MiB (0.47 GiB)
  Total Needed      : 10601 MiB (10.35 GiB)  vs Instant Safe 10994 MiB (10.74 GiB) / Max Foreground 11086 MiB (10.83 GiB)
  Verdict           : FITS_100_GPU | Max Safe Ctx (f16)=10624 tok
  Est Decode Speed  : Recommended ~29.7 tok/s | 100% VRAM ~29.7 tok/s | Spilled ~1.3 tok/s
  Context Matrix (FP16 vs Q8_0 KV against Instant Safe Ceiling):
    - ctx  4096 : FP16   9961 MiB (KV  640) | Q8_0   9661 MiB (KV  340) -> FITS 100% GPU
    - ctx  8192 : FP16  10601 MiB (KV 1280) | Q8_0  10001 MiB (KV  680) -> FITS 100% GPU
    - ctx 16384 : FP16  11881 MiB (KV 2560) | Q8_0  10681 MiB (KV 1360) -> NEEDS Q8_0 KV
    - ctx 32768 : FP16  14441 MiB (KV 5120) | Q8_0  12041 MiB (KV 2720) -> PARTIAL -ngl (25/40)
  llama-server Cmd  : llama-server -m "qwen3-14b-Q4_K_M.gguf" -c 8192 -ngl 99
  Ollama Hint       : num_ctx=8192, num_gpu=99
```

### Hybrid Recurrent / Gated DeltaNet Model (`--gguf qwen3.5-9b-Q4_K_M.gguf`)

```text
[7] GGUF Zero-Spill Execution Plan (--gguf)
  Model File        : qwen3.5-9b-Q4_K_M.gguf
  Architecture      : qwen35 | Quant=Q4_K | Layers=32 (8 attn + 24 recurrent/SSM)
  Weights Footprint : 6278 MiB (6.13 GiB)
  KV Cache (f16)  : 256 MiB (0.25 GiB) @ ctx=8192 x parallel=1 + Recurrent State 96 MiB (0.09 GiB)
  Compute Scratch   : 416 MiB (0.41 GiB)
  Total Needed      : 7046 MiB (6.88 GiB)  vs Instant Safe 10994 MiB (10.74 GiB) / Max Foreground 11086 MiB (10.83 GiB)
  Verdict           : FITS_100_GPU | Max Safe Ctx (f16)=134400 tok
  Est Decode Speed  : Recommended ~41.4 tok/s | 100% VRAM ~41.4 tok/s | Spilled ~1.9 tok/s
  Context Matrix (FP16 vs Q8_0 KV against Instant Safe Ceiling):
    - ctx  4096 : FP16   6918 MiB (KV  128) | Q8_0   6858 MiB (KV   68) -> FITS 100% GPU
    - ctx  8192 : FP16   7046 MiB (KV  256) | Q8_0   6926 MiB (KV  136) -> FITS 100% GPU
    - ctx 16384 : FP16   7302 MiB (KV  512) | Q8_0   7062 MiB (KV  272) -> FITS 100% GPU
    - ctx 32768 : FP16   7814 MiB (KV 1024) | Q8_0   7334 MiB (KV  544) -> FITS 100% GPU
  llama-server Cmd  : llama-server -m "qwen3.5-9b-Q4_K_M.gguf" -c 8192 -ngl 99
  Ollama Hint       : num_ctx=8192, num_gpu=99
```

### Live WDDM Spillover Monitor (`--watch 400 --redact-procs`)

Runs with **zero GPU kernel launches** and a persistent `PDH_HQUERY` session so you can keep it open alongside `llama-server`, `Ollama`, or `LM Studio` to catch KV-cache spillover immediately (add `--json` for NDJSON streaming):

```text
wddm-cuda-probe --watch | Adapter [DXGI #0]: NVIDIA GeForce RTX 3060 | interval=400 ms (Ctrl+C to stop)
  t(s)   Budget(MiB)  DedUsed(MiB)  SafeFree(MiB)  Shared(MiB)  GPU%  Temp  PSt  Status     Top Consumer
--------------------------------------------------------------------------------------------------------------
   0.0        11342          1133           9953           42   13%   61C   P0   OK         System / Protected PID (545 MiB)
   0.5        11342          1136           9950           44   14%   61C   P0   OK         System / Protected PID (545 MiB)
   0.9        11342          1138           9948           45   13%   61C   P3   OK         System / Protected PID (545 MiB)
```

### Opt-In Spillover Cliff Detector (`--probe-cliff --redact-procs`)

```text
[5] Empirical WDDM Spillover Cliff Probe (--probe-cliff)
  step 10752 MiB :  345.9 GB/s ( 96.1% peak) | NON_LOCAL=90 MiB
  step 10816 MiB :  344.7 GB/s ( 95.7% peak) | NON_LOCAL=90 MiB
  step 10880 MiB :  345.4 GB/s ( 95.9% peak) | NON_LOCAL=90 MiB
  step 10944 MiB :  346.4 GB/s ( 96.2% peak) | NON_LOCAL=90 MiB
  step 11008 MiB :  346.1 GB/s ( 96.1% peak) | NON_LOCAL=90 MiB
  step 11072 MiB :  345.6 GB/s ( 96.0% peak) | NON_LOCAL=90 MiB
  step 11136 MiB :  344.7 GB/s ( 95.7% peak) | NON_LOCAL=90 MiB
  step 11200 MiB :  345.6 GB/s ( 96.0% peak) | NON_LOCAL=90 MiB
  step 11264 MiB :  345.6 GB/s ( 96.0% peak) | NON_LOCAL=90 MiB
  step 11328 MiB :  345.4 GB/s ( 95.9% peak) | NON_LOCAL=90 MiB
  step 11392 MiB :  344.5 GB/s ( 95.7% peak) | NON_LOCAL=90 MiB
  step 11456 MiB :   12.4 GB/s (  3.5% peak) | NON_LOCAL=90 MiB  [CLIFF]
  Cliff Detected : 11456 MiB process alloc (~12401 MiB total VRAM) | 344.5 -> 12.4 GB/s (27.7x penalty)
  Trigger Reason : Bandwidth collapsed below 55% of baseline DRAM speed
```

---

## CLI Usage

| Flag | Description |
| --- | --- |
| *(none)* | Run Modules 1, 2, 3, 4, and 6 across all hardware GPUs |
| `--json` | Emit deterministic `schema_version: "1.0"` JSON (or NDJSON with `--watch`) to `stdout` |
| `--device <N>` | Probe only DXGI adapter index `<N>` |
| `--probe-cliff` | Run opt-in empirical WDDM shared-VRAM spillover cliff detector (Module 5) |
| `--gguf <file\|dir>` | Run native GGUF Zero-Spill Planner on a model file, split shard, or directory (Module 7) |
| `--ctx <N>` | Target context length for `--gguf` (default `8192`, range `128..2097152`) |
| `--kv <f16\|q8_0\|q4_0>` | Target KV cache data type for `--gguf` (default `f16`) |
| `--parallel <N>` | Parallel sequence slots for `--gguf` (default `1`, range `1..256`) |
| `--watch [ms]` | Live lightweight WDDM spillover monitor (default `1000 ms`, `0` GPU kernels) |
| `--count <N>` | Stop `--watch` after `<N>` samples |
| `--redact-procs` | Replace third-party process names with `proc_1`, `proc_2`, ... (keeps `dwm.exe` / `System`) |
| `--include-software` | Include software DXGI adapters (e.g., Microsoft Basic Render Driver) |
| `--check` | Exit with code `3` when *any* warning is raised (default exits `3` on critical warnings only) |
| `--no-color` | Disable ANSI escape codes (also honors `NO_COLOR` and non-TTY stdout) |
| `--version`, `--help` | Print version or usage help |

### Exit Codes

- `0`: Healthy (no critical spillover; no warnings in `--check` mode)
- `1`: Invalid CLI argument or unexpected runtime error
- `2`: No compatible hardware DXGI adapter detected
- `3`: Active critical warning flagged (or any warning in `--check` mode)

---

## Building from Source (Windows 10/11 + Visual Studio 2022)

No CUDA Toolkit or external libraries are required:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

CTest executes 4 test binaries:
- `test_luid_and_math`: 8-byte `AdapterLuid` matching, PDH GPU instance parser, external spillover & active-P0 PCIe rules, overlap clamping, roofline/budget math, basename/redaction, and NaN/Inf JSON guards.
- `test_json_and_cli`: Spawns `wddm-cuda-probe.exe` (`--help`, `--version`, invalid arg, `--no-color`, `--json`, `--watch --json`, `--gguf <file|dir> --json`) and validates strict RFC 8259 JSON & NDJSON.
- `test_binary_hygiene`: Scans the compiled `wddm-cuda-probe.exe` bytes (ASCII + UTF-16LE) asserting zero user-path leaks (`C:\Users\`, `DESKTOP-`, runtime `%USERNAME%`/`%COMPUTERNAME%`) and zero UPX packer signatures.
- `test_gguf_planner`: Binary GGUF v2/v3 parser & planner verification across Dense GQA (Unicode filename), MoE (`-ot` offload), Hybrid Recurrent/DeltaNet (`qwen35`), DeepSeek MLA, 2-shard split aggregation + hardlink deduplication + extensionless Ollama `sha256-*` blob, plus **8 adversarial/corrupt fuzz binaries**.

---

## License

MIT License — Copyright (c) 2026-2027 JohnMikron. See [LICENSE](LICENSE).
