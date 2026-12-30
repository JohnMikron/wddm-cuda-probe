# `wddm-cuda-probe`

A zero-dependency, native Windows 10/11 x64 diagnostic CLI (`~219 KB`) that exposes the hidden **WDDM VRAM budget**, **exact per-process Dedicated + Shared VRAM (even where `nvidia-smi` reports `N/A`)**, **HAGS async stream overlap**, **L2 / Cold-DRAM / PCIe roofline bandwidth**, **live `--watch` spillover monitoring**, and **empirical PCIe spillover cliff detection**.

Built specifically for local LLM users and engine maintainers (`llama.cpp`, `ik_llama.cpp`, `ninfer-all`, `PolyStrata`, `vLLM`, `Ollama`, `LM Studio`, `KoboldCpp`, `ExLlama`).

---

## Why `nvidia-smi` Is Not Enough on Windows WDDM

1. **The Free-VRAM Illusion & Silent `30×` Spillover Cliff:** `nvidia-smi` reports raw physical GPU memory via NVML rather than the per-process **WDDM Local Video Memory Budget** enforced by `dxgmms2.sys` (`IDXGIAdapter3::QueryVideoMemoryInfo`). When an LLM allocates past the WDDM budget, Windows silently demotes pages into system RAM over PCIe without returning `CUDA_ERROR_OUT_OF_MEMORY` — collapsing read bandwidth from `343 GB/s` (GDDR6) straight down to `11.3 GB/s` (PCIe Gen3 x16).
2. **`N/A` Per-Process VRAM on Consumer WDDM:** `nvidia-smi` prints `[N/A]` for WDDM graphics processes. `wddm-cuda-probe` queries Windows' inbox **PDH `\GPU Process Memory(*)` (`Dedicated Usage` + `Shared Usage`)** matched by exact 8-byte `AdapterLuid` — showing real MiB per process (with `--redact-procs` for public sharing) without admin rights and even in **DXGI-Only Mode** on AMD/Intel GPUs.
3. **HAGS Queue Serialization:** When Windows Hardware-Accelerated GPU Scheduling (HAGS) is disabled or degraded, concurrent compute and async `HtoD` DMA streams can serialize, stalling CPU-offloaded MoE expert streaming.
4. **Zero-Toolkit Diagnostics:** `wddm-cuda-probe.exe` never links `cuda.lib` or `cudart.lib`. It loads `nvcuda.dll` (and optional `nvml.dll`) dynamically from `System32`, runs handwritten **PTX `.version 7.0` / `.target sm_50`** kernels (JIT-compiled across Maxwell through Blackwell, `sm_50..sm_120`), and falls back gracefully to **DXGI-Only Mode** when no NVIDIA driver is present.

---

## Key Engineering Highlights

- **Zero CUDA Toolkit & Zero External Dependencies:** Compiles in `< 5s` with bare MSVC/CMake (`/MD /O2 /EHsc /W4 /WX /utf-8 /permissive- /guard:cf /Brepro`). Links only inbox Win32 libraries (`dxgi.dll`, `advapi32.dll`, `pdh.dll`). No `FetchContent`, no submodules, no `nvcc`.
- **Exact 8-Byte `AdapterLuid` Pairing:** Matches `IDXGIAdapter3` (`DXGI_ADAPTER_DESC1::AdapterLuid`) to `cuDeviceGetLuid` via 8-byte `std::memcmp` and filters PDH GPU process instances by `luid_0x<High>_0x<Low>` — never by device index or GPU name string.
- **WDDM TDR Safe (`<= 25 ms` per launch):** Pilot-calibrates every GPU kernel launch, yields with `cuStreamSynchronize`, and uses `SetConsoleCtrlHandler` + C++20 RAII wrappers (`UniqueCuMem`, `UniqueCuHostMem`, `UniqueCuStream`, `UniqueCuContext`) so `Ctrl+C` frees every byte of VRAM cleanly.
- **Host CPU Compatibility (`AVX1`-safe):** Deliberately omits `/arch:AVX2` / `/arch:AVX512` so it runs cleanly on older Ivy Bridge-E / Xeon E5 v2 homelab workstations (`SSE2` baseline).
- **Defender & Privacy Hygiene:** No UPX, no string/import obfuscation, dynamic UCRT (`/MD`), full Win32 `VS_VERSION_INFO` + UTF-8 manifest, `/PDBALTPATH:%_PDB%`, basename-only process attribution with `--redact-procs`, and automated `test_binary_hygiene` + `MpCmdRun.exe` Defender scanning in CI.

---

## Sample Live Output (RTX 3060 12GB, Windows 11 25H2, Driver `610.88`, `--redact-procs`)

### Default Diagnostic Run

```text
wddm-cuda-probe v1.0.0  (Windows WDDM / DXGI / Dynamic CUDA Diagnostic)
==============================================================================
[1] OS, WDDM, HAGS & TDR Environment
  OS Build        : Windows 11 25H2 (Build 26200.10251)
  HAGS State      : OS Default (Enabled on Win11 22H2+ / WDDM 3.x)
  TDR Config      : TdrDelay=2s (default), TdrDdiDelay=5s (default)
  Host RAM        : 18.1 / 31.9 GiB free  (Commit free: 18.9 GiB)
  Driver Mode     : Dynamic nvcuda.dll + nvml.dll | Driver 610.88 (CUDA API 13.3)

------------------------------------------------------------------------------
Adapter [DXGI #0]: NVIDIA GeForce RTX 3060
  AdapterLuid     : 0x000000000000e0e0 <-> CUDA Device 0 (sm_86) [8-byte LUID matched]
  Features        : VMM=YES | PTX v7.0/sm_50 JIT=OK
  PCIe / BAR1     : 0000:01:00.0 | Gen3 (max Gen3) x16 (max x16) | BAR1=256 MiB (0.25 GiB) (ReBAR=OFF)
  Live Telemetry  : P0 | 62 C | 46.0 W | GPU=3%

[2] WDDM VRAM Budget vs nvidia-smi Free Illusion
  Physical Dedicated : 12110 MiB (11.83 GiB)
  Shared System RAM  : 16353 MiB (15.97 GiB)
  DXGI Local Budget  : 11342 MiB (11.08 GiB)  (OS/WDDM reserve: 945 MiB (0.92 GiB))
  DXGI Local Usage   : 92 MiB (0.09 GiB) (this process)
  DXGI NON_LOCAL Use : 74 MiB (0.07 GiB) [clean — CUDA ctx baseline]
  NVML Memory        : used 1064 MiB (1.04 GiB) | free 11046 MiB (10.79 GiB) | rsvd 178 MiB (0.17 GiB)
  cuMemGetInfo Free  : 11250 MiB (10.99 GiB) (external used: 945 MiB (0.92 GiB))
  True Safe Ceiling  : 10994 MiB (10.74 GiB)  (incl. 256 MiB DWM margin)
  nvidia-smi Gap     : 256 MiB (0.25 GiB)  (red zone: alloc succeeds but risks PCIe spillover)
  Active GPU Procs   : 20 total (showing top 8, PDH Dedicated + Shared, basenames only)
    - System / Protected PID     pid=1704   graphics+compute  449.2 MiB ded |   3.2 MiB shr
    - proc_11                    pid=12004  graphics+compute  360.3 MiB ded |  18.8 MiB shr
    - proc_14                    pid=14916  graphics+compute  149.3 MiB ded |   8.8 MiB shr
    - proc_4                     pid=8756   graphics+compute   60.5 MiB ded |   1.1 MiB shr
    - proc_10                    pid=11776  graphics+compute   24.4 MiB ded |   0.0 MiB shr
    - System / Protected PID     pid=1124   wddm               20.8 MiB ded |   0.0 MiB shr
    - proc_8                     pid=10768  graphics+compute   13.9 MiB ded |   0.3 MiB shr
    - proc_13                    pid=13352  graphics+compute   12.9 MiB ded |   0.2 MiB shr

[3] HAGS Async Copy vs Compute Stream Overlap
  Timings (16 MiB x 10) : T_compute=14.52 ms | T_copy=13.76 ms | T_both=14.64 ms
  Overlap Ratio         : 0.99  -> CONCURRENT (Healthy Async DMA + Compute)

[4] L2, Cold-DRAM Roofline & Pinned PCIe Bandwidth
  GPU Memory Specs      : L2=2.2 MiB | Bus=192-bit | MemClk=7501 MHz | SMs=28 | Peak=360.0 GB/s
  Pinned PCIe (32 MiB)  : HtoD=12.18 GB/s | DtoH=13.12 GB/s
  L2-Resident (.ca)     : 3425.4 GB/s  (1.1 MiB, 9.90 ms)
  Cold-DRAM (.cs)       : 337.1 GB/s  (93.6% of 360.0 GB/s peak, 64 MiB, 14.13 ms)

[6] Actionable Local LLM Prescriptions
  Theoretical 1-tok/s Decode Ceiling (dense weights, DRAM vs spilled PCIe):
    -  4 GiB model : FITS | in-VRAM ~78.5 tok/s | if spilled ~2.8 tok/s
    -  8 GiB model : FITS | in-VRAM ~39.2 tok/s | if spilled ~1.4 tok/s
    - 10 GiB model : FITS | in-VRAM ~31.4 tok/s | if spilled ~1.1 tok/s
  * Target VRAM cap <= 10994 MiB (ratio 0.89) for llama.cpp/ik_llama.cpp (--fit / -ngl), vLLM (--gpu-memory-utilization 0.89), ninfer-all, PolyStrata, or Ollama/LM Studio.
  * Closing the top 3 non-system GPU apps would reclaim ~570 MiB (0.56 GiB) of dedicated VRAM.
```

### Live WDDM Spillover Monitor (`--watch 500 --redact-procs`)

Runs with **zero GPU kernel launches** so you can keep it open alongside `llama-server`, `Ollama`, or `LM Studio` to catch KV-cache spillover the exact second it happens (add `--json` for NDJSON streaming):

```text
wddm-cuda-probe --watch | Adapter [DXGI #0]: NVIDIA GeForce RTX 3060 | interval=500 ms (Ctrl+C to stop)
  t(s)   Budget(MiB)  DedUsed(MiB)  Shared(MiB)  GPU%  Temp  PSt  Status     Top Consumer
------------------------------------------------------------------------------------------------
   0.0        11342          1081           34    3%   62C   P0   OK         proc_11 (481 MiB)
   1.6        11342          1057           35    2%   62C   P0   OK         proc_11 (458 MiB)
   2.1        11342          1053           34    5%   61C   P3   OK         proc_11 (454 MiB)
```

### Opt-In Spillover Cliff Detector (`--probe-cliff --redact-procs`)

```text
[5] Empirical WDDM Spillover Cliff Probe (--probe-cliff)
  step 10752 MiB :  339.8 GB/s (103.2%) | NON_LOCAL=90 MiB
  step 10816 MiB :  344.3 GB/s (104.6%) | NON_LOCAL=90 MiB
  step 10880 MiB :  344.4 GB/s (104.6%) | NON_LOCAL=90 MiB
  step 10944 MiB :  340.3 GB/s (103.4%) | NON_LOCAL=90 MiB
  step 11008 MiB :  345.3 GB/s (104.9%) | NON_LOCAL=90 MiB
  step 11072 MiB :  346.8 GB/s (105.3%) | NON_LOCAL=90 MiB
  step 11136 MiB :  346.2 GB/s (105.2%) | NON_LOCAL=90 MiB
  step 11200 MiB :  347.4 GB/s (105.5%) | NON_LOCAL=90 MiB
  step 11264 MiB :  341.4 GB/s (103.7%) | NON_LOCAL=90 MiB
  step 11328 MiB :  343.1 GB/s (104.2%) | NON_LOCAL=90 MiB
  step 11392 MiB :   11.3 GB/s (  3.4%) | NON_LOCAL=90 MiB  [CLIFF]
  Cliff Detected : 11392 MiB process alloc (~12337 MiB total VRAM) | 343.1 -> 11.3 GB/s (30.4x penalty)
  Trigger Reason : Bandwidth collapsed below 55% of baseline DRAM speed
```

Notice how `cuMemAlloc_v2` returned `CUDA_SUCCESS` at `11,392 MiB` and `NON_LOCAL` stayed flat at `90 MiB` — yet real read bandwidth collapsed **`30.4×`** to exact PCIe Gen3 x16 speed (`11.3 GB/s`). The probe detects the cliff using both bandwidth collapse (`< 55%`) and `NON_LOCAL` growth (`>= 32 MiB`), then frees all VRAM immediately via RAII.

---

## CLI Usage

| Flag | Description |
| --- | --- |
| *(none)* | Run Modules 1, 2, 3, 4, and 6 across all hardware GPUs |
| `--json` | Emit deterministic `schema_version: "1.0"` JSON (or NDJSON with `--watch`) to `stdout` |
| `--device <N>` | Probe only DXGI adapter index `<N>` |
| `--probe-cliff` | Run opt-in empirical WDDM shared-VRAM spillover cliff detector (Module 5) |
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

## `--json` Contract (`schema_version: "1.0"`)

Running `wddm-cuda-probe.exe --json --redact-procs` emits pure RFC 8259 JSON to `stdout` (zero banner noise), designed for pre-flight subprocess integration in LLM launchers:

- `environment`: OS name/build/UBR, `hags_state`, `hw_sch_mode_raw`, `hags_likely_active`, `tdr_delay_sec`, `tdr_ddi_delay_sec`, `host_ram_*`, `host_commit_*`, `cuda_dll_loaded`, `nvml_dll_loaded`, `cuda_driver_version`, `driver_version_string`
- `adapters[]`: `dxgi_index`, `name`, `vendor_id`, `device_id`, `luid_hex`, `cuda_matched`, `cuda_device`, `compute_major`, `compute_minor`, `vmm_supported`, `ptx_loaded`, `pcie`, `bar1` (with `rebar_enabled`), `telemetry` (`temperature_c`, `power_watts`, `pstate`, `gpu_util_pct`, `mem_util_pct`), `vram_budget` (including `safe_alloc_bytes`, `over_report_gap_bytes`, `dxgi_non_local_pre_ctx_bytes`, `pdh_available`, `pdh_total_dedicated_bytes`, `pdh_total_shared_bytes`, `reclaimable_top3_bytes`, `processes[]` with `used_bytes` + `shared_bytes`), `stream_overlap`, `bandwidth`, `cliff_probe`, and `prescription`.
- `--watch --json`: Emits 1 single-line RFC 8259 NDJSON object per tick (`mode: "watch"`, `dxgi_local_budget_bytes`, `dedicated_used_bytes`, `shared_used_bytes`, `gpu_util_pct`, `temperature_c`, `pstate`, `spillover_warning`, `top_process_name`, `top_process_mib`).

---

## Building from Source (Windows 10/11 + Visual Studio 2022)

No CUDA Toolkit or external libraries are required:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

CTest executes:
- `test_luid_and_math`: 8-byte `AdapterLuid` matching, PDH GPU instance parser, overlap clamping, roofline/budget math, basename/redaction, and JSON escaping.
- `test_json_and_cli`: Spawns `wddm-cuda-probe.exe` (`--help`, `--version`, invalid arg, `--no-color`, `--json --include-software`, `--watch 150 --count 2 --json`) and validates strict RFC 8259 JSON & NDJSON.
- `test_binary_hygiene`: Scans the compiled `wddm-cuda-probe.exe` bytes (ASCII + UTF-16LE) asserting zero user-path leaks (`C:\Users\`, `DESKTOP-`, runtime `%USERNAME%`/`%COMPUTERNAME%`) and zero UPX packer signatures.

---

## License

MIT License — Copyright (c) 2026-2027 JohnMikron. See [LICENSE](LICENSE).
