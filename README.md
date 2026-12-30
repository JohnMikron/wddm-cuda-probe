# `wddm-cuda-probe`

A zero-dependency, native Windows 10/11 x64 diagnostic CLI (`~193 KB`) that exposes the hidden **WDDM VRAM budget**, **HAGS async stream overlap**, **L2 / Cold-DRAM / PCIe roofline bandwidth**, and **empirical PCIe spillover cliff** that `nvidia-smi` cannot see.

Built specifically for local LLM users and engine maintainers (`llama.cpp`, `ik_llama.cpp`, `ninfer-all`, `PolyStrata`, `Ollama`, `LM Studio`, `KoboldCpp`, `ExLlama`).

---

## Why `nvidia-smi` Lies on Windows WDDM

1. **The Free-VRAM Illusion & Silent `30×` Spillover Cliff:** `nvidia-smi` reports raw physical GPU memory via NVML rather than the per-process **WDDM Local Video Memory Budget** enforced by `dxgmms2.sys` (`IDXGIAdapter3::QueryVideoMemoryInfo`). When an LLM allocates past the WDDM budget, Windows silently demotes pages into system RAM over PCIe without returning `CUDA_ERROR_OUT_OF_MEMORY` — collapsing read bandwidth from `343 GB/s` (GDDR6) straight down to `11.3 GB/s` (PCIe Gen3 x16).
2. **HAGS Queue Serialization:** When Windows Hardware-Accelerated GPU Scheduling (HAGS) is disabled or degraded, concurrent compute and async `HtoD` DMA streams can serialize, stalling CPU-offloaded MoE expert streaming.
3. **Zero-Toolkit Diagnostics:** `wddm-cuda-probe.exe` never links `cuda.lib` or `cudart.lib`. It loads `nvcuda.dll` (and optional `nvml.dll`) dynamically from `System32`, runs handwritten **PTX `.version 7.0` / `.target sm_50`** kernels (JIT-compiled across Maxwell through Blackwell, `sm_50..sm_120`), and falls back gracefully to **DXGI-Only Mode** when no NVIDIA driver is present.

---

## Key Engineering Highlights

- **Zero CUDA Toolkit & Zero External Dependencies:** Compiles in `< 5s` with bare MSVC/CMake (`/MD /O2 /EHsc /W4 /WX /utf-8 /permissive- /guard:cf /Brepro`). No `FetchContent`, no submodules, no `nvcc`.
- **Exact 8-Byte `AdapterLuid` Pairing:** Matches `IDXGIAdapter3` (`DXGI_ADAPTER_DESC1::AdapterLuid`) to `cuDeviceGetLuid` via 8-byte `std::memcmp` — never by device index or GPU name string.
- **WDDM TDR Safe (`<= 25 ms` per launch):** Pilot-calibrates every GPU kernel launch, yields with `cuStreamSynchronize`, and uses `SetConsoleCtrlHandler` + C++20 RAII wrappers (`UniqueCuMem`, `UniqueCuHostMem`, `UniqueCuStream`, `UniqueCuContext`) so `Ctrl+C` frees every byte of VRAM cleanly.
- **Host CPU Compatibility (`AVX1`-safe):** Deliberately omits `/arch:AVX2` / `/arch:AVX512` so it runs cleanly on older Ivy Bridge-E / Xeon E5 v2 homelab workstations (`SSE2` baseline).
- **Defender & Privacy Hygiene:** No UPX, no string/import obfuscation, dynamic UCRT (`/MD`), standard `dxgi.dll`/`advapi32.dll` PE imports, full Win32 `VS_VERSION_INFO` + UTF-8 manifest, `/PDBALTPATH:%_PDB%`, basename-only process attribution with `--redact-procs`, and automated `test_binary_hygiene` + `MpCmdRun.exe` Defender scanning in CI.

---

## Sample Live Output (RTX 3060 12GB, Windows 11 25H2, Driver `610.88`, `--redact-procs`)

### Default Run (`< 0.51 s`, zero spillover probe)

```text
wddm-cuda-probe v1.0.0  (Windows WDDM / DXGI / Dynamic CUDA Diagnostic)
==============================================================================
[1] OS, WDDM, HAGS & TDR Environment
  OS Build        : Windows 11 25H2 (Build 26200.10251)
  HAGS State      : OS Default (Enabled on Win11 22H2+ / WDDM 3.x)
  TDR Config      : TdrDelay=2s (default), TdrDdiDelay=5s (default)
  Driver Mode     : Dynamic nvcuda.dll + nvml.dll | Driver 610.88 (CUDA API 13.3)

------------------------------------------------------------------------------
Adapter [DXGI #0]: NVIDIA GeForce RTX 3060
  AdapterLuid     : 0x000000000000e0e0 <-> CUDA Device 0 (sm_86) [8-byte LUID matched]
  Features        : VMM=YES | PTX v7.0/sm_50 JIT=OK
  PCIe / BAR1     : 0000:01:00.0 | Gen3 (max Gen3) x16 (max x16) | BAR1=256 MiB (0.25 GiB)

[2] WDDM VRAM Budget vs nvidia-smi Free Illusion
  Physical Dedicated : 12110 MiB (11.83 GiB)
  Shared System RAM  : 16353 MiB (15.97 GiB)
  DXGI Local Budget  : 11342 MiB (11.08 GiB)  (OS/WDDM reserve: 945 MiB (0.92 GiB))
  DXGI Local Usage   : 92 MiB (0.09 GiB) (this process)
  DXGI NON_LOCAL Use : 74 MiB (0.07 GiB) [clean — CUDA ctx baseline]
  NVML Memory        : used 766 MiB (0.75 GiB) | free 11344 MiB (11.08 GiB) | rsvd 178 MiB (0.17 GiB)
  cuMemGetInfo Free  : 11250 MiB (10.99 GiB) (external used: 945 MiB (0.92 GiB))
  True Safe Ceiling  : 10994 MiB (10.74 GiB)  (incl. 256 MiB DWM margin)
  nvidia-smi Gap     : 256 MiB (0.25 GiB)  (red zone: alloc succeeds but risks PCIe spillover)
  Active GPU Procs   : 17 total (showing up to 8, basenames only)
    - System / Protected PID       pid=1704   graphics+compute N/A (WDDM)
    - proc_1                       pid=3140   graphics+compute N/A (WDDM)
    - proc_2                       pid=5712   graphics+compute N/A (WDDM)
    - proc_3                       pid=6544   graphics+compute N/A (WDDM)
    - proc_4                       pid=8756   graphics+compute N/A (WDDM)
    - proc_5                       pid=9116   graphics+compute N/A (WDDM)
    - proc_6                       pid=9328   graphics+compute N/A (WDDM)
    - proc_7                       pid=10696  graphics+compute N/A (WDDM)

[3] HAGS Async Copy vs Compute Stream Overlap
  Timings (16 MiB x 10) : T_compute=13.94 ms | T_copy=13.70 ms | T_both=13.95 ms
  Overlap Ratio         : 1.00  -> CONCURRENT (Healthy Async DMA + Compute)

[4] L2, Cold-DRAM Roofline & Pinned PCIe Bandwidth
  GPU Memory Specs      : L2=2.2 MiB | Bus=192-bit | MemClk=7501 MHz | SMs=28 | Peak=360.0 GB/s
  Pinned PCIe (32 MiB)  : HtoD=12.14 GB/s | DtoH=13.12 GB/s
  L2-Resident (.ca)     : 3657.9 GB/s  (1.1 MiB, 9.90 ms)
  Cold-DRAM (.cs)       : 348.2 GB/s  (96.7% of 360.0 GB/s peak, 64 MiB, 13.49 ms)

[6] Actionable Local LLM Prescriptions
  Theoretical 1-tok/s Decode Ceiling (dense weights, DRAM vs spilled PCIe):
    -  4 GiB model : FITS | in-VRAM ~81.1 tok/s | if spilled ~2.8 tok/s
    -  8 GiB model : FITS | in-VRAM ~40.5 tok/s | if spilled ~1.4 tok/s
    - 10 GiB model : FITS | in-VRAM ~32.4 tok/s | if spilled ~1.1 tok/s
  * Target VRAM cap <= 10994 MiB (ratio 0.89) for llama.cpp/ik_llama.cpp (-ngl fit), ninfer-all, PolyStrata, or Ollama/LM Studio.

==============================================================================
Completed in 508.7 ms.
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

Notice how `cuMemAlloc_v2` returned `CUDA_SUCCESS` at `11,392 MiB` and `NON_LOCAL` stayed flat at `90 MiB` — yet real read bandwidth collapsed **`30.4×`** to exact PCIe Gen3 x16 speed (`11.3 GB/s` vs `12.12 GB/s` pinned HtoD). The probe detects the cliff using both bandwidth collapse (`< 55%`) and `NON_LOCAL` growth (`>= 32 MiB`), then frees all VRAM immediately via RAII.

---

## CLI Usage

| Flag | Description |
| --- | --- |
| *(none)* | Run Modules 1, 2, 3, 4, and 6 across all hardware GPUs (`< 0.5 s`) |
| `--json` | Emit deterministic `schema_version: "1.0"` JSON to `stdout` |
| `--device <N>` | Probe only DXGI adapter index `<N>` |
| `--probe-cliff` | Run opt-in empirical WDDM shared-VRAM spillover cliff detector (Module 5) |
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

- `environment`: OS name/build/UBR, `hags_state`, `hw_sch_mode_raw`, `hags_likely_active`, `tdr_delay_sec`, `tdr_ddi_delay_sec`, `cuda_dll_loaded`, `nvml_dll_loaded`, `cuda_driver_version`, `driver_version_string`
- `adapters[]`: `dxgi_index`, `name`, `vendor_id`, `device_id`, `luid_hex`, `cuda_matched`, `cuda_device`, `compute_major`, `compute_minor`, `vmm_supported`, `ptx_loaded`, `pcie`, `bar1`, `vram_budget` (including `safe_alloc_bytes`, `over_report_gap_bytes`, `dxgi_non_local_pre_ctx_bytes`, `active_spillover`, `processes[]`), `stream_overlap`, `bandwidth`, `cliff_probe`, and `prescription` (`safe_max_vram_mib`, `safe_utilization_ratio`, `estimates[]`, `warnings[]`, `recommendations[]`).

---

## Building from Source (Windows 10/11 + Visual Studio 2022)

No CUDA Toolkit or external libraries are required:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

CTest executes:
- `test_luid_and_math`: 8-byte `AdapterLuid` matching, overlap clamping, roofline/budget math, basename/redaction, and JSON escaping.
- `test_json_and_cli`: Spawns `wddm-cuda-probe.exe` (`--help`, `--version`, invalid arg, `--no-color`, `--json --include-software`) and validates strict RFC 8259 JSON.
- `test_binary_hygiene`: Scans the compiled `wddm-cuda-probe.exe` bytes (ASCII + UTF-16LE) asserting zero user-path leaks (`C:\Users\`, `DESKTOP-`, runtime `%USERNAME%`/`%COMPUTERNAME%`) and zero UPX packer signatures.

---

## License

MIT License — Copyright (c) 2026-2027 JohnMikron. See [LICENSE](LICENSE).
