cmake_minimum_required(VERSION 3.22)

project(wddm-cuda-probe
    VERSION 1.0.0
    DESCRIPTION "Windows 10/11 WDDM, DXGI, and Dynamic CUDA Driver API diagnostic CLI for local LLM engines"
    LANGUAGES CXX RC
)

if(NOT WIN32)
    message(FATAL_ERROR "wddm-cuda-probe targets Microsoft Windows 10/11 x64 exclusively.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Always link dynamically against the Windows UCRT (/MD in Release, /MDd in Debug).
# Never use /MT static CRT to match standard Windows native binaries and minimize AV false positives.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

if(MSVC)
    # Deliberately omit /arch:AVX2 and /arch:AVX512 so baseline x64 (SSE2) runs on
    # Ivy Bridge-E / Xeon E5 v2 hosts (AVX1-only) without STATUS_ILLEGAL_INSTRUCTION.
    add_compile_options(
        /W4
        /WX
        /EHsc
        /utf-8
        /permissive-
        /guard:cf
        /Brepro
        /Zc:inline
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:Release>:/Gw>
        $<$<CONFIG:Release>:/Gy>
    )
    add_link_options(
        /DYNAMICBASE
        /HIGHENTROPYVA
        /NXCOMPAT
        /CETCOMPAT
        /guard:cf
        /Brepro
        $<$<CONFIG:Release>:/OPT:REF>
        $<$<CONFIG:Release>:/OPT:ICF>
        $<$<CONFIG:Release>:/PDBALTPATH:%_PDB%>
    )
endif()

add_library(wddm_probe_core STATIC
    src/wddm_env.cpp
    src/cuda_dyn.cpp
    src/nvml_dyn.cpp
    src/dxgi_probe.cpp
    src/pdh_gpu_procs.cpp
    src/vram_budget.cpp
    src/bandwidth_probe.cpp
    src/stream_overlap.cpp
    src/cliff_probe.cpp
    src/gguf_planner.cpp
    src/prescription.cpp
    src/watch_mode.cpp
    src/render_cli.cpp
    src/render_json.cpp
)

target_include_directories(wddm_probe_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(wddm_probe_core
    PUBLIC
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        UNICODE
        _UNICODE
        WDDM_PROBE_VERSION_STRING="${PROJECT_VERSION}"
)

# Link only standard inbox Win32 libraries via normal PE import table.
# Never link cuda.lib or cudart.lib; nvcuda.dll and nvml.dll are loaded dynamically from System32.
target_link_libraries(wddm_probe_core
    PUBLIC
        dxgi
        advapi32
        pdh
        shell32
)

add_executable(wddm-cuda-probe
    src/main.cpp
    src/version.rc
    src/app.manifest
)

target_link_libraries(wddm-cuda-probe
    PRIVATE
        wddm_probe_core
)

if(MSVC)
    target_link_options(wddm-cuda-probe PRIVATE /MANIFEST:EMBED)
endif()

enable_testing()

add_executable(test_luid_and_math tests/test_luid_and_math.cpp)
target_link_libraries(test_luid_and_math PRIVATE wddm_probe_core)
add_test(NAME test_luid_and_math COMMAND test_luid_and_math)

add_executable(test_json_and_cli tests/test_json_and_cli.cpp)
target_link_libraries(test_json_and_cli PRIVATE wddm_probe_core)
target_compile_definitions(test_json_and_cli PRIVATE
    WDDM_PROBE_EXE_PATH="$<TARGET_FILE:wddm-cuda-probe>"
)
add_test(NAME test_json_and_cli COMMAND test_json_and_cli)
set_tests_properties(test_json_and_cli PROPERTIES DEPENDS wddm-cuda-probe)

add_executable(test_binary_hygiene tests/test_binary_hygiene.cpp)
target_compile_definitions(test_binary_hygiene PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    WDDM_PROBE_EXE_PATH="$<TARGET_FILE:wddm-cuda-probe>"
)
add_test(NAME test_binary_hygiene COMMAND test_binary_hygiene)
set_tests_properties(test_binary_hygiene PROPERTIES DEPENDS wddm-cuda-probe)

add_executable(test_gguf_planner tests/test_gguf_planner.cpp)
target_link_libraries(test_gguf_planner PRIVATE wddm_probe_core)
add_test(NAME test_gguf_planner COMMAND test_gguf_planner)
