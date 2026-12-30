#include "wddm_probe/cuda_dyn.hpp"

#include <string>

namespace wddm_probe {

namespace {

template <typename FnPtr>
bool load_symbol(HMODULE mod, const char* name, FnPtr& out) noexcept {
    out = reinterpret_cast<FnPtr>(GetProcAddress(mod, name));
    return out != nullptr;
}

} // namespace

CudaApi::~CudaApi() {
    unload();
}

bool CudaApi::load() {
    if (module != nullptr) {
        return true;
    }

    // Load exclusively from System32 to prevent DLL search-order hijacking.
    HMODULE h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) {
        return false;
    }

    bool ok = true;
    ok = ok && load_symbol(h, "cuInit", cuInit);
    ok = ok && load_symbol(h, "cuDriverGetVersion", cuDriverGetVersion);
    ok = ok && load_symbol(h, "cuDeviceGetCount", cuDeviceGetCount);
    ok = ok && load_symbol(h, "cuDeviceGet", cuDeviceGet);
    ok = ok && load_symbol(h, "cuDeviceGetName", cuDeviceGetName);
    ok = ok && load_symbol(h, "cuDeviceGetAttribute", cuDeviceGetAttribute);
    ok = ok && load_symbol(h, "cuDeviceTotalMem_v2", cuDeviceTotalMem_v2);
    ok = ok && load_symbol(h, "cuCtxCreate_v2", cuCtxCreate_v2);
    ok = ok && load_symbol(h, "cuCtxDestroy_v2", cuCtxDestroy_v2);
    ok = ok && load_symbol(h, "cuCtxSetCurrent", cuCtxSetCurrent);
    ok = ok && load_symbol(h, "cuCtxSynchronize", cuCtxSynchronize);
    ok = ok && load_symbol(h, "cuMemGetInfo_v2", cuMemGetInfo_v2);
    ok = ok && load_symbol(h, "cuMemAlloc_v2", cuMemAlloc_v2);
    ok = ok && load_symbol(h, "cuMemFree_v2", cuMemFree_v2);
    ok = ok && load_symbol(h, "cuMemAllocHost_v2", cuMemAllocHost_v2);
    ok = ok && load_symbol(h, "cuMemFreeHost", cuMemFreeHost);
    ok = ok && load_symbol(h, "cuMemcpyHtoD_v2", cuMemcpyHtoD_v2);
    ok = ok && load_symbol(h, "cuMemcpyDtoH_v2", cuMemcpyDtoH_v2);
    ok = ok && load_symbol(h, "cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync_v2);
    ok = ok && load_symbol(h, "cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync_v2);
    ok = ok && load_symbol(h, "cuStreamCreate", cuStreamCreate);
    ok = ok && load_symbol(h, "cuStreamDestroy_v2", cuStreamDestroy_v2);
    ok = ok && load_symbol(h, "cuStreamSynchronize", cuStreamSynchronize);
    ok = ok && load_symbol(h, "cuStreamWaitEvent", cuStreamWaitEvent);
    ok = ok && load_symbol(h, "cuEventCreate", cuEventCreate);
    ok = ok && load_symbol(h, "cuEventDestroy_v2", cuEventDestroy_v2);
    ok = ok && load_symbol(h, "cuEventRecord", cuEventRecord);
    ok = ok && load_symbol(h, "cuEventSynchronize", cuEventSynchronize);
    ok = ok && load_symbol(h, "cuEventElapsedTime", cuEventElapsedTime);
    ok = ok && load_symbol(h, "cuModuleLoadDataEx", cuModuleLoadDataEx);
    ok = ok && load_symbol(h, "cuModuleUnload", cuModuleUnload);
    ok = ok && load_symbol(h, "cuModuleGetFunction", cuModuleGetFunction);
    ok = ok && load_symbol(h, "cuLaunchKernel", cuLaunchKernel);

    // Optional helpers (loaded if present).
    (void)load_symbol(h, "cuDeviceGetLuid", cuDeviceGetLuid);
    (void)load_symbol(h, "cuDeviceGetPCIBusId", cuDeviceGetPCIBusId);
    (void)load_symbol(h, "cuGetErrorName", cuGetErrorName);
    (void)load_symbol(h, "cuGetErrorString", cuGetErrorString);

    if (!ok) {
        FreeLibrary(h);
        return false;
    }

    module = h;
    return true;
}

void CudaApi::unload() noexcept {
    if (module) {
        FreeLibrary(module);
        module = nullptr;
    }
}

std::string CudaApi::format_error(CUresult err) const {
    const char* name = nullptr;
    const char* desc = nullptr;
    if (cuGetErrorName) {
        (void)cuGetErrorName(err, &name);
    }
    if (cuGetErrorString) {
        (void)cuGetErrorString(err, &desc);
    }
    std::string out = "CUDA error " + std::to_string(err);
    if (name) {
        out += " (";
        out += name;
        out += ")";
    }
    if (desc) {
        out += ": ";
        out += desc;
    }
    return out;
}

} // namespace wddm_probe
