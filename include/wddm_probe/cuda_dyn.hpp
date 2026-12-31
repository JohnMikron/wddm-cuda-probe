#pragma once

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace wddm_probe {

// Minimal self-contained CUDA Driver API ABI definitions.
// Zero dependency on cuda.h, cuda.lib, or cudart.lib.
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = std::uint64_t;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using CUevent = struct CUevent_st*;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr CUresult CUDA_ERROR_OUT_OF_MEMORY = 2;
constexpr CUresult CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222;
constexpr CUresult CUDA_ERROR_NOT_SUPPORTED = 801;

constexpr unsigned int CU_CTX_SCHED_AUTO = 0x00u;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x01u;
constexpr unsigned int CU_EVENT_DEFAULT = 0x00u;
constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x02u;

enum CUdevice_attribute : int {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_INTEGRATED = 18,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34,
    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
};

enum CUjit_option : int {
    CU_JIT_INFO_LOG_BUFFER = 3,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
    CU_JIT_ERROR_LOG_BUFFER = 5,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
};

struct CudaApi {
    HMODULE module = nullptr;

    CUresult (*cuInit)(unsigned int flags) = nullptr;
    CUresult (*cuDriverGetVersion)(int* driver_version) = nullptr;
    CUresult (*cuDeviceGetCount)(int* count) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice* device, int ordinal) = nullptr;
    CUresult (*cuDeviceGetName)(char* name, int len, CUdevice dev) = nullptr;
    CUresult (*cuDeviceGetLuid)(char* luid, unsigned int* device_node_mask, CUdevice dev) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int* pi, CUdevice_attribute attrib, CUdevice dev) = nullptr;
    CUresult (*cuDeviceGetPCIBusId)(char* pci_bus_id, int len, CUdevice dev) = nullptr;
    CUresult (*cuDeviceTotalMem_v2)(std::size_t* bytes, CUdevice dev) = nullptr;

    CUresult (*cuCtxCreate_v2)(CUcontext* pctx, unsigned int flags, CUdevice dev) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext ctx) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext ctx) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;

    CUresult (*cuMemGetInfo_v2)(std::size_t* free_bytes, std::size_t* total_bytes) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr* dptr, std::size_t bytesize) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr dptr) = nullptr;
    CUresult (*cuMemAllocHost_v2)(void** pp, std::size_t bytesize) = nullptr;
    CUresult (*cuMemFreeHost)(void* p) = nullptr;

    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr dst_device, const void* src_host, std::size_t byte_count) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void* dst_host, CUdeviceptr src_device, std::size_t byte_count) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr dst_device, const void* src_host, std::size_t byte_count, CUstream stream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void* dst_host, CUdeviceptr src_device, std::size_t byte_count, CUstream stream) = nullptr;

    CUresult (*cuStreamCreate)(CUstream* ph_stream, unsigned int flags) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream h_stream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream h_stream) = nullptr;
    CUresult (*cuStreamWaitEvent)(CUstream h_stream, CUevent h_event, unsigned int flags) = nullptr;

    CUresult (*cuEventCreate)(CUevent* ph_event, unsigned int flags) = nullptr;
    CUresult (*cuEventDestroy_v2)(CUevent h_event) = nullptr;
    CUresult (*cuEventRecord)(CUevent h_event, CUstream h_stream) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent h_event) = nullptr;
    CUresult (*cuEventElapsedTime)(float* milliseconds, CUevent h_start, CUevent h_end) = nullptr;

    CUresult (*cuModuleLoadDataEx)(CUmodule* module, const void* image, unsigned int num_options,
                                   CUjit_option* options, void** option_values) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule hmod) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction* hfunc, CUmodule hmod, const char* name) = nullptr;

    CUresult (*cuLaunchKernel)(CUfunction f,
                               unsigned int grid_dim_x, unsigned int grid_dim_y, unsigned int grid_dim_z,
                               unsigned int block_dim_x, unsigned int block_dim_y, unsigned int block_dim_z,
                               unsigned int shared_mem_bytes, CUstream h_stream,
                               void** kernel_params, void** extra) = nullptr;

    CUresult (*cuGetErrorName)(CUresult error, const char** pstr) = nullptr;
    CUresult (*cuGetErrorString)(CUresult error, const char** pstr) = nullptr;

    bool loaded() const noexcept { return module != nullptr; }
    bool load();
    void unload() noexcept;
    std::string format_error(CUresult err) const;

    CudaApi() = default;
    ~CudaApi();
    CudaApi(const CudaApi&) = delete;
    CudaApi& operator=(const CudaApi&) = delete;
};

class UniqueCuContext {
public:
    UniqueCuContext() = default;
    UniqueCuContext(const CudaApi* api, CUcontext ctx) noexcept : api_(api), ctx_(ctx) {}
    ~UniqueCuContext() { reset(); }

    UniqueCuContext(const UniqueCuContext&) = delete;
    UniqueCuContext& operator=(const UniqueCuContext&) = delete;

    UniqueCuContext(UniqueCuContext&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), ctx_(std::exchange(other.ctx_, nullptr)) {}
    UniqueCuContext& operator=(UniqueCuContext&& other) noexcept {
        if (this != &other) {
            reset();
            api_ = std::exchange(other.api_, nullptr);
            ctx_ = std::exchange(other.ctx_, nullptr);
        }
        return *this;
    }

    CUcontext get() const noexcept { return ctx_; }
    explicit operator bool() const noexcept { return ctx_ != nullptr; }
    void reset() noexcept {
        if (api_ && api_->cuCtxDestroy_v2 && ctx_) {
            (void)api_->cuCtxDestroy_v2(ctx_);
        }
        api_ = nullptr;
        ctx_ = nullptr;
    }

private:
    const CudaApi* api_ = nullptr;
    CUcontext ctx_ = nullptr;
};

class UniqueCuModule {
public:
    UniqueCuModule() = default;
    UniqueCuModule(const CudaApi* api, CUmodule mod) noexcept : api_(api), mod_(mod) {}
    ~UniqueCuModule() { reset(); }

    UniqueCuModule(const UniqueCuModule&) = delete;
    UniqueCuModule& operator=(const UniqueCuModule&) = delete;

    UniqueCuModule(UniqueCuModule&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), mod_(std::exchange(other.mod_, nullptr)) {}
    UniqueCuModule& operator=(UniqueCuModule&& other) noexcept {
        if (this != &other) {
            reset();
            api_ = std::exchange(other.api_, nullptr);
            mod_ = std::exchange(other.mod_, nullptr);
        }
        return *this;
    }

    CUmodule get() const noexcept { return mod_; }
    explicit operator bool() const noexcept { return mod_ != nullptr; }
    void reset() noexcept {
        if (api_ && api_->cuModuleUnload && mod_) {
            (void)api_->cuModuleUnload(mod_);
        }
        api_ = nullptr;
        mod_ = nullptr;
    }

private:
    const CudaApi* api_ = nullptr;
    CUmodule mod_ = nullptr;
};

class UniqueCuMem {
public:
    UniqueCuMem() = default;
    UniqueCuMem(const CudaApi* api, CUdeviceptr ptr) noexcept : api_(api), ptr_(ptr) {}
    ~UniqueCuMem() { reset(); }

    UniqueCuMem(const UniqueCuMem&) = delete;
    UniqueCuMem& operator=(const UniqueCuMem&) = delete;

    UniqueCuMem(UniqueCuMem&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), ptr_(std::exchange(other.ptr_, 0)) {}
    UniqueCuMem& operator=(UniqueCuMem&& other) noexcept {
        if (this != &other) {
            reset();
            api_ = std::exchange(other.api_, nullptr);
            ptr_ = std::exchange(other.ptr_, 0);
        }
        return *this;
    }

    CUdeviceptr get() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != 0; }
    void reset() noexcept {
        if (api_ && api_->cuMemFree_v2 && ptr_) {
            (void)api_->cuMemFree_v2(ptr_);
        }
        api_ = nullptr;
        ptr_ = 0;
    }

private:
    const CudaApi* api_ = nullptr;
    CUdeviceptr ptr_ = 0;
};

class UniqueCuHostMem {
public:
    UniqueCuHostMem() = default;
    UniqueCuHostMem(const CudaApi* api, void* ptr) noexcept : api_(api), ptr_(ptr) {}
    ~UniqueCuHostMem() { reset(); }

    UniqueCuHostMem(const UniqueCuHostMem&) = delete;
    UniqueCuHostMem& operator=(const UniqueCuHostMem&) = delete;

    UniqueCuHostMem(UniqueCuHostMem&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), ptr_(std::exchange(other.ptr_, nullptr)) {}
    UniqueCuHostMem& operator=(UniqueCuHostMem&& other) noexcept {
        if (this != &other) {
            reset();
            api_ = std::exchange(other.api_, nullptr);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    void* get() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }
    void reset() noexcept {
        if (api_ && api_->cuMemFreeHost && ptr_) {
            (void)api_->cuMemFreeHost(ptr_);
        }
        api_ = nullptr;
        ptr_ = nullptr;
    }

private:
    const CudaApi* api_ = nullptr;
    void* ptr_ = nullptr;
};

class UniqueCuStream {
public:
    UniqueCuStream() = default;
    UniqueCuStream(const CudaApi* api, CUstream stream) noexcept : api_(api), stream_(stream) {}
    ~UniqueCuStream() { reset(); }

    UniqueCuStream(const UniqueCuStream&) = delete;
    UniqueCuStream& operator=(const UniqueCuStream&) = delete;

    UniqueCuStream(UniqueCuStream&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), stream_(std::exchange(other.stream_, nullptr)) {}
    UniqueCuStream& operator=(UniqueCuStream&& other) noexcept {
        if (this != &other) {
            reset();
            api_ = std::exchange(other.api_, nullptr);
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    CUstream get() const noexcept { return stream_; }
    explicit operator bool() const noexcept { return stream_ != nullptr; }
    void reset() noexcept {
        if (api_ && api_->cuStreamDestroy_v2 && stream_) {
            (void)api_->cuStreamDestroy_v2(stream_);
        }
        api_ = nullptr;
        stream_ = nullptr;
    }

private:
    const CudaApi* api_ = nullptr;
    CUstream stream_ = nullptr;
};

class UniqueCuEvent {
public:
    UniqueCuEvent() = default;
    UniqueCuEvent(const CudaApi* api, CUevent ev) noexcept : api_(api), ev_(ev) {}
    ~UniqueCuEvent() { reset(); }

    UniqueCuEvent(const UniqueCuEvent&) = delete;
    UniqueCuEvent& operator=(const UniqueCuEvent&) = delete;

    UniqueCuEvent(UniqueCuEvent&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), ev_(std::exchange(other.ev_, nullptr)) {}
    UniqueCuEvent& operator=(UniqueCuEvent&& other) noexcept {
        if (this != &other) {
            reset();
            api_ = std::exchange(other.api_, nullptr);
            ev_ = std::exchange(other.ev_, nullptr);
        }
        return *this;
    }

    CUevent get() const noexcept { return ev_; }
    explicit operator bool() const noexcept { return ev_ != nullptr; }
    void reset() noexcept {
        if (api_ && api_->cuEventDestroy_v2 && ev_) {
            (void)api_->cuEventDestroy_v2(ev_);
        }
        api_ = nullptr;
        ev_ = nullptr;
    }

private:
    const CudaApi* api_ = nullptr;
    CUevent ev_ = nullptr;
};

} // namespace wddm_probe
