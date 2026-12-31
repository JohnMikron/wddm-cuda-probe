#pragma once

namespace wddm_probe {

// Handwritten ASCII PTX targeting .version 7.0 / .target sm_50 / .address_size 64.
// Deliberately avoids nvcc-emitted PTX 8.x so nvcuda.dll JIT-compiles natively on
// every NVIDIA GPU from Maxwell/Pascal (sm_50/sm_61) through Blackwell (sm_120)
// without CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222).
inline constexpr const char* kProbePtxSource = R"ptx(
.version 7.0
.target sm_50
.address_size 64

// Cold-DRAM streaming read using cache-streaming (.cs) hint so large passes
// avoid evicting reusable L2 cache lines unnecessarily.
// Signature: void probe_bw_v4_u32_cs(const uint4* src, uint64_t num_vec4, uint32_t iters, uint32_t* sink)
.visible .entry probe_bw_v4_u32_cs(
    .param .u64 param_src,
    .param .u64 param_num_vec4,
    .param .u32 param_iters,
    .param .u64 param_sink
)
{
    .reg .pred  %p_loop_iter, %p_loop_idx, %p_t0, %p_hit, %p_sink;
    .reg .u32   %r_tid, %r_ntid, %r_ctaid, %r_nctaid, %r_iters, %r_iter;
    .reg .u32   %r_a0, %r_a1, %r_a2, %r_a3;
    .reg .u32   %r_v0, %r_v1, %r_v2, %r_v3;
    .reg .u32   %r_acc, %r_tmp;
    .reg .u64   %rd_src, %rd_num, %rd_sink, %rd_gid, %rd_tid, %rd_stride, %rd_idx, %rd_off, %rd_ptr;

    ld.param.u64 %rd_src,  [param_src];
    ld.param.u64 %rd_num,  [param_num_vec4];
    ld.param.u32 %r_iters, [param_iters];
    ld.param.u64 %rd_sink, [param_sink];

    mov.u32 %r_tid,    %tid.x;
    mov.u32 %r_ntid,   %ntid.x;
    mov.u32 %r_ctaid,  %ctaid.x;
    mov.u32 %r_nctaid, %nctaid.x;

    mul.wide.u32 %rd_gid,    %r_ctaid,  %r_ntid;
    cvt.u64.u32  %rd_tid,    %r_tid;
    add.u64      %rd_gid,    %rd_gid,   %rd_tid;
    mul.wide.u32 %rd_stride, %r_nctaid, %r_ntid;

    mov.u32 %r_a0, 0;
    mov.u32 %r_a1, 0;
    mov.u32 %r_a2, 0;
    mov.u32 %r_a3, 0;
    mov.u32 %r_iter, 0;

CS_OUTER:
    setp.lt.u32 %p_loop_iter, %r_iter, %r_iters;
    @!%p_loop_iter bra CS_DONE;

    mov.u64 %rd_idx, %rd_gid;

CS_INNER:
    setp.lt.u64 %p_loop_idx, %rd_idx, %rd_num;
    @!%p_loop_idx bra CS_NEXT_ITER;

    shl.b64 %rd_off, %rd_idx, 4;
    add.u64 %rd_ptr, %rd_src, %rd_off;
    ld.global.cs.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];

    xor.b32 %r_a0, %r_a0, %r_v0;
    add.u32 %r_a1, %r_a1, %r_v1;
    xor.b32 %r_a2, %r_a2, %r_v2;
    add.u32 %r_a3, %r_a3, %r_v3;

    add.u64 %rd_idx, %rd_idx, %rd_stride;
    bra CS_INNER;

CS_NEXT_ITER:
    add.u32 %r_iter, %r_iter, 1;
    bra CS_OUTER;

CS_DONE:
    xor.b32 %r_acc, %r_a0, %r_a1;
    xor.b32 %r_tmp, %r_a2, %r_a3;
    add.u32 %r_acc, %r_acc, %r_tmp;

    setp.eq.u64 %p_t0,   %rd_gid, 0;
    setp.eq.u32 %p_hit,  %r_acc, 0xdeadbeef;
    and.pred    %p_sink, %p_t0, %p_hit;
    @%p_sink st.global.u32 [%rd_sink], %r_acc;
    ret;
}

// L2-resident read using cache-global (.cg) hint: bypasses L1 completely and reads
// exclusively from L2 cache so sustained L2 bandwidth is measured without L1 hit inflation.
// Signature: void probe_bw_v4_u32_cg(const uint4* src, uint64_t num_vec4, uint32_t iters, uint32_t* sink)
.visible .entry probe_bw_v4_u32_cg(
    .param .u64 param_src,
    .param .u64 param_num_vec4,
    .param .u32 param_iters,
    .param .u64 param_sink
)
{
    .reg .pred  %p_loop_iter, %p_loop_idx, %p_t0, %p_hit, %p_sink;
    .reg .u32   %r_tid, %r_ntid, %r_ctaid, %r_nctaid, %r_iters, %r_iter;
    .reg .u32   %r_a0, %r_a1, %r_a2, %r_a3;
    .reg .u32   %r_v0, %r_v1, %r_v2, %r_v3;
    .reg .u32   %r_acc, %r_tmp;
    .reg .u64   %rd_src, %rd_num, %rd_sink, %rd_gid, %rd_tid, %rd_stride, %rd_idx, %rd_off, %rd_ptr;

    ld.param.u64 %rd_src,  [param_src];
    ld.param.u64 %rd_num,  [param_num_vec4];
    ld.param.u32 %r_iters, [param_iters];
    ld.param.u64 %rd_sink, [param_sink];

    mov.u32 %r_tid,    %tid.x;
    mov.u32 %r_ntid,   %ntid.x;
    mov.u32 %r_ctaid,  %ctaid.x;
    mov.u32 %r_nctaid, %nctaid.x;

    mul.wide.u32 %rd_gid,    %r_ctaid,  %r_ntid;
    cvt.u64.u32  %rd_tid,    %r_tid;
    add.u64      %rd_gid,    %rd_gid,   %rd_tid;
    mul.wide.u32 %rd_stride, %r_nctaid, %r_ntid;

    mov.u32 %r_a0, 0;
    mov.u32 %r_a1, 0;
    mov.u32 %r_a2, 0;
    mov.u32 %r_a3, 0;
    mov.u32 %r_iter, 0;

CG_OUTER:
    setp.lt.u32 %p_loop_iter, %r_iter, %r_iters;
    @!%p_loop_iter bra CG_DONE;

    mov.u64 %rd_idx, %rd_gid;

CG_INNER:
    setp.lt.u64 %p_loop_idx, %rd_idx, %rd_num;
    @!%p_loop_idx bra CG_NEXT_ITER;

    shl.b64 %rd_off, %rd_idx, 4;
    add.u64 %rd_ptr, %rd_src, %rd_off;
    ld.global.cg.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];

    xor.b32 %r_a0, %r_a0, %r_v0;
    add.u32 %r_a1, %r_a1, %r_v1;
    xor.b32 %r_a2, %r_a2, %r_v2;
    add.u32 %r_a3, %r_a3, %r_v3;

    add.u64 %rd_idx, %rd_idx, %rd_stride;
    bra CG_INNER;

CG_NEXT_ITER:
    add.u32 %r_iter, %r_iter, 1;
    bra CG_OUTER;

CG_DONE:
    xor.b32 %r_acc, %r_a0, %r_a1;
    xor.b32 %r_tmp, %r_a2, %r_a3;
    add.u32 %r_acc, %r_acc, %r_tmp;

    setp.eq.u64 %p_t0,   %rd_gid, 0;
    setp.eq.u32 %p_hit,  %r_acc, 0xdeadbeef;
    and.pred    %p_sink, %p_t0, %p_hit;
    @%p_sink st.global.u32 [%rd_sink], %r_acc;
    ret;
}

// Pure register-bound FMA compute kernel for the async copy vs compute overlap test.
// Avoids DRAM/PCIe bandwidth contention so concurrent DMA can overlap cleanly when HAGS is active.
// Signature: void probe_spin_fma(uint32_t fma_iters, uint32_t* sink)
.visible .entry probe_spin_fma(
    .param .u32 param_fma_iters,
    .param .u64 param_sink
)
{
    .reg .pred %p_loop, %p_t0, %p_hit, %p_sink;
    .reg .u32  %r_iters, %r_i, %r_tid, %r_ctaid, %r_acc;
    .reg .u64  %rd_sink;
    .reg .f32  %f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7;
    .reg .f32  %fa, %fb, %fsum0, %fsum1, %fsum;

    ld.param.u32 %r_iters, [param_fma_iters];
    ld.param.u64 %rd_sink, [param_sink];

    mov.u32 %r_tid,   %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;

    mov.f32 %f0, 0f3f800000; // 1.0f
    mov.f32 %f1, 0f3f8147ae; // 1.01f
    mov.f32 %f2, 0f3f828f5c; // 1.02f
    mov.f32 %f3, 0f3f83d70a; // 1.03f
    mov.f32 %f4, 0f3f851eb8; // 1.04f
    mov.f32 %f5, 0f3f866666; // 1.05f
    mov.f32 %f6, 0f3f87ae14; // 1.06f
    mov.f32 %f7, 0f3f88f5c3; // 1.07f
    mov.f32 %fa, 0f3f7fbe77; // 0.999f
    mov.f32 %fb, 0f3c23d70a; // 0.01f

    mov.u32 %r_i, 0;

FMA_LOOP:
    setp.lt.u32 %p_loop, %r_i, %r_iters;
    @!%p_loop bra FMA_DONE;

    fma.rn.f32 %f0, %f0, %fa, %fb;
    fma.rn.f32 %f1, %f1, %fa, %fb;
    fma.rn.f32 %f2, %f2, %fa, %fb;
    fma.rn.f32 %f3, %f3, %fa, %fb;
    fma.rn.f32 %f4, %f4, %fa, %fb;
    fma.rn.f32 %f5, %f5, %fa, %fb;
    fma.rn.f32 %f6, %f6, %fa, %fb;
    fma.rn.f32 %f7, %f7, %fa, %fb;

    fma.rn.f32 %f0, %f0, %fa, %fb;
    fma.rn.f32 %f1, %f1, %fa, %fb;
    fma.rn.f32 %f2, %f2, %fa, %fb;
    fma.rn.f32 %f3, %f3, %fa, %fb;
    fma.rn.f32 %f4, %f4, %fa, %fb;
    fma.rn.f32 %f5, %f5, %fa, %fb;
    fma.rn.f32 %f6, %f6, %fa, %fb;
    fma.rn.f32 %f7, %f7, %fa, %fb;

    add.u32 %r_i, %r_i, 1;
    bra FMA_LOOP;

FMA_DONE:
    add.f32 %fsum0, %f0, %f1;
    add.f32 %fsum1, %f2, %f3;
    add.f32 %fsum0, %fsum0, %f4;
    add.f32 %fsum1, %fsum1, %f5;
    add.f32 %fsum0, %fsum0, %f6;
    add.f32 %fsum1, %fsum1, %f7;
    add.f32 %fsum,  %fsum0, %fsum1;
    mov.b32 %r_acc, %fsum;

    setp.eq.u32 %p_t0,   %r_tid, 0;
    setp.eq.u32 %p_hit,  %r_acc, 0xdeadbeef;
    and.pred    %p_sink, %p_t0, %p_hit;
    @%p_sink st.global.u32 [%rd_sink], %r_acc;
    ret;
}
)ptx";

} // namespace wddm_probe
