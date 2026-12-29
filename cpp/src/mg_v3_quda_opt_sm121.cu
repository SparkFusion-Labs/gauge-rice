// mg_v3_quda_opt_sm121.cu — EXP17/EXP18: QUDA-Borrowed Blackwell sm_121a High-Throughput 2-Level MG Engine (v3.3)
//
// Supports full reduced-precision hierarchy inside the preconditioner while keeping outer Krylov EXACT FP32/FP64:
//   - link_prec:   0 = FP16 (100 MB), 1 = FP8 E4M3 (50 MB), 2 = NVFP4 E2M1 (25 MB)
//   - spinor_prec: 0 = FP16 (50 MB),  1 = INT8-QUARTER w/ per-site scale (27 MB, L2-resident!), 2 = FP8 E4M3 (25 MB)
//   - P_prec:      0 = FP16 (301 MB), 1 = FP8 E4M3 (150 MB), 2 = NVFP4 E2M1 (75 MB)
//   - Coarse:      Coalesced SoA Dc_f16 (9, Nc, Nc, Nb) + Zero-Memset CUDA-Graph Coarse BiCGstab (~1.1 ms!)
//   - Outer:       100% EO-coalesced FP32 D + float4 vectorized BLAS + in-place r + exact true-residual check!

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <mutex>
#include <vector>

namespace {

struct cf32 {
    float r, i;
    __device__ __forceinline__ cf32() : r(0.f), i(0.f) {}
    __device__ __forceinline__ cf32(float rr, float ii) : r(rr), i(ii) {}
    __device__ __forceinline__ cf32(float2 f) : r(f.x), i(f.y) {}
    __device__ __forceinline__ float2 to_f2() const { return make_float2(r, i); }
};

__device__ __forceinline__ cf32 cadd(cf32 a, cf32 b) { return cf32(a.r + b.r, a.i + b.i); }
__device__ __forceinline__ cf32 cscale(cf32 a, float s) { return cf32(a.r * s, a.i * s); }
__device__ __forceinline__ cf32 mul_i(cf32 a, float s) { return cf32(-s * a.i, s * a.r); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}

// ---- Blackwell sm_121a Native FP8 E4M3 & NVFP4 E2M1 & INT8 Pack/Unpack ----
__device__ __forceinline__ uint16_t pack_e4m3x2(float lo, float hi) {
    uint16_t s;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(s) : "f"(lo), "f"(hi));
    return s;
}
__device__ __forceinline__ float2 unpack_e4m3x2(uint16_t s) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s));
    return __half22float2(*reinterpret_cast<const half2*>(&h2));
}
__device__ __forceinline__ uint32_t pack_e4m3x4(cf32 a, cf32 b, float sc) {
    uint16_t lo = pack_e4m3x2(a.r * sc, a.i * sc);
    uint16_t hi = pack_e4m3x2(b.r * sc, b.i * sc);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void unpack_e4m3x4(uint32_t w, float inv_sc, cf32& a, cf32& b) {
    float2 fa = unpack_e4m3x2((uint16_t)(w & 0xFFFFu));
    float2 fb = unpack_e4m3x2((uint16_t)(w >> 16));
    a = cf32(fa.x * inv_sc, fa.y * inv_sc);
    b = cf32(fb.x * inv_sc, fb.y * inv_sc);
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float lo, float hi) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest);
}
__device__ __forceinline__ float2 unpack_e2m1x2(uint8_t b) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const half2*>(&hr));
}
__device__ __forceinline__ uint16_t pack_e2m1x4(cf32 a, cf32 b, float sc) {
    uint8_t lo = pack_e2m1x2(a.r * sc, a.i * sc);
    uint8_t hi = pack_e2m1x2(b.r * sc, b.i * sc);
    return (uint16_t)lo | ((uint16_t)hi << 8);
}
__device__ __forceinline__ void unpack_e2m1x4(uint16_t w, float inv_sc, cf32& a, cf32& b) {
    float2 fa = unpack_e2m1x2((uint8_t)(w & 0xFFu));
    float2 fb = unpack_e2m1x2((uint8_t)(w >> 8));
    a = cf32(fa.x * inv_sc, fa.y * inv_sc);
    b = cf32(fb.x * inv_sc, fb.y * inv_sc);
}

__device__ __forceinline__ uint32_t pack_i8x4(cf32 a, cf32 b, float inv_sc) {
    auto q = [&](float v) -> uint32_t {
        int iv = __float2int_rn(fminf(fmaxf(v * inv_sc, -127.f), 127.f));
        return (uint32_t)((uint8_t)(int8_t)iv);
    };
    return q(a.r) | (q(a.i) << 8) | (q(b.r) << 16) | (q(b.i) << 24);
}
__device__ __forceinline__ void unpack_i8x4(uint32_t w, float sc, cf32& a, cf32& b) {
    a.r = (float)(int8_t)(w & 0xFFu) * sc;
    a.i = (float)(int8_t)((w >> 8) & 0xFFu) * sc;
    b.r = (float)(int8_t)((w >> 16) & 0xFFu) * sc;
    b.i = (float)(int8_t)((w >> 24) & 0xFFu) * sc;
}

__device__ __forceinline__ uint32_t pack_h2_u32(float r, float i) {
    half2 h = __float22half2_rn(make_float2(r, i));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ cf32 unpack_u32_h2(uint32_t u) {
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
    return cf32(f.x, f.y);
}

__device__ __forceinline__ void recon12_su3(const cf32 r01[6], cf32 U[9]) {
    #pragma unroll
    for (int k = 0; k < 6; ++k) U[k] = r01[k];
    auto cc = [](cf32 a1, cf32 b2, cf32 a2, cf32 b1) -> cf32 {
        float rr = fmaf(a1.r, b2.r, fmaf(-a1.i, b2.i, fmaf(-a2.r, b1.r, a2.i * b1.i)));
        float ii = fmaf(a1.r, b2.i, fmaf( a1.i, b2.r, fmaf(-a2.r, b1.i, -a2.i * b1.r)));
        return cf32(rr, -ii);
    };
    U[6] = cc(U[1], U[5], U[2], U[4]);
    U[7] = cc(U[2], U[3], U[0], U[5]);
    U[8] = cc(U[0], U[4], U[1], U[3]);
}

__device__ __forceinline__ void mat3_vec(const cf32 U[9], const cf32 v[3], cf32 out[3]) {
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        float rr = 0.f, ii = 0.f;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            cf32 u = U[a * 3 + b];
            rr = fmaf(u.r, v[b].r, fmaf(-u.i, v[b].i, rr));
            ii = fmaf(u.r, v[b].i, fmaf( u.i, v[b].r, ii));
        }
        out[a] = cf32(rr, ii);
    }
}

__device__ __forceinline__ void mat3dag_vec(const cf32 U[9], const cf32 v[3], cf32 out[3]) {
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        float rr = 0.f, ii = 0.f;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            cf32 u = U[b * 3 + a];
            rr = fmaf(u.r, v[b].r, fmaf( u.i, v[b].i, rr));
            ii = fmaf(u.r, v[b].i, fmaf(-u.i, v[b].r, ii));
        }
        out[a] = cf32(rr, ii);
    }
}

__device__ __forceinline__ void project_spin(int mu, float s, const cf32 p[4][3], cf32 h0[3], cf32 h1[3]) {
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (mu == 0) {
            h0[c] = cf32(p[0][c].r + s * p[3][c].i, p[0][c].i - s * p[3][c].r);
            h1[c] = cf32(p[1][c].r + s * p[2][c].i, p[1][c].i - s * p[2][c].r);
        } else if (mu == 1) {
            h0[c] = cf32(p[0][c].r - s * p[3][c].r, p[0][c].i - s * p[3][c].i);
            h1[c] = cf32(p[1][c].r + s * p[2][c].r, p[1][c].i + s * p[2][c].i);
        } else if (mu == 2) {
            h0[c] = cf32(p[0][c].r + s * p[2][c].i, p[0][c].i - s * p[2][c].r);
            h1[c] = cf32(p[1][c].r - s * p[3][c].i, p[1][c].i + s * p[3][c].r);
        } else {
            h0[c] = cf32(p[0][c].r - s * p[2][c].r, p[0][c].i - s * p[2][c].i);
            h1[c] = cf32(p[1][c].r - s * p[3][c].r, p[1][c].i - s * p[3][c].i);
        }
    }
}

__device__ __forceinline__ void accum_reconstruct(int mu, float s, const cf32 y0[3], const cf32 y1[3], cf32 acc[4][3]) {
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        acc[0][c] = cadd(acc[0][c], y0[c]);
        acc[1][c] = cadd(acc[1][c], y1[c]);
        if (mu == 0) {
            acc[2][c] = cadd(acc[2][c], mul_i(y1[c], s));
            acc[3][c] = cadd(acc[3][c], mul_i(y0[c], s));
        } else if (mu == 1) {
            acc[2][c] = cadd(acc[2][c], cscale(y1[c],  s));
            acc[3][c] = cadd(acc[3][c], cscale(y0[c], -s));
        } else if (mu == 2) {
            acc[2][c] = cadd(acc[2][c], mul_i(y0[c],  s));
            acc[3][c] = cadd(acc[3][c], mul_i(y1[c], -s));
        } else {
            acc[2][c] = cadd(acc[2][c], cscale(y0[c], -s));
            acc[3][c] = cadd(acc[3][c], cscale(y1[c], -s));
        }
    }
}

__device__ __forceinline__ void block_local_to_eo(int bid, int loc, int L, int& parity, int& cb) {
    const int Lb = L >> 2;
    int tmp = bid;
    int bx = tmp % Lb; tmp /= Lb; int by = tmp % Lb; tmp /= Lb;
    int bz = tmp % Lb; int bt = tmp / Lb;
    int dx = loc & 3, dy = (loc >> 2) & 3, dz = (loc >> 4) & 3, dt = (loc >> 6) & 3;
    int site = (((bt * 4 + dt) * L + (bz * 4 + dz)) * L + (by * 4 + dy)) * L + (bx * 4 + dx);
    parity = (dt + dz + dy + dx) & 1;
    cb = site >> 1;
}

// ============================================================================
// EO Checkerboard Spinor Load/Store Helpers
//   SPIN_PREC == 0 (FP16):         (2, 3, Vh) uint4 (48 B/site = 25.2 MB/parity)
//   SPIN_PREC == 1 (INT8-QUARTER): (2, 3, Vh) uint2 + (2, Vh) __half scale at byte offset 24*V (26 B/site = 13.6 MB/parity!)
//   SPIN_PREC == 2 (FP8 E4M3):     (2, 3, Vh) uint2 (24 B/site = 12.6 MB/parity)
// ============================================================================
template <int SPIN_PREC>
__device__ __forceinline__ void load_spinor_eo_sm(const void* __restrict__ buf, int parity, int cb, int Vh, cf32 p[4][3]) {
    size_t base = (size_t)parity * 3 * Vh + cb;
    if constexpr (SPIN_PREC == 1) {
        const uint2* b8 = (const uint2*)buf;
        const __half* s_arr = (const __half*)((const uint8_t*)buf + (size_t)48 * Vh); // offset 24*V = 48*Vh!
        float sc = __half2float(__ldg(&s_arr[(size_t)parity * Vh + cb]));
        uint2 q0 = __ldg(&b8[base]);
        uint2 q1 = __ldg(&b8[base + (size_t)Vh]);
        uint2 q2 = __ldg(&b8[base + (size_t)2 * Vh]);
        unpack_i8x4(q0.x, sc, p[0][0], p[0][1]);
        unpack_i8x4(q0.y, sc, p[0][2], p[1][0]);
        unpack_i8x4(q1.x, sc, p[1][1], p[1][2]);
        unpack_i8x4(q1.y, sc, p[2][0], p[2][1]);
        unpack_i8x4(q2.x, sc, p[2][2], p[3][0]);
        unpack_i8x4(q2.y, sc, p[3][1], p[3][2]);
    } else if constexpr (SPIN_PREC == 2) {
        const uint2* b8 = (const uint2*)buf;
        constexpr float inv16 = 1.0f / 16.0f;
        uint2 q0 = __ldg(&b8[base]);
        uint2 q1 = __ldg(&b8[base + (size_t)Vh]);
        uint2 q2 = __ldg(&b8[base + (size_t)2 * Vh]);
        unpack_e4m3x4(q0.x, inv16, p[0][0], p[0][1]);
        unpack_e4m3x4(q0.y, inv16, p[0][2], p[1][0]);
        unpack_e4m3x4(q1.x, inv16, p[1][1], p[1][2]);
        unpack_e4m3x4(q1.y, inv16, p[2][0], p[2][1]);
        unpack_e4m3x4(q2.x, inv16, p[2][2], p[3][0]);
        unpack_e4m3x4(q2.y, inv16, p[3][1], p[3][2]);
    } else {
        const uint4* bh = (const uint4*)buf;
        uint4 q0 = __ldg(&bh[base]);
        uint4 q1 = __ldg(&bh[base + (size_t)Vh]);
        uint4 q2 = __ldg(&bh[base + (size_t)2 * Vh]);
        p[0][0] = unpack_u32_h2(q0.x); p[0][1] = unpack_u32_h2(q0.y); p[0][2] = unpack_u32_h2(q0.z); p[1][0] = unpack_u32_h2(q0.w);
        p[1][1] = unpack_u32_h2(q1.x); p[1][2] = unpack_u32_h2(q1.y); p[2][0] = unpack_u32_h2(q1.z); p[2][1] = unpack_u32_h2(q1.w);
        p[2][2] = unpack_u32_h2(q2.x); p[3][0] = unpack_u32_h2(q2.y); p[3][1] = unpack_u32_h2(q2.z); p[3][2] = unpack_u32_h2(q2.w);
    }
}

template <int SPIN_PREC>
__device__ __forceinline__ void store_spinor_eo_sm(void* __restrict__ buf, int parity, int cb, int Vh, const cf32 p[4][3]) {
    size_t base = (size_t)parity * 3 * Vh + cb;
    if constexpr (SPIN_PREC == 1) {
        float mx = 0.f;
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                mx = fmaxf(mx, fmaxf(fabsf(p[s][c].r), fabsf(p[s][c].i)));
        float sc = fmaxf(mx * (1.0f / 127.0f), 1e-7f);
        float inv_sc = 1.0f / sc;
        uint2* b8 = (uint2*)buf;
        __half* s_arr = (__half*)((uint8_t*)buf + (size_t)48 * Vh);
        s_arr[(size_t)parity * Vh + cb] = __float2half(sc);
        b8[base]                  = make_uint2(pack_i8x4(p[0][0], p[0][1], inv_sc), pack_i8x4(p[0][2], p[1][0], inv_sc));
        b8[base + (size_t)Vh]     = make_uint2(pack_i8x4(p[1][1], p[1][2], inv_sc), pack_i8x4(p[2][0], p[2][1], inv_sc));
        b8[base + (size_t)2 * Vh] = make_uint2(pack_i8x4(p[2][2], p[3][0], inv_sc), pack_i8x4(p[3][1], p[3][2], inv_sc));
    } else if constexpr (SPIN_PREC == 2) {
        uint2* b8 = (uint2*)buf;
        b8[base]                  = make_uint2(pack_e4m3x4(p[0][0], p[0][1], 16.f), pack_e4m3x4(p[0][2], p[1][0], 16.f));
        b8[base + (size_t)Vh]     = make_uint2(pack_e4m3x4(p[1][1], p[1][2], 16.f), pack_e4m3x4(p[2][0], p[2][1], 16.f));
        b8[base + (size_t)2 * Vh] = make_uint2(pack_e4m3x4(p[2][2], p[3][0], 16.f), pack_e4m3x4(p[3][1], p[3][2], 16.f));
    } else {
        uint4* bh = (uint4*)buf;
        bh[base]                  = make_uint4(pack_h2_u32(p[0][0].r, p[0][0].i), pack_h2_u32(p[0][1].r, p[0][1].i),
                                               pack_h2_u32(p[0][2].r, p[0][2].i), pack_h2_u32(p[1][0].r, p[1][0].i));
        bh[base + (size_t)Vh]     = make_uint4(pack_h2_u32(p[1][1].r, p[1][1].i), pack_h2_u32(p[1][2].r, p[1][2].i),
                                               pack_h2_u32(p[2][0].r, p[2][0].i), pack_h2_u32(p[2][1].r, p[2][1].i));
        bh[base + (size_t)2 * Vh] = make_uint4(pack_h2_u32(p[2][2].r, p[2][2].i), pack_h2_u32(p[3][0].r, p[3][0].i),
                                               pack_h2_u32(p[3][1].r, p[3][1].i), pack_h2_u32(p[3][2].r, p[3][2].i));
    }
}

__device__ __forceinline__ void load_spinor_eo_f32(const float2* __restrict__ buf, int parity, int cb, int Vh, cf32 p[4][3]) {
    size_t base = (size_t)parity * 12 * Vh + cb;
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp)
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            p[sp][c] = cf32(__ldg(&buf[base + (size_t)(sp * 3 + c) * Vh]));
}

// LINK_PREC: 0 = FP16 (uint2, 24B), 1 = FP8 E4M3 (uint32_t, 12B), 2 = NVFP4 E2M1 (uint16_t, 6B!)
template <int LINK_PREC>
__device__ __forceinline__ void load_link_eo(const void* __restrict__ U_v, int parity, int mu, int cb, int Vh, cf32 U[9]) {
    cf32 r[6];
    size_t base = ((size_t)parity * 4 + mu) * 3 * Vh + cb;
    if constexpr (LINK_PREC == 2) {
        const uint16_t* U4 = (const uint16_t*)U_v;
        constexpr float inv6 = 1.0f / 6.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            uint16_t w = __ldg(&U4[base + (size_t)k * Vh]);
            unpack_e2m1x4(w, inv6, r[2*k], r[2*k+1]);
        }
    } else if constexpr (LINK_PREC == 1) {
        const uint32_t* U8 = (const uint32_t*)U_v;
        constexpr float inv256 = 1.0f / 256.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            uint32_t w = __ldg(&U8[base + (size_t)k * Vh]);
            unpack_e4m3x4(w, inv256, r[2*k], r[2*k+1]);
        }
    } else {
        const uint2* Uh = (const uint2*)U_v;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            uint2 w = __ldg(&Uh[base + (size_t)k * Vh]);
            r[2*k]   = unpack_u32_h2(w.x);
            r[2*k+1] = unpack_u32_h2(w.y);
        }
    }
    recon12_su3(r, U);
}

__device__ __forceinline__ void load_link_eo_f32(const float2* __restrict__ U_eo_f32, int parity, int mu, int cb, int Vh, cf32 U[9]) {
    cf32 r[6];
    size_t base = ((size_t)parity * 4 + mu) * 6 * Vh + cb;
    #pragma unroll
    for (int k = 0; k < 6; ++k) r[k] = cf32(__ldg(&U_eo_f32[base + (size_t)k * Vh]));
    recon12_su3(r, U);
}

// ============================================================================
// 1. Pack Gauge -> EO (FP32, FP16, FP8, NVFP4) & Spinor LEX <-> EO
// ============================================================================
__global__ void pack_gauge_f32_to_eo_k(
    const float2* __restrict__ U_f32,
    float2*       __restrict__ U_eo_f32,
    uint2*        __restrict__ U_eo_h,
    uint32_t*     __restrict__ U_eo_f8,
    uint16_t*     __restrict__ U_eo_f4,
    int L
) {
    const int V = L * L * L * L, Vh = V >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V) return;
    int tmp = idx;
    int x = tmp % L; tmp /= L; int y = tmp % L; tmp /= L;
    int z = tmp % L; int t = tmp / L;
    int parity = (t + z + y + x) & 1;
    int cb = idx >> 1;

    for (int mu = 0; mu < 4; ++mu) {
        size_t in_b    = (size_t)mu * 6 * V + idx;
        size_t out_f32 = ((size_t)parity * 4 + mu) * 6 * Vh + cb;
        size_t out_b   = ((size_t)parity * 4 + mu) * 3 * Vh + cb;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float2 a = U_f32[in_b + (size_t)(2*k) * V];
            float2 b = U_f32[in_b + (size_t)(2*k + 1) * V];
            if (U_eo_f32) {
                U_eo_f32[out_f32 + (size_t)(2*k) * Vh]     = a;
                U_eo_f32[out_f32 + (size_t)(2*k + 1) * Vh] = b;
            }
            if (U_eo_h) {
                U_eo_h[out_b + (size_t)k * Vh] = make_uint2(pack_h2_u32(a.x, a.y), pack_h2_u32(b.x, b.y));
            }
            if (U_eo_f8) {
                U_eo_f8[out_b + (size_t)k * Vh] = pack_e4m3x4(cf32(a), cf32(b), 256.f);
            }
            if (U_eo_f4) {
                U_eo_f4[out_b + (size_t)k * Vh] = pack_e2m1x4(cf32(a), cf32(b), 6.0f);
            }
        }
    }
}

__global__ void spinor_lex_to_eo_k(const float2* __restrict__ lex_in, float2* __restrict__ eo_out, int L) {
    const int V = L * L * L * L, Vh = V >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V) return;
    int tmp = idx;
    int x = tmp % L; tmp /= L; int y = tmp % L; tmp /= L;
    int z = tmp % L; int t = tmp / L;
    int parity = (t + z + y + x) & 1;
    int cb = idx >> 1;
    size_t ob = (size_t)parity * 12 * Vh + cb;
    #pragma unroll
    for (int sc = 0; sc < 12; ++sc) eo_out[ob + (size_t)sc * Vh] = lex_in[(size_t)sc * V + idx];
}

__global__ void spinor_eo_to_lex_k(const float2* __restrict__ eo_in, float2* __restrict__ lex_out, int L) {
    const int V = L * L * L * L, Vh = V >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V) return;
    int tmp = idx;
    int x = tmp % L; tmp /= L; int y = tmp % L; tmp /= L;
    int z = tmp % L; int t = tmp / L;
    int parity = (t + z + y + x) & 1;
    int cb = idx >> 1;
    size_t ib = (size_t)parity * 12 * Vh + cb;
    #pragma unroll
    for (int sc = 0; sc < 12; ++sc) lex_out[(size_t)sc * V + idx] = eo_in[ib + (size_t)sc * Vh];
}

// ============================================================================
// 2. Pack P_h_soa -> FP8 E4M3 (150 MB) & NVFP4 E2M1 (75 MB) + Transpose Dc -> SoA
// ============================================================================
__global__ void pack_P_h_to_fp8_fp4_k(
    const half2* __restrict__ P_h,
    uint32_t*    __restrict__ P_fp8_u32,
    float*       __restrict__ P_scale_fp8,
    uint16_t*    __restrict__ P_fp4_u16,
    float*       __restrict__ P_scale_fp4,
    int Nb, int Nc
) {
    const int bc = blockIdx.x, loc = threadIdx.x;
    const int lane = loc & 31, wid = loc >> 5;
    size_t in_base = (size_t)bc * 6 * 256 + loc;

    float2 v[6];
    float mx = 0.f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        v[j] = __half22float2(P_h[in_base + (size_t)j * 256]);
        mx = fmaxf(mx, fmaxf(fabsf(v[j].x), fabsf(v[j].y)));
    }
    mx = warp_max(mx);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? sm[lane] : 0.f;
        for (int d = 4; d > 0; d >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffffffff, bm, d));
        if (lane == 0) sm[0] = bm;
    }
    __syncthreads();
    float bmax = sm[0];
    float sc8 = (bmax > 1e-12f) ? (bmax / 240.0f) : 1.0f;
    float inv8 = 1.0f / sc8;
    float sc4 = (bmax > 1e-12f) ? (bmax / 6.0f) : 1.0f;
    float inv4 = 1.0f / sc4;
    if (loc == 0) {
        if (P_scale_fp8) P_scale_fp8[bc] = sc8 * 0.0625f;
        if (P_scale_fp4) P_scale_fp4[bc] = sc4 * 0.0625f;
    }

    size_t out_base = (size_t)bc * 3 * 256 + loc;
    #pragma unroll
    for (int j2 = 0; j2 < 3; ++j2) {
        if (P_fp8_u32) {
            P_fp8_u32[out_base + (size_t)j2 * 256] = pack_e4m3x4(cf32(v[2*j2]), cf32(v[2*j2+1]), inv8);
        }
        if (P_fp4_u16) {
            P_fp4_u16[out_base + (size_t)j2 * 256] = pack_e2m1x4(cf32(v[2*j2]), cf32(v[2*j2+1]), inv4);
        }
    }
}

__global__ void transpose_Dc_to_soa_k(const half2* __restrict__ Dc_aos, half2* __restrict__ Dc_soa_f16, int Nb, int Nc) {
    size_t total = (size_t)Nb * 9 * Nc * Nc;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int col = tid % Nc; size_t t = tid / Nc;
    int row = t % Nc;   t /= Nc;
    int d   = t % 9;
    int bid = t / 9;
    Dc_soa_f16[(((size_t)d * Nc + row) * Nc + col) * Nb + bid] = Dc_aos[tid];
}

// ============================================================================
// 3. EO-Aware Fused Restrict (+ ||r_in||^2!) & Prolong (P_PREC: 0=FP16, 1=FP8, 2=NVFP4!)
// ============================================================================
template <int P_PREC>
__global__ void restrict_4x4_eo_v3_k(
    const void*   __restrict__ P_v,
    const float*  __restrict__ P_scale_eff,
    const float2* __restrict__ x_eo,
    float2*       __restrict__ yc_soa,
    float*        __restrict__ out_r2,
    int L, int K_ch
) {
    const int bid = blockIdx.x, loc = threadIdx.x, V = L * L * L * L, Vh = V >> 1, Nc = 2 * K_ch;
    const int Lb = L >> 2, Nb = Lb * Lb * Lb * Lb;
    int parity, cb;
    block_local_to_eo(bid, loc, L, parity, cb);
    size_t xbase = (size_t)parity * 12 * Vh + cb;

    cf32 x12[12];
    float r2 = 0.f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        float2 xv = __ldg(&x_eo[xbase + (size_t)j * Vh]);
        x12[j] = cf32(xv);
        r2 = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, r2));
    }

    __shared__ float s_re0[8], s_im0[8], s_re1[8], s_im1[8];
    int lane = loc & 31, wid = loc >> 5;

    if (out_r2) {
        r2 = warp_sum(r2);
        if (lane == 0) s_re0[wid] = r2;
        __syncthreads();
        if (wid == 0) {
            float b2 = (lane < 8) ? s_re0[lane] : 0.f;
            for (int d = 4; d > 0; d >>= 1) b2 += __shfl_down_sync(0xffffffff, b2, d);
            if (lane == 0) atomicAdd(out_r2, b2);
        }
        __syncthreads();
    }

    for (int k = 0; k < K_ch; ++k) {
        int c0 = k, c1 = k + K_ch;
        float rr0 = 0.f, ii0 = 0.f, rr1 = 0.f, ii1 = 0.f;
        if constexpr (P_PREC == 2) {
            const uint16_t* P4 = (const uint16_t*)P_v;
            size_t kb0 = ((size_t)bid * Nc + c0) * 3 * 256 + loc;
            size_t kb1 = ((size_t)bid * Nc + c1) * 3 * 256 + loc;
            #pragma unroll
            for (int j2 = 0; j2 < 3; ++j2) {
                uint16_t w0 = __ldg(&P4[kb0 + (size_t)j2 * 256]);
                cf32 p0, p1; unpack_e2m1x4(w0, 1.0f, p0, p1);
                cf32 a0 = x12[2*j2], a1 = x12[2*j2 + 1];
                rr0 = fmaf(p0.r, a0.r, fmaf( p0.i, a0.i, rr0));
                ii0 = fmaf(p0.r, a0.i, fmaf(-p0.i, a0.r, ii0));
                rr0 = fmaf(p1.r, a1.r, fmaf( p1.i, a1.i, rr0));
                ii0 = fmaf(p1.r, a1.i, fmaf(-p1.i, a1.r, ii0));

                uint16_t w1 = __ldg(&P4[kb1 + (size_t)j2 * 256]);
                cf32 q0, q1; unpack_e2m1x4(w1, 1.0f, q0, q1);
                cf32 b0 = x12[6 + 2*j2], b1 = x12[6 + 2*j2 + 1];
                rr1 = fmaf(q0.r, b0.r, fmaf( q0.i, b0.i, rr1));
                ii1 = fmaf(q0.r, b0.i, fmaf(-q0.i, b0.r, ii1));
                rr1 = fmaf(q1.r, b1.r, fmaf( q1.i, b1.i, rr1));
                ii1 = fmaf(q1.r, b1.i, fmaf(-q1.i, b1.r, ii1));
            }
        } else if constexpr (P_PREC == 1) {
            const uint32_t* P8 = (const uint32_t*)P_v;
            size_t kb0 = ((size_t)bid * Nc + c0) * 3 * 256 + loc;
            size_t kb1 = ((size_t)bid * Nc + c1) * 3 * 256 + loc;
            #pragma unroll
            for (int j2 = 0; j2 < 3; ++j2) {
                uint32_t w0 = __ldg(&P8[kb0 + (size_t)j2 * 256]);
                cf32 p0, p1; unpack_e4m3x4(w0, 1.0f, p0, p1);
                cf32 a0 = x12[2*j2], a1 = x12[2*j2 + 1];
                rr0 = fmaf(p0.r, a0.r, fmaf( p0.i, a0.i, rr0));
                ii0 = fmaf(p0.r, a0.i, fmaf(-p0.i, a0.r, ii0));
                rr0 = fmaf(p1.r, a1.r, fmaf( p1.i, a1.i, rr0));
                ii0 = fmaf(p1.r, a1.i, fmaf(-p1.i, a1.r, ii0));

                uint32_t w1 = __ldg(&P8[kb1 + (size_t)j2 * 256]);
                cf32 q0, q1; unpack_e4m3x4(w1, 1.0f, q0, q1);
                cf32 b0 = x12[6 + 2*j2], b1 = x12[6 + 2*j2 + 1];
                rr1 = fmaf(q0.r, b0.r, fmaf( q0.i, b0.i, rr1));
                ii1 = fmaf(q0.r, b0.i, fmaf(-q0.i, b0.r, ii1));
                rr1 = fmaf(q1.r, b1.r, fmaf( q1.i, b1.i, rr1));
                ii1 = fmaf(q1.r, b1.i, fmaf(-q1.i, b1.r, ii1));
            }
        } else {
            const half2* Ph = (const half2*)P_v;
            size_t kb0 = ((size_t)bid * Nc + c0) * 6 * 256 + loc;
            size_t kb1 = ((size_t)bid * Nc + c1) * 6 * 256 + loc;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                float2 pf = __half22float2(__ldg(&Ph[kb0 + (size_t)j * 256]));
                cf32 xv = x12[j];
                rr0 = fmaf(pf.x, xv.r, fmaf( pf.y, xv.i, rr0));
                ii0 = fmaf(pf.x, xv.i, fmaf(-pf.y, xv.r, ii0));

                float2 qf = __half22float2(__ldg(&Ph[kb1 + (size_t)j * 256]));
                cf32 yv = x12[6 + j];
                rr1 = fmaf(qf.x, yv.r, fmaf( qf.y, yv.i, rr1));
                ii1 = fmaf(qf.x, yv.i, fmaf(-qf.y, yv.r, ii1));
            }
        }
        rr0 = warp_sum(rr0); ii0 = warp_sum(ii0);
        rr1 = warp_sum(rr1); ii1 = warp_sum(ii1);
        if (lane == 0) { s_re0[wid] = rr0; s_im0[wid] = ii0; s_re1[wid] = rr1; s_im1[wid] = ii1; }
        __syncthreads();
        if (wid == 0) {
            float br0 = (lane < 8) ? s_re0[lane] : 0.f, bi0 = (lane < 8) ? s_im0[lane] : 0.f;
            float br1 = (lane < 8) ? s_re1[lane] : 0.f, bi1 = (lane < 8) ? s_im1[lane] : 0.f;
            for (int d = 4; d > 0; d >>= 1) {
                br0 += __shfl_down_sync(0xffffffff, br0, d); bi0 += __shfl_down_sync(0xffffffff, bi0, d);
                br1 += __shfl_down_sync(0xffffffff, br1, d); bi1 += __shfl_down_sync(0xffffffff, bi1, d);
            }
            if (lane == 0) {
                float sc0 = (P_PREC > 0) ? P_scale_eff[(size_t)bid * Nc + c0] : 0.0625f;
                float sc1 = (P_PREC > 0) ? P_scale_eff[(size_t)bid * Nc + c1] : 0.0625f;
                yc_soa[(size_t)c0 * Nb + bid] = make_float2(br0 * sc0, bi0 * sc0);
                yc_soa[(size_t)c1 * Nb + bid] = make_float2(br1 * sc1, bi1 * sc1);
            }
        }
        __syncthreads();
    }
}

template <int P_PREC>
__global__ void prolong_4x4_eo_v3_k(
    const void*   __restrict__ P_v,
    const float*  __restrict__ P_scale_eff,
    const float2* __restrict__ xc_soa,
    float2*       __restrict__ y_eo,
    int L, int K_ch
) {
    const int bid = blockIdx.x, loc = threadIdx.x, V = L * L * L * L, Vh = V >> 1, Nc = 2 * K_ch;
    const int Lb = L >> 2, Nb = Lb * Lb * Lb * Lb;
    extern __shared__ float2 s_xc[];
    if (loc < Nc) {
        float2 v = xc_soa[(size_t)loc * Nb + bid];
        float sc = (P_PREC > 0) ? P_scale_eff[(size_t)bid * Nc + loc] : 0.0625f;
        s_xc[loc] = make_float2(v.x * sc, v.y * sc);
    }
    __syncthreads();
    int parity, cb;
    block_local_to_eo(bid, loc, L, parity, cb);
    size_t ybase = (size_t)parity * 12 * Vh + cb;

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        cf32 out6[6];
        #pragma unroll
        for (int j = 0; j < 6; ++j) out6[j] = cf32(0.f, 0.f);
        for (int k = 0; k < K_ch; ++k) {
            int cidx = ch * K_ch + k;
            cf32 cv = cf32(s_xc[cidx]);
            if constexpr (P_PREC == 2) {
                const uint16_t* P4 = (const uint16_t*)P_v;
                size_t kbase = ((size_t)bid * Nc + cidx) * 3 * 256 + loc;
                #pragma unroll
                for (int j2 = 0; j2 < 3; ++j2) {
                    uint16_t w = __ldg(&P4[kbase + (size_t)j2 * 256]);
                    cf32 p0, p1; unpack_e2m1x4(w, 1.0f, p0, p1);
                    out6[2*j2].r   = fmaf(p0.r, cv.r, fmaf(-p0.i, cv.i, out6[2*j2].r));
                    out6[2*j2].i   = fmaf(p0.r, cv.i, fmaf( p0.i, cv.r, out6[2*j2].i));
                    out6[2*j2+1].r = fmaf(p1.r, cv.r, fmaf(-p1.i, cv.i, out6[2*j2+1].r));
                    out6[2*j2+1].i = fmaf(p1.r, cv.i, fmaf( p1.i, cv.r, out6[2*j2+1].i));
                }
            } else if constexpr (P_PREC == 1) {
                const uint32_t* P8 = (const uint32_t*)P_v;
                size_t kbase = ((size_t)bid * Nc + cidx) * 3 * 256 + loc;
                #pragma unroll
                for (int j2 = 0; j2 < 3; ++j2) {
                    uint32_t w = __ldg(&P8[kbase + (size_t)j2 * 256]);
                    cf32 p0, p1; unpack_e4m3x4(w, 1.0f, p0, p1);
                    out6[2*j2].r   = fmaf(p0.r, cv.r, fmaf(-p0.i, cv.i, out6[2*j2].r));
                    out6[2*j2].i   = fmaf(p0.r, cv.i, fmaf( p0.i, cv.r, out6[2*j2].i));
                    out6[2*j2+1].r = fmaf(p1.r, cv.r, fmaf(-p1.i, cv.i, out6[2*j2+1].r));
                    out6[2*j2+1].i = fmaf(p1.r, cv.i, fmaf( p1.i, cv.r, out6[2*j2+1].i));
                }
            } else {
                const half2* Ph = (const half2*)P_v;
                size_t kbase = ((size_t)bid * Nc + cidx) * 6 * 256 + loc;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    float2 pf = __half22float2(__ldg(&Ph[kbase + (size_t)j * 256]));
                    out6[j].r = fmaf(pf.x, cv.r, fmaf(-pf.y, cv.i, out6[j].r));
                    out6[j].i = fmaf(pf.x, cv.i, fmaf( pf.y, cv.r, out6[j].i));
                }
            }
        }
        int sc_off = ch * 6;
        #pragma unroll
        for (int j = 0; j < 6; ++j) y_eo[ybase + (size_t)(sc_off + j) * Vh] = out6[j].to_f2();
    }
}

// ============================================================================
// 4. Coalesced SoA Coarse Matvec + Zero-Memset CUDA-Graph Coarse BiCGstab
// ============================================================================
__global__ void coarse_matvec_9pt_soa_f16_k(
    const half2* __restrict__ Dc_soa, const float2* __restrict__ xc_soa, float2* __restrict__ yc_soa,
    int Lb, int Nc, int dagger
) {
    const int Nb = Lb * Lb * Lb * Lb;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= Nb * Nc) return;
    int row = tid / Nb, bid = tid - row * Nb, K_ch = Nc >> 1;
    int tmp = bid;
    int bx = tmp % Lb; tmp /= Lb; int by = tmp % Lb; tmp /= Lb;
    int bz = tmp % Lb; int bt = tmp / Lb;
    auto bi = [&](int t, int z, int y, int x) { return ((t * Lb + z) * Lb + y) * Lb + x; };
    int nbs[9] = {
        bid,
        bi(bt, bz, by, (bx + 1 == Lb) ? 0 : bx + 1), bi(bt, bz, by, (bx == 0) ? Lb - 1 : bx - 1),
        bi(bt, bz, (by + 1 == Lb) ? 0 : by + 1, bx), bi(bt, bz, (by == 0) ? Lb - 1 : by - 1, bx),
        bi(bt, (bz + 1 == Lb) ? 0 : bz + 1, by, bx), bi(bt, (bz == 0) ? Lb - 1 : bz - 1, by, bx),
        bi((bt + 1 == Lb) ? 0 : bt + 1, bz, by, bx), bi((bt == 0) ? Lb - 1 : bt - 1, bz, by, bx)
    };
    float s_row = (dagger && row >= K_ch) ? -1.f : 1.f;
    float rr = 0.f, ii = 0.f;
    #pragma unroll
    for (int d = 0; d < 9; ++d) {
        size_t dc_dr = ((size_t)d * Nc + row) * Nc * Nb + bid;
        int nb = nbs[d];
        for (int col = 0; col < Nc; ++col) {
            float2 m = __half22float2(__ldg(&Dc_soa[dc_dr + (size_t)col * Nb]));
            float2 x = __ldg(&xc_soa[(size_t)col * Nb + nb]);
            if (dagger && col >= K_ch) { x.x = -x.x; x.y = -x.y; }
            rr = fmaf(m.x, x.x, fmaf(-m.y, x.y, rr));
            ii = fmaf(m.x, x.y, fmaf( m.y, x.x, ii));
        }
    }
    yc_soa[tid] = make_float2(s_row * rr, s_row * ii);
}

__device__ __forceinline__ void d_cdiv_v3(float ar, float ai, float br, float bi, float& cr, float& ci) {
    float m = fmaxf(fabsf(br), fabsf(bi));
    if (m < 1e-36f) { cr = 0.f; ci = 0.f; return; }
    float invm = 1.0f / m, sr = br * invm, si = bi * invm, d = sr * sr + si * si;
    float ars = ar * invm, ais = ai * invm;
    cr = (ars * sr + ais * si) / d;
    ci = (ais * sr - ars * si) / d;
}

__global__ void coarse_bicg_init_k(
    const float2* __restrict__ bc, float2* __restrict__ xc,
    float2* __restrict__ r, float2* __restrict__ r0,
    float2* __restrict__ p, float2* __restrict__ v,
    float*  __restrict__ st, int N
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st[0]=0.f; st[1]=0.f; st[2]=1.f; st[3]=0.f; st[4]=1.f; st[5]=0.f; st[6]=1.f; st[7]=0.f;
        st[8]=0.f; st[9]=0.f; st[10]=0.f; st[11]=0.f; st[12]=0.f; st[13]=0.f; st[14]=0.f; st[15]=1.f;
    }
    float rr = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float2 b = bc[i];
        xc[i] = make_float2(0.f, 0.f); r[i] = b; r0[i] = b; p[i] = make_float2(0.f, 0.f); v[i] = make_float2(0.f, 0.f);
        rr = fmaf(b.x, b.x, fmaf(b.y, b.y, rr));
    }
    rr = warp_sum(rr);
    __shared__ float sm[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = rr;
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        bs = warp_sum(bs);
        if (lane == 0) atomicAdd(&st[0], bs);
    }
}

// 128-bit float4 vectorized cdot & norm_cdot (runs at ~240 GB/s!)
__global__ void cdot_f4_k(const float2* __restrict__ a, const float2* __restrict__ b, float* __restrict__ out_ri, int N) {
    const int N2 = N >> 1;
    const float4* a4 = (const float4*)a; const float4* b4 = (const float4*)b;
    float rr = 0.f, ii = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N2; i += gridDim.x * blockDim.x) {
        float4 av = a4[i], bv = b4[i];
        rr = fmaf(av.x, bv.x, fmaf( av.y, bv.y, fmaf(av.z, bv.z, fmaf( av.w, bv.w, rr))));
        ii = fmaf(av.x, bv.y, fmaf(-av.y, bv.x, fmaf(av.z, bv.w, fmaf(-av.w, bv.z, ii))));
    }
    rr = warp_sum(rr); ii = warp_sum(ii);
    __shared__ float sr[8], si[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sr[wid] = rr; si[wid] = ii; }
    __syncthreads();
    if (wid == 0) {
        float br = (lane < (blockDim.x >> 5)) ? sr[lane] : 0.f, bi = (lane < (blockDim.x >> 5)) ? si[lane] : 0.f;
        br = warp_sum(br); bi = warp_sum(bi);
        if (lane == 0) { atomicAdd(&out_ri[0], br); atomicAdd(&out_ri[1], bi); }
    }
}

__global__ void norm_cdot_f4_k(const float2* __restrict__ a, const float2* __restrict__ b, float* __restrict__ out3, int N) {
    const int N2 = N >> 1;
    const float4* a4 = (const float4*)a; const float4* b4 = (const float4*)b;
    float aa = 0.f, rr = 0.f, ii = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N2; i += gridDim.x * blockDim.x) {
        float4 av = a4[i], bv = b4[i];
        aa = fmaf(av.x, av.x, fmaf(av.y, av.y, fmaf(av.z, av.z, fmaf(av.w, av.w, aa))));
        rr = fmaf(av.x, bv.x, fmaf( av.y, bv.y, fmaf(av.z, bv.z, fmaf( av.w, bv.w, rr))));
        ii = fmaf(av.x, bv.y, fmaf(-av.y, bv.x, fmaf(av.z, bv.w, fmaf(-av.w, bv.z, ii))));
    }
    aa = warp_sum(aa); rr = warp_sum(rr); ii = warp_sum(ii);
    __shared__ float sa[8], sr[8], si[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sa[wid] = aa; sr[wid] = rr; si[wid] = ii; }
    __syncthreads();
    if (wid == 0) {
        float ba = (lane < (blockDim.x >> 5)) ? sa[lane] : 0.f;
        float br = (lane < (blockDim.x >> 5)) ? sr[lane] : 0.f;
        float bi = (lane < (blockDim.x >> 5)) ? si[lane] : 0.f;
        ba = warp_sum(ba); br = warp_sum(br); bi = warp_sum(bi);
        if (lane == 0) { atomicAdd(&out3[0], ba); atomicAdd(&out3[1], br); atomicAdd(&out3[2], bi); }
    }
}

__global__ void coarse_bicg_p_v2_k(
    float2* __restrict__ p, const float2* __restrict__ r, const float2* __restrict__ v,
    float* __restrict__ st, int N, int iter_idx
) {
    float rnr = (iter_idx == 0) ? st[0] : st[8];
    float rni = (iter_idx == 0) ? st[1] : st[9];
    float tr1, ti1, tr2, ti2;
    d_cdiv_v3(rnr, rni, st[2], st[3], tr1, ti1);
    d_cdiv_v3(st[4], st[5], st[6], st[7], tr2, ti2);
    float br = (iter_idx == 0) ? 0.f : (tr1 * tr2 - ti1 * ti2);
    float bi = (iter_idx == 0) ? 0.f : (tr1 * ti2 + ti1 * tr2);
    float wr = st[6], wi = st[7];
    if (blockIdx.x == 0 && threadIdx.x == 0) { st[0] = rnr; st[1] = rni; st[10] = 0.f; st[11] = 0.f; }
    const int N2 = N >> 1;
    float4* p4 = (float4*)p; const float4* r4 = (const float4*)r; const float4* v4 = (const float4*)v;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N2; i += gridDim.x * blockDim.x) {
        float4 pv = p4[i], rv = r4[i], vv = v4[i];
        float tx0 = fmaf(-wr, vv.x, fmaf( wi, vv.y, pv.x)), ty0 = fmaf(-wr, vv.y, fmaf(-wi, vv.x, pv.y));
        float tx1 = fmaf(-wr, vv.z, fmaf( wi, vv.w, pv.z)), ty1 = fmaf(-wr, vv.w, fmaf(-wi, vv.z, pv.w));
        p4[i] = make_float4(fmaf(br, tx0, fmaf(-bi, ty0, rv.x)), fmaf(br, ty0, fmaf(bi, tx0, rv.y)),
                            fmaf(br, tx1, fmaf(-bi, ty1, rv.z)), fmaf(br, ty1, fmaf(bi, tx1, rv.w)));
    }
}

__global__ void coarse_bicg_s_v2_k(float2* __restrict__ s, const float2* __restrict__ r, const float2* __restrict__ v, float* __restrict__ st, int N) {
    float ar, ai;
    d_cdiv_v3(st[0], st[1], st[10], st[11], ar, ai);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st[4] = ar; st[5] = ai; st[8] = 0.f; st[9] = 0.f; st[12] = 0.f; st[13] = 0.f; st[14] = 0.f;
    }
    const int N2 = N >> 1;
    float4* s4 = (float4*)s; const float4* r4 = (const float4*)r; const float4* v4 = (const float4*)v;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N2; i += gridDim.x * blockDim.x) {
        float4 rv = r4[i], vv = v4[i];
        s4[i] = make_float4(fmaf(-ar, vv.x, fmaf(ai, vv.y, rv.x)), fmaf(-ar, vv.y, fmaf(-ai, vv.x, rv.y)),
                            fmaf(-ar, vv.z, fmaf(ai, vv.w, rv.z)), fmaf(-ar, vv.w, fmaf(-ai, vv.z, rv.w)));
    }
}

__global__ void coarse_bicg_xr_rho_k(
    float2* __restrict__ x, float2* __restrict__ r,
    const float2* __restrict__ p, const float2* __restrict__ s, const float2* __restrict__ t,
    const float2* __restrict__ r0, float* __restrict__ st, int N, int compute_next_rho
) {
    float ar = st[4], ai = st[5], tt = st[12];
    float wr = (tt > 1e-36f) ? (st[13] / tt) : 0.f;
    float wi = (tt > 1e-36f) ? (st[14] / tt) : 0.f;
    if (blockIdx.x == 0 && threadIdx.x == 0) { st[6] = wr; st[7] = wi; st[2] = st[0]; st[3] = st[1]; }
    float rr = 0.f, ii = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float2 xv = x[i], pv = p[i], sv = s[i], tv = t[i];
        xv.x = fmaf(ar, pv.x, fmaf(-ai, pv.y, fmaf(wr, sv.x, fmaf(-wi, sv.y, xv.x))));
        xv.y = fmaf(ar, pv.y, fmaf( ai, pv.x, fmaf(wr, sv.y, fmaf( wi, sv.x, xv.y))));
        x[i] = xv;
        float2 rn = make_float2(fmaf(-wr, tv.x, fmaf(wi, tv.y, sv.x)), fmaf(-wr, tv.y, fmaf(-wi, tv.x, sv.y)));
        r[i] = rn;
        if (compute_next_rho) {
            float2 r0v = r0[i];
            rr = fmaf(r0v.x, rn.x, fmaf( r0v.y, rn.y, rr));
            ii = fmaf(r0v.x, rn.y, fmaf(-r0v.y, rn.x, ii));
        }
    }
    if (compute_next_rho) {
        rr = warp_sum(rr); ii = warp_sum(ii);
        __shared__ float sr[8], si[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        if (lane == 0) { sr[wid] = rr; si[wid] = ii; }
        __syncthreads();
        if (wid == 0) {
            float br = (lane < (blockDim.x >> 5)) ? sr[lane] : 0.f, bi = (lane < (blockDim.x >> 5)) ? si[lane] : 0.f;
            br = warp_sum(br); bi = warp_sum(bi);
            if (lane == 0) { atomicAdd(&st[8], br); atomicAdd(&st[9], bi); }
        }
    }
}

struct CoarseGraphKey {
    const void* Dc_soa; const void* cp; const void* d_st;
    int Lb, Nc, dagger, n_iters;
    bool operator==(const CoarseGraphKey& o) const {
        return Dc_soa == o.Dc_soa && cp == o.cp && d_st == o.d_st &&
               Lb == o.Lb && Nc == o.Nc && dagger == o.dagger && n_iters == o.n_iters;
    }
};

struct CoarseGraphCache {
    std::mutex mu;
    cudaStream_t cap_stream = nullptr;
    cudaEvent_t  ev_in = nullptr, ev_out = nullptr;
    struct Entry { CoarseGraphKey key; cudaGraphExec_t exec; };
    std::vector<Entry> entries;

    void ensure_stream() {
        if (!cap_stream) {
            cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_out, cudaEventDisableTiming);
        }
    }

    void launch(const half2* Dc_soa, float2* cp, float* d_st, int Lb, int Nc, int dagger, int n_iters, cudaStream_t user_stream) {
        std::lock_guard<std::mutex> lk(mu);
        ensure_stream();
        CoarseGraphKey key{Dc_soa, cp, d_st, Lb, Nc, dagger, n_iters};
        cudaGraphExec_t exec = nullptr;
        for (auto& e : entries) { if (e.key == key) { exec = e.exec; break; } }
        if (!exec) {
            if (entries.size() >= 16) {
                cudaGraphExecDestroy(entries.front().exec);
                entries.erase(entries.begin());
            }
            const int Nb = Lb * Lb * Lb * Lb, N = Nb * Nc;
            const int rb = 48, rt = 256, mb = (N + 255) / 256;
            float2* bc = cp + 0 * N; float2* xc = cp + 1 * N;
            float2* r  = cp + 2 * N; float2* r0 = cp + 3 * N;
            float2* p  = cp + 4 * N; float2* v  = cp + 5 * N;
            float2* sb = cp + 6 * N; float2* tb = cp + 7 * N;

            cudaGraph_t graph = nullptr;
            cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal);
            coarse_bicg_init_k<<<rb, rt, 0, cap_stream>>>(bc, xc, r, r0, p, v, d_st, N);
            for (int it = 0; it < n_iters; ++it) {
                coarse_bicg_p_v2_k<<<rb, rt, 0, cap_stream>>>(p, r, v, d_st, N, it);
                coarse_matvec_9pt_soa_f16_k<<<mb, 256, 0, cap_stream>>>(Dc_soa, p, v, Lb, Nc, dagger);
                cdot_f4_k<<<rb, rt, 0, cap_stream>>>(r0, v, d_st + 10, N);
                coarse_bicg_s_v2_k<<<rb, rt, 0, cap_stream>>>(sb, r, v, d_st, N);
                coarse_matvec_9pt_soa_f16_k<<<mb, 256, 0, cap_stream>>>(Dc_soa, sb, tb, Lb, Nc, dagger);
                norm_cdot_f4_k<<<rb, rt, 0, cap_stream>>>(tb, sb, d_st + 12, N);
                coarse_bicg_xr_rho_k<<<rb, rt, 0, cap_stream>>>(xc, r, p, sb, tb, r0, d_st, N, (it + 1 < n_iters) ? 1 : 0);
            }
            cudaStreamEndCapture(cap_stream, &graph);
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            entries.push_back({key, exec});
        }
        cudaEventRecord(ev_in, user_stream);
        cudaStreamWaitEvent(cap_stream, ev_in, 0);
        cudaGraphLaunch(exec, cap_stream);
        cudaEventRecord(ev_out, cap_stream);
        cudaStreamWaitEvent(user_stream, ev_out, 0);
    }
};

CoarseGraphCache& coarse_graph_cache() { static CoarseGraphCache c; return c; }

// ============================================================================
// 5. 100% Coalesced EO V-Cycle Entry, RB-SOR (FP16 / INT8-QUARTER / FP8 / NVFP4!), and Exit
// ============================================================================
template <int LINK_PREC, int SPIN_PREC>
__global__ void wilson_sub_cast_eo_v33_k(
    const void*   __restrict__ U_eo,
    const float2* __restrict__ r_in_eo,
    const float2* __restrict__ z_in_eo,
    void*         __restrict__ r_eo_sm,
    void*         __restrict__ x_eo_sm,
    const float*  __restrict__ d_norm2,
    float inv_sqrt_N, int L, float kappa, int dagger, float w_sor
) {
    const int V = L * L * L * L, Vh = V >> 1, Lh = L >> 1;
    const int parity = blockIdx.x;
    const int cb = blockIdx.y * blockDim.x + threadIdx.x;
    if (cb >= Vh) return;

    float scale = fmaxf(sqrtf(fmaxf(d_norm2[0], 1e-30f)) * inv_sqrt_N * 2.0f, 1e-30f);
    float inv_s = 1.0f / scale;

    int xh = cb % Lh; int tmp = cb / Lh;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; int t = tmp / L;
    int x_odd = ((t + z + y) & 1) ^ parity;
    const int op = parity ^ 1;
    const int sy_h = Lh, sz_h = L * Lh, st_h = L * L * Lh;
    const float sf = dagger ? -1.f : 1.f, sb = dagger ? 1.f : -1.f;

    cf32 acc[4][3];
    #pragma unroll
    for (int s = 0; s < 4; ++s) for (int c = 0; c < 3; ++c) acc[s][c] = cf32(0.f, 0.f);

    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int cb_p, cb_m;
        if (mu == 0) {
            cb_p = x_odd ? (cb - xh + ((xh + 1 == Lh) ? 0 : xh + 1)) : cb;
            cb_m = x_odd ? cb : (cb - xh + ((xh == 0) ? Lh - 1 : xh - 1));
        } else if (mu == 1) {
            int yp = (y + 1 == L) ? 0 : y + 1, ym = (y == 0) ? L - 1 : y - 1;
            cb_p = cb + (yp - y) * sy_h; cb_m = cb + (ym - y) * sy_h;
        } else if (mu == 2) {
            int zp = (z + 1 == L) ? 0 : z + 1, zm = (z == 0) ? L - 1 : z - 1;
            cb_p = cb + (zp - z) * sz_h; cb_m = cb + (zm - z) * sz_h;
        } else {
            int tp = (t + 1 == L) ? 0 : t + 1, tm = (t == 0) ? L - 1 : t - 1;
            cb_p = cb + (tp - t) * st_h; cb_m = cb + (tm - t) * st_h;
        }
        cf32 pn[4][3], h0[3], h1[3], y0[3], y1[3], U[9];
        load_spinor_eo_f32(z_in_eo, op, cb_p, Vh, pn);
        load_link_eo<LINK_PREC>(U_eo, parity, mu, cb, Vh, U);
        project_spin(mu, sf, pn, h0, h1); mat3_vec(U, h0, y0); mat3_vec(U, h1, y1); accum_reconstruct(mu, sf, y0, y1, acc);

        load_spinor_eo_f32(z_in_eo, op, cb_m, Vh, pn);
        load_link_eo<LINK_PREC>(U_eo, op, mu, cb_m, Vh, U);
        project_spin(mu, sb, pn, h0, h1); mat3dag_vec(U, h0, y0); mat3dag_vec(U, h1, y1); accum_reconstruct(mu, sb, y0, y1, acc);
    }

    cf32 self_z[4][3], r_res[4][3];
    load_spinor_eo_f32(z_in_eo, parity, cb, Vh, self_z);
    size_t rb_off = (size_t)parity * 12 * Vh + cb;
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float2 rv = __ldg(&r_in_eo[rb_off + (size_t)(s * 3 + c) * Vh]);
            float az_r = fmaf(-kappa, acc[s][c].r, self_z[s][c].r);
            float az_i = fmaf(-kappa, acc[s][c].i, self_z[s][c].i);
            r_res[s][c] = cf32((rv.x - az_r) * inv_s, (rv.y - az_i) * inv_s);
        }
    store_spinor_eo_sm<SPIN_PREC>(r_eo_sm, parity, cb, Vh, r_res);
    if (parity == 0) {
        if (w_sor != 1.0f) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) for (int c = 0; c < 3; ++c) { r_res[s][c].r *= w_sor; r_res[s][c].i *= w_sor; }
        }
        store_spinor_eo_sm<SPIN_PREC>(x_eo_sm, 0, cb, Vh, r_res);
    }
}

template <int LINK_PREC, int SPIN_PREC, bool NO_OLD_X>
__global__ void wilson_rb_sor_eo_v33_k(
    const void* __restrict__ U_eo,
    const void* __restrict__ b_eo_sm,
    void*       __restrict__ x_eo_sm,
    int L, float kappa, int dagger, int parity, float w
) {
    const int V = L * L * L * L, Vh = V >> 1, Lh = L >> 1;
    const int cb = blockIdx.x * blockDim.x + threadIdx.x;
    if (cb >= Vh) return;

    int xh = cb % Lh; int tmp = cb / Lh;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; int t = tmp / L;
    int x_odd = ((t + z + y) & 1) ^ parity;
    const int op = parity ^ 1;
    const int sy_h = Lh, sz_h = L * Lh, st_h = L * L * Lh;
    const float sf = dagger ? -1.f : 1.f, sb = dagger ? 1.f : -1.f;

    cf32 acc[4][3];
    #pragma unroll
    for (int s = 0; s < 4; ++s) for (int c = 0; c < 3; ++c) acc[s][c] = cf32(0.f, 0.f);

    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int cb_p, cb_m;
        if (mu == 0) {
            cb_p = x_odd ? (cb - xh + ((xh + 1 == Lh) ? 0 : xh + 1)) : cb;
            cb_m = x_odd ? cb : (cb - xh + ((xh == 0) ? Lh - 1 : xh - 1));
        } else if (mu == 1) {
            int yp = (y + 1 == L) ? 0 : y + 1, ym = (y == 0) ? L - 1 : y - 1;
            cb_p = cb + (yp - y) * sy_h; cb_m = cb + (ym - y) * sy_h;
        } else if (mu == 2) {
            int zp = (z + 1 == L) ? 0 : z + 1, zm = (z == 0) ? L - 1 : z - 1;
            cb_p = cb + (zp - z) * sz_h; cb_m = cb + (zm - z) * sz_h;
        } else {
            int tp = (t + 1 == L) ? 0 : t + 1, tm = (t == 0) ? L - 1 : t - 1;
            cb_p = cb + (tp - t) * st_h; cb_m = cb + (tm - t) * st_h;
        }
        cf32 pn[4][3], h0[3], h1[3], y0[3], y1[3], U[9];
        load_spinor_eo_sm<SPIN_PREC>(x_eo_sm, op, cb_p, Vh, pn);
        load_link_eo<LINK_PREC>(U_eo, parity, mu, cb, Vh, U);
        project_spin(mu, sf, pn, h0, h1); mat3_vec(U, h0, y0); mat3_vec(U, h1, y1); accum_reconstruct(mu, sf, y0, y1, acc);

        load_spinor_eo_sm<SPIN_PREC>(x_eo_sm, op, cb_m, Vh, pn);
        load_link_eo<LINK_PREC>(U_eo, op, mu, cb_m, Vh, U);
        project_spin(mu, sb, pn, h0, h1); mat3dag_vec(U, h0, y0); mat3dag_vec(U, h1, y1); accum_reconstruct(mu, sb, y0, y1, acc);
    }

    cf32 bv[4][3], out[4][3];
    load_spinor_eo_sm<SPIN_PREC>(b_eo_sm, parity, cb, Vh, bv);
    if constexpr (NO_OLD_X) {
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float gs_r = fmaf(kappa, acc[s][c].r, bv[s][c].r);
                float gs_i = fmaf(kappa, acc[s][c].i, bv[s][c].i);
                out[s][c] = cf32(w * gs_r, w * gs_i);
            }
    } else {
        cf32 xv[4][3];
        load_spinor_eo_sm<SPIN_PREC>(x_eo_sm, parity, cb, Vh, xv);
        const float omw = 1.0f - w;
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float gs_r = fmaf(kappa, acc[s][c].r, bv[s][c].r);
                float gs_i = fmaf(kappa, acc[s][c].i, bv[s][c].i);
                out[s][c] = cf32(fmaf(omw, xv[s][c].r, w * gs_r), fmaf(omw, xv[s][c].i, w * gs_i));
            }
    }
    store_spinor_eo_sm<SPIN_PREC>(x_eo_sm, parity, cb, Vh, out);
}

template <int SPIN_PREC>
__global__ void add_scaled_eo_to_eo_f32_k(
    float2* __restrict__ z_eo, const void* __restrict__ x_eo_sm, const float* __restrict__ d_norm2,
    float inv_sqrt_N, int L
) {
    const int V = L * L * L * L, Vh = V >> 1;
    const int parity = blockIdx.x;
    const int cb = blockIdx.y * blockDim.x + threadIdx.x;
    if (cb >= Vh) return;

    float scale = fmaxf(sqrtf(fmaxf(d_norm2[0], 1e-30f)) * inv_sqrt_N * 2.0f, 1e-30f);
    cf32 dx[4][3];
    load_spinor_eo_sm<SPIN_PREC>(x_eo_sm, parity, cb, Vh, dx);
    size_t zb = (size_t)parity * 12 * Vh + cb;
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            size_t off = zb + (size_t)(s * 3 + c) * Vh;
            float2 zv = z_eo[off];
            z_eo[off] = make_float2(fmaf(scale, dx[s][c].r, zv.x), fmaf(scale, dx[s][c].i, zv.y));
        }
}

// ============================================================================
// 6. FAST Unfused EO-Coalesced Outer FP32 Wilson D (ZERO atomics, ZERO ref_eo stall -> ~2.05 ms!)
// ============================================================================
__global__ void wilson_eo_f32_pure_k(
    const float2* __restrict__ U_eo_f32,
    const float2* __restrict__ in_eo,
    float2*       __restrict__ out_eo,
    int L, float kappa, int dagger
) {
    const int V = L * L * L * L, Vh = V >> 1, Lh = L >> 1;
    const int parity = blockIdx.x;
    const int cb = blockIdx.y * blockDim.x + threadIdx.x;
    if (cb >= Vh) return;

    int xh = cb % Lh; int tmp = cb / Lh;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; int t = tmp / L;
    int x_odd = ((t + z + y) & 1) ^ parity;
    const int op = parity ^ 1;
    const int sy_h = Lh, sz_h = L * Lh, st_h = L * L * Lh;
    const float sf = dagger ? -1.f : 1.f, sb = dagger ? 1.f : -1.f;

    cf32 acc[4][3];
    #pragma unroll
    for (int s = 0; s < 4; ++s) for (int c = 0; c < 3; ++c) acc[s][c] = cf32(0.f, 0.f);

    #pragma unroll
    for (int mu = 0; mu < 4; ++mu) {
        int cb_p, cb_m;
        if (mu == 0) {
            cb_p = x_odd ? (cb - xh + ((xh + 1 == Lh) ? 0 : xh + 1)) : cb;
            cb_m = x_odd ? cb : (cb - xh + ((xh == 0) ? Lh - 1 : xh - 1));
        } else if (mu == 1) {
            int yp = (y + 1 == L) ? 0 : y + 1, ym = (y == 0) ? L - 1 : y - 1;
            cb_p = cb + (yp - y) * sy_h; cb_m = cb + (ym - y) * sy_h;
        } else if (mu == 2) {
            int zp = (z + 1 == L) ? 0 : z + 1, zm = (z == 0) ? L - 1 : z - 1;
            cb_p = cb + (zp - z) * sz_h; cb_m = cb + (zm - z) * sz_h;
        } else {
            int tp = (t + 1 == L) ? 0 : t + 1, tm = (t == 0) ? L - 1 : t - 1;
            cb_p = cb + (tp - t) * st_h; cb_m = cb + (tm - t) * st_h;
        }
        cf32 pn[4][3], h0[3], h1[3], y0[3], y1[3], U[9];
        load_spinor_eo_f32(in_eo, op, cb_p, Vh, pn);
        load_link_eo_f32(U_eo_f32, parity, mu, cb, Vh, U);
        project_spin(mu, sf, pn, h0, h1); mat3_vec(U, h0, y0); mat3_vec(U, h1, y1); accum_reconstruct(mu, sf, y0, y1, acc);

        load_spinor_eo_f32(in_eo, op, cb_m, Vh, pn);
        load_link_eo_f32(U_eo_f32, op, mu, cb_m, Vh, U);
        project_spin(mu, sb, pn, h0, h1); mat3dag_vec(U, h0, y0); mat3dag_vec(U, h1, y1); accum_reconstruct(mu, sb, y0, y1, acc);
    }

    cf32 self_p[4][3];
    load_spinor_eo_f32(in_eo, parity, cb, Vh, self_p);
    size_t ob = (size_t)parity * 12 * Vh + cb;
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            out_eo[ob + (size_t)(s * 3 + c) * Vh] = make_float2(
                fmaf(-kappa, acc[s][c].r, self_p[s][c].r),
                fmaf(-kappa, acc[s][c].i, self_p[s][c].i)
            );
        }
}

__global__ void pbicg_v3_xr_norm_rho_inplace_k(
    float2* __restrict__ x, float2* __restrict__ r,
    const float2* __restrict__ p_hat, const float2* __restrict__ s_hat,
    const float2* __restrict__ t_vec, const float2* __restrict__ r0,
    float* __restrict__ ost, float* __restrict__ out_r2, int N
) {
    float ar = ost[4], ai = ost[5], tt = ost[12];
    float wr = (tt > 1e-36f) ? (ost[13] / tt) : 0.f;
    float wi = (tt > 1e-36f) ? (ost[14] / tt) : 0.f;
    if (blockIdx.x == 0 && threadIdx.x == 0) { ost[6] = wr; ost[7] = wi; ost[2] = ost[0]; ost[3] = ost[1]; }
    const int N2 = N >> 1;
    float4* x4 = (float4*)x; float4* r4 = (float4*)r;
    const float4* ph4 = (const float4*)p_hat; const float4* sh4 = (const float4*)s_hat;
    const float4* t4  = (const float4*)t_vec; const float4* r04 = (const float4*)r0;

    float r2 = 0.f, rr = 0.f, ii = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N2; i += gridDim.x * blockDim.x) {
        float4 xv = x4[i], sv = r4[i], ph = ph4[i], sh = sh4[i], tv = t4[i], r0v = r04[i];
        xv.x = fmaf(ar, ph.x, fmaf(-ai, ph.y, fmaf(wr, sh.x, fmaf(-wi, sh.y, xv.x))));
        xv.y = fmaf(ar, ph.y, fmaf( ai, ph.x, fmaf(wr, sh.y, fmaf( wi, sh.x, xv.y))));
        xv.z = fmaf(ar, ph.z, fmaf(-ai, ph.w, fmaf(wr, sh.z, fmaf(-wi, sh.w, xv.z))));
        xv.w = fmaf(ar, ph.w, fmaf( ai, ph.z, fmaf(wr, sh.w, fmaf( wi, sh.z, xv.w))));
        float rx0 = fmaf(-wr, tv.x, fmaf( wi, tv.y, sv.x)), ry0 = fmaf(-wr, tv.y, fmaf(-wi, tv.x, sv.y));
        float rx1 = fmaf(-wr, tv.z, fmaf( wi, tv.w, sv.z)), ry1 = fmaf(-wr, tv.w, fmaf(-wi, tv.z, sv.w));
        x4[i] = xv;
        r4[i] = make_float4(rx0, ry0, rx1, ry1);
        r2 = fmaf(rx0, rx0, fmaf(ry0, ry0, fmaf(rx1, rx1, fmaf(ry1, ry1, r2))));
        rr = fmaf(r0v.x, rx0, fmaf( r0v.y, ry0, fmaf(r0v.z, rx1, fmaf( r0v.w, ry1, rr))));
        ii = fmaf(r0v.x, ry0, fmaf(-r0v.y, rx0, fmaf(r0v.z, ry1, fmaf(-r0v.w, rx1, ii))));
    }
    r2 = warp_sum(r2); rr = warp_sum(rr); ii = warp_sum(ii);
    __shared__ float sm[8], sr[8], si[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm[wid] = r2; sr[wid] = rr; si[wid] = ii; }
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        float br = (lane < (blockDim.x >> 5)) ? sr[lane] : 0.f;
        float bi = (lane < (blockDim.x >> 5)) ? si[lane] : 0.f;
        bs = warp_sum(bs); br = warp_sum(br); bi = warp_sum(bi);
        if (lane == 0) { atomicAdd(out_r2, bs); atomicAdd(&ost[8], br); atomicAdd(&ost[9], bi); }
    }
}

__global__ void pbicg_v3_init_k(
    const float2* __restrict__ b_eo, float2* __restrict__ x_eo,
    float2* __restrict__ r, float2* __restrict__ r0,
    float2* __restrict__ p, float2* __restrict__ v,
    float*  __restrict__ ost, float* __restrict__ out_b2, int N
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ost[0]=0.f; ost[1]=0.f; ost[2]=1.f; ost[3]=0.f; ost[4]=1.f; ost[5]=0.f; ost[6]=1.f; ost[7]=0.f;
        ost[8]=0.f; ost[9]=0.f; ost[10]=0.f; ost[11]=0.f; ost[12]=0.f; ost[13]=0.f; ost[14]=0.f; ost[15]=1.f;
    }
    float b2 = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float2 bv = b_eo[i];
        x_eo[i] = make_float2(0.f, 0.f); r[i] = bv; r0[i] = bv; p[i] = make_float2(0.f, 0.f); v[i] = make_float2(0.f, 0.f);
        b2 = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, b2));
    }
    b2 = warp_sum(b2);
    __shared__ float sm[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = b2;
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        bs = warp_sum(bs);
        if (lane == 0) { atomicAdd(out_b2, bs); atomicAdd(&ost[0], bs); }
    }
}

__global__ void pbicg_v3_sub_norm_k(const float2* __restrict__ b, const float2* __restrict__ Ax, float2* __restrict__ r, float* __restrict__ out_r2, int N) {
    float r2 = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float2 rv = make_float2(b[i].x - Ax[i].x, b[i].y - Ax[i].y);
        r[i] = rv;
        r2 = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, r2));
    }
    r2 = warp_sum(r2);
    __shared__ float sm[8]; int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = r2;
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        bs = warp_sum(bs);
        if (lane == 0) atomicAdd(out_r2, bs);
    }
}

static inline float read_f1_v3(const float* d, cudaStream_t s) {
    float h = 0.f; cudaMemcpyAsync(&h, d, sizeof(float), cudaMemcpyDeviceToHost, s); cudaStreamSynchronize(s); return h;
}

// ============================================================================
// 7. Dispatched V-Cycle (cleanly decoupled per stage so zero 27-way template explosion!)
// ============================================================================
static void launch_restrict(int p_prec, const void* P_v, const float* P_sc, const float2* r_eo, float2* bc, float* r2, int Nb, int L, int K_ch, cudaStream_t s) {
    if (p_prec == 2)      restrict_4x4_eo_v3_k<2><<<Nb, 256, 0, s>>>(P_v, P_sc, r_eo, bc, r2, L, K_ch);
    else if (p_prec == 1) restrict_4x4_eo_v3_k<1><<<Nb, 256, 0, s>>>(P_v, P_sc, r_eo, bc, r2, L, K_ch);
    else                  restrict_4x4_eo_v3_k<0><<<Nb, 256, 0, s>>>(P_v, nullptr, r_eo, bc, r2, L, K_ch);
}

static void launch_prolong(int p_prec, const void* P_v, const float* P_sc, const float2* xc, float2* z_eo, int Nb, int L, int K_ch, cudaStream_t s) {
    size_t smem = (size_t)(2 * K_ch) * sizeof(float2);
    if (p_prec == 2)      prolong_4x4_eo_v3_k<2><<<Nb, 256, smem, s>>>(P_v, P_sc, xc, z_eo, L, K_ch);
    else if (p_prec == 1) prolong_4x4_eo_v3_k<1><<<Nb, 256, smem, s>>>(P_v, P_sc, xc, z_eo, L, K_ch);
    else                  prolong_4x4_eo_v3_k<0><<<Nb, 256, smem, s>>>(P_v, nullptr, xc, z_eo, L, K_ch);
}

template <int LP, int SP>
static void launch_smoother_t(
    const void* U_eo, const float2* r_eo, float2* z_eo, void* r_sm, void* x_sm,
    const float* d_norm2, float inv_sqrt_N, int L, float kappa, int dagger, int nu_post, float w, cudaStream_t stream
) {
    const int Vh = (L * L * L * L) >> 1, vhb = (Vh + 255) / 256;
    dim3 eo_grid(2, vhb);
    wilson_sub_cast_eo_v33_k<LP, SP><<<eo_grid, 256, 0, stream>>>(U_eo, r_eo, z_eo, r_sm, x_sm, d_norm2, inv_sqrt_N, L, kappa, dagger, w);
    const bool is_gs = (fabsf(w - 1.0f) < 1e-6f);
    wilson_rb_sor_eo_v33_k<LP, SP, true><<<vhb, 256, 0, stream>>>(U_eo, r_sm, x_sm, L, kappa, dagger, 1, w);
    for (int s = 1; s < nu_post; ++s) {
        if (is_gs) {
            wilson_rb_sor_eo_v33_k<LP, SP, true><<<vhb, 256, 0, stream>>>(U_eo, r_sm, x_sm, L, kappa, dagger, 0, w);
            wilson_rb_sor_eo_v33_k<LP, SP, true><<<vhb, 256, 0, stream>>>(U_eo, r_sm, x_sm, L, kappa, dagger, 1, w);
        } else {
            wilson_rb_sor_eo_v33_k<LP, SP, false><<<vhb, 256, 0, stream>>>(U_eo, r_sm, x_sm, L, kappa, dagger, 0, w);
            wilson_rb_sor_eo_v33_k<LP, SP, false><<<vhb, 256, 0, stream>>>(U_eo, r_sm, x_sm, L, kappa, dagger, 1, w);
        }
    }
    add_scaled_eo_to_eo_f32_k<SP><<<eo_grid, 256, 0, stream>>>(z_eo, x_sm, d_norm2, inv_sqrt_N, L);
}

static void launch_smoother(
    int link_prec, int spin_prec, const void* U_eo, const float2* r_eo, float2* z_eo,
    void* r_sm, void* x_sm, const float* d_norm2, float inv_sqrt_N,
    int L, float kappa, int dagger, int nu_post, float w, cudaStream_t stream
) {
    int code = link_prec * 3 + spin_prec;
    switch (code) {
        case 0: launch_smoother_t<0,0>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 1: launch_smoother_t<0,1>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 2: launch_smoother_t<0,2>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 3: launch_smoother_t<1,0>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 4: launch_smoother_t<1,1>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 5: launch_smoother_t<1,2>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 6: launch_smoother_t<2,0>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 7: launch_smoother_t<2,1>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
        case 8: launch_smoother_t<2,2>(U_eo,r_eo,z_eo,r_sm,x_sm,d_norm2,inv_sqrt_N,L,kappa,dagger,nu_post,w,stream); break;
    }
}

static void apply_vcycle_v33_impl(
    const void* U_eo, int link_prec, int spin_prec,
    const void* P_v, const float* P_sc, int p_prec,
    const half2* Dc_soa_f16, const float2* r_eo, float2* z_eo,
    void* x_eo_sm, void* r_eo_sm, float2* cp, float* d_st,
    int L, int K_ch, float kappa, int dagger,
    int nu_post, float omega_sor, int coarse_iters, cudaStream_t stream
) {
    const int V = L * L * L * L, N12 = 12 * V;
    const int Lb = L >> 2, Nb = Lb * Lb * Lb * Lb, Nc = 2 * K_ch, N_c = Nb * Nc;
    const float inv_sqrt_N = 1.0f / sqrtf((float)N12);

    if (nu_post > 0) cudaMemsetAsync(d_st + 16, 0, sizeof(float), stream);
    launch_restrict(p_prec, P_v, P_sc, r_eo, cp + 0 * N_c, nu_post > 0 ? (d_st + 16) : nullptr, Nb, L, K_ch, stream);
    coarse_graph_cache().launch(Dc_soa_f16, cp, d_st, Lb, Nc, dagger, coarse_iters, stream);
    launch_prolong(p_prec, P_v, P_sc, cp + 1 * N_c, z_eo, Nb, L, K_ch, stream);
    if (nu_post > 0) {
        const float w = (omega_sor > 0.f) ? omega_sor : 1.0f;
        launch_smoother(link_prec, spin_prec, U_eo, r_eo, z_eo, r_eo_sm, x_eo_sm, d_st + 16, inv_sqrt_N, L, kappa, dagger, nu_post, w, stream);
    }
}

} // anonymous namespace

extern "C" {

void v3_pack_gauge_eo(const void* U_f32, void* U_eo_f32, void* U_eo_h, void* U_eo_f8, void* U_eo_f4, int L, void* stream_ptr) {
    int V = L * L * L * L;
    pack_gauge_f32_to_eo_k<<<(V + 255) / 256, 256, 0, (cudaStream_t)stream_ptr>>>(
        (const float2*)U_f32, (float2*)U_eo_f32, (uint2*)U_eo_h, (uint32_t*)U_eo_f8, (uint16_t*)U_eo_f4, L
    );
}

void v3_prepare_P_and_Dc_soa(
    const void* P_h_soa, void* P_fp8_u32, void* P_scale_fp8,
    void* P_fp4_u16, void* P_scale_fp4,
    const void* Dc_aos_f16, void* Dc_soa_f16,
    int L, int K_ch, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    int Lb = L >> 2, Nb = Lb * Lb * Lb * Lb, Nc = 2 * K_ch;
    if (P_fp8_u32 || P_fp4_u16) {
        pack_P_h_to_fp8_fp4_k<<<Nb * Nc, 256, 0, s>>>(
            (const half2*)P_h_soa, (uint32_t*)P_fp8_u32, (float*)P_scale_fp8,
            (uint16_t*)P_fp4_u16, (float*)P_scale_fp4, Nb, Nc
        );
    }
    size_t total = (size_t)Nb * 9 * Nc * Nc;
    transpose_Dc_to_soa_k<<<(int)((total + 255) / 256), 256, 0, s>>>((const half2*)Dc_aos_f16, (half2*)Dc_soa_f16, Nb, Nc);
}

void v3_apply_vcycle(
    const void* U_eo, int link_prec, int spin_prec,
    const void* P_v, const void* P_scale_eff, int p_prec,
    const void* Dc_soa_f16,
    const void* r_in_lex, void* z_out_lex,
    void* r_eo_tmp, void* z_eo_tmp,
    void* x_eo_sm, void* r_eo_sm, void* cp, void* d_st,
    int L, int K_ch, float kappa, int dagger,
    int nu_post, float omega_sor, int coarse_iters, void* stream_ptr
) {
    cudaStream_t s = (cudaStream_t)stream_ptr;
    int V = L * L * L * L, vb = (V + 255) / 256;
    spinor_lex_to_eo_k<<<vb, 256, 0, s>>>((const float2*)r_in_lex, (float2*)r_eo_tmp, L);
    apply_vcycle_v33_impl(
        U_eo, link_prec, spin_prec, P_v, (const float*)P_scale_eff, p_prec,
        (const half2*)Dc_soa_f16, (const float2*)r_eo_tmp, (float2*)z_eo_tmp,
        x_eo_sm, r_eo_sm, (float2*)cp, (float*)d_st,
        L, K_ch, kappa, dagger, nu_post, omega_sor, coarse_iters, s
    );
    spinor_eo_to_lex_k<<<vb, 256, 0, s>>>((const float2*)z_eo_tmp, (float2*)z_out_lex, L);
}

int v3_solve_pbicgstab_2level(
    const void* U_eo_f32_v, const void* U_eo_v, int link_prec, int spin_prec,
    const void* P_v, const void* P_scale_eff_v, int p_prec,
    const void* Dc_soa_f16_v,
    const void* b_lex_v, void* x_lex_v,
    void* r_v, void* tmp_v, void* Z_pool_v, void* C_pool_v,
    void* x_eo_sm_v, void* r_eo_sm_v, void* c_pool_v, void* d_st_v,
    int L, int K_ch, float kappa, int dagger,
    float tol, int max_iter,
    int nu_post, float omega_sor, int coarse_iters,
    float* out_true_res, void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int V = L * L * L * L, Vh = V >> 1, N12 = 12 * V;
    const int rb = 256, rt = 256, vb = (V + 255) / 256, vhb = (Vh + 255) / 256;
    dim3 eo_grid(2, vhb);

    const float2* U_eo_f32 = (const float2*)U_eo_f32_v;
    const half2*  Dc_soa   = (const half2*)Dc_soa_f16_v;

    float2* r     = (float2*)r_v;
    float2* x_eo  = (float2*)tmp_v;
    float2* r0    = (float2*)Z_pool_v + (size_t)0 * N12;
    float2* p     = (float2*)Z_pool_v + (size_t)1 * N12;
    float2* p_hat = (float2*)Z_pool_v + (size_t)2 * N12;
    float2* s_hat = (float2*)Z_pool_v + (size_t)3 * N12;
    float2* v     = (float2*)C_pool_v + (size_t)0 * N12;
    float2* b_eo  = (float2*)C_pool_v + (size_t)1 * N12;
    float2* t_vec = (float2*)C_pool_v + (size_t)2 * N12;
    float2* cp    = (float2*)c_pool_v;
    float*  d_st  = (float*)d_st_v;
    float*  ost   = d_st + 32;

    spinor_lex_to_eo_k<<<vb, 256, 0, stream>>>((const float2*)b_lex_v, b_eo, L);

    cudaMemsetAsync(d_st + 60, 0, sizeof(float), stream);
    pbicg_v3_init_k<<<rb, rt, 0, stream>>>(b_eo, x_eo, r, r0, p, v, ost, d_st + 60, N12);
    float bnorm = sqrtf(fmaxf(read_f1_v3(d_st + 60, stream), 1e-30f));
    float target2 = (tol * bnorm) * (tol * bnorm);

    int it = 0, restart_it = 0;
    float r2 = bnorm * bnorm;
    for (; it < max_iter && r2 > target2; ++it, ++restart_it) {
        coarse_bicg_p_v2_k<<<rb, rt, 0, stream>>>(p, r, v, ost, N12, restart_it);

        apply_vcycle_v33_impl(
            U_eo_v, link_prec, spin_prec, P_v, (const float*)P_scale_eff_v, p_prec, Dc_soa,
            p, p_hat, x_eo_sm_v, r_eo_sm_v, cp, d_st, L, K_ch, kappa, dagger,
            nu_post, omega_sor, coarse_iters, stream
        );
        // Fast unfused EO D_f32 (~2.05 ms) + float4 cdot (~0.42 ms) — 1.25 ms faster than 94-reg fused kernel!
        wilson_eo_f32_pure_k<<<eo_grid, 256, 0, stream>>>(U_eo_f32, p_hat, v, L, kappa, dagger);
        cdot_f4_k<<<rb, rt, 0, stream>>>(r0, v, ost + 10, N12);

        coarse_bicg_s_v2_k<<<rb, rt, 0, stream>>>(r, r, v, ost, N12);

        apply_vcycle_v33_impl(
            U_eo_v, link_prec, spin_prec, P_v, (const float*)P_scale_eff_v, p_prec, Dc_soa,
            r, s_hat, x_eo_sm_v, r_eo_sm_v, cp, d_st, L, K_ch, kappa, dagger,
            nu_post, omega_sor, coarse_iters, stream
        );
        wilson_eo_f32_pure_k<<<eo_grid, 256, 0, stream>>>(U_eo_f32, s_hat, t_vec, L, kappa, dagger);
        norm_cdot_f4_k<<<rb, rt, 0, stream>>>(t_vec, r, ost + 12, N12);

        cudaMemsetAsync(d_st + 60, 0, sizeof(float), stream);
        pbicg_v3_xr_norm_rho_inplace_k<<<rb, rt, 0, stream>>>(x_eo, r, p_hat, s_hat, t_vec, r0, ost, d_st + 60, N12);
        r2 = read_f1_v3(d_st + 60, stream);
        if (!isfinite(r2)) break;
        if (r2 <= target2) {
            wilson_eo_f32_pure_k<<<eo_grid, 256, 0, stream>>>(U_eo_f32, x_eo, t_vec, L, kappa, dagger);
            cudaMemsetAsync(d_st + 60, 0, sizeof(float), stream);
            pbicg_v3_sub_norm_k<<<rb, rt, 0, stream>>>(b_eo, t_vec, r, d_st + 60, N12);
            r2 = read_f1_v3(d_st + 60, stream);
            if (r2 > target2) {
                cudaMemcpyAsync(r0, r, (size_t)N12 * sizeof(float2), cudaMemcpyDeviceToDevice, stream);
                cudaMemsetAsync(p, 0, (size_t)N12 * sizeof(float2), stream);
                cudaMemsetAsync(v, 0, (size_t)N12 * sizeof(float2), stream);
                cudaMemsetAsync(ost, 0, 16 * sizeof(float), stream);
                cdot_f4_k<<<rb, rt, 0, stream>>>(r0, r, ost + 0, N12);
                restart_it = -1;
            }
        }
    }
    wilson_eo_f32_pure_k<<<eo_grid, 256, 0, stream>>>(U_eo_f32, x_eo, t_vec, L, kappa, dagger);
    cudaMemsetAsync(d_st + 60, 0, sizeof(float), stream);
    pbicg_v3_sub_norm_k<<<rb, rt, 0, stream>>>(b_eo, t_vec, r, d_st + 60, N12);
    r2 = read_f1_v3(d_st + 60, stream);
    *out_true_res = sqrtf(fmaxf(r2, 0.f)) / bnorm;
    spinor_eo_to_lex_k<<<vb, 256, 0, stream>>>(x_eo, (float2*)x_lex_v, L);
    return it;
}

void v3_profile_vcycle_breakdown(
    const void* U_eo_f32_v, const void* U_eo_v, int link_prec, int spin_prec,
    const void* P_v, const void* P_scale_eff_v, int p_prec,
    const void* Dc_soa_f16_v,
    const void* r_in_lex_v, void* z_out_lex_v,
    void* r_eo_v, void* z_eo_v, void* tmp_eo_v, void* x_eo_sm_v, void* r_eo_sm_v, void* cp_v, void* d_st_v,
    int L, int K_ch, float kappa, int dagger, int nu_post, float omega_sor, int coarse_iters, int n_rep
) {
    cudaStream_t stream = 0;
    const int V = L * L * L * L, Vh = V >> 1, N12 = 12 * V;
    const int Lb = L >> 2, Nb = Lb * Lb * Lb * Lb, Nc = 2 * K_ch, N_c = Nb * Nc;
    const int vb = (V + 255) / 256, vhb = (Vh + 255) / 256;
    dim3 eo_grid(2, vhb);
    const float inv_sqrt_N = 1.0f / sqrtf((float)N12);

    const float2* U_eo_f32 = (const float2*)U_eo_f32_v;
    const half2*  Dc_soa = (const half2*)Dc_soa_f16_v;
    float2* r_eo = (float2*)r_eo_v;
    float2* z_eo = (float2*)z_eo_v;
    float2* tmp_eo = (float2*)tmp_eo_v;
    float2* cp = (float2*)cp_v;
    float* d_st = (float*)d_st_v;
    const float* P_sc = (const float*)P_scale_eff_v;

    spinor_lex_to_eo_k<<<vb, 256, 0, stream>>>((const float2*)r_in_lex_v, r_eo, L);
    apply_vcycle_v33_impl(U_eo_v, link_prec, spin_prec, P_v, P_sc, p_prec, Dc_soa, r_eo, z_eo, x_eo_sm_v, r_eo_sm_v, cp, d_st, L, K_ch, kappa, dagger, nu_post, omega_sor, coarse_iters, stream);
    cudaDeviceSynchronize();

    auto time_fn = [&](auto fn) -> float {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, stream);
        for (int i = 0; i < n_rep; ++i) fn();
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return ms / (float)n_rep;
    };

    float t_restrict = time_fn([&]() {
        cudaMemsetAsync(d_st + 16, 0, sizeof(float), stream);
        launch_restrict(p_prec, P_v, P_sc, r_eo, cp, d_st + 16, Nb, L, K_ch, stream);
    });
    float t_coarse_1mv = time_fn([&]() {
        coarse_matvec_9pt_soa_f16_k<<<(N_c + 255) / 256, 256, 0, stream>>>(Dc_soa, cp, cp + N_c, Lb, Nc, dagger);
    });
    float t_coarse = time_fn([&]() {
        coarse_graph_cache().launch(Dc_soa, cp, d_st, Lb, Nc, dagger, coarse_iters, stream);
    });
    float t_prolong = time_fn([&]() {
        launch_prolong(p_prec, P_v, P_sc, cp + N_c, z_eo, Nb, L, K_ch, stream);
    });
    float t_smoother = time_fn([&]() {
        launch_smoother(link_prec, spin_prec, U_eo_v, r_eo, z_eo, r_eo_sm_v, x_eo_sm_v, d_st + 16, inv_sqrt_N, L, kappa, dagger, nu_post, omega_sor, stream);
    });
    float t_vcycle = time_fn([&]() {
        apply_vcycle_v33_impl(U_eo_v, link_prec, spin_prec, P_v, P_sc, p_prec, Dc_soa, r_eo, z_eo, x_eo_sm_v, r_eo_sm_v, cp, d_st, L, K_ch, kappa, dagger, nu_post, omega_sor, coarse_iters, stream);
    });
    float t_D_eo = time_fn([&]() {
        wilson_eo_f32_pure_k<<<eo_grid, 256, 0, stream>>>(U_eo_f32, z_eo, tmp_eo, L, kappa, dagger);
    });
    float t_dot_f4 = time_fn([&]() {
        norm_cdot_f4_k<<<256, 256, 0, stream>>>(tmp_eo, r_eo, d_st + 44, N12);
    });
    spinor_eo_to_lex_k<<<vb, 256, 0, stream>>>(z_eo, (float2*)z_out_lex_v, L);

    const char* ln[3] = {"FP16", "FP8", "NVFP4"};
    const char* sn[3] = {"FP16", "INT8-Q", "FP8"};
    const char* pn[3] = {"FP16", "FP8", "NVFP4"};
    printf("  [v3.3 | U=%-5s S=%-6s P=%-5s] Vcyc=%6.2f ms (R=%.2f C=%.2f[1mv=%.3f] P=%.2f Sm=%.2f) | D_eo=%.2f + dot=%.2f ms\n",
           ln[link_prec], sn[spin_prec], pn[p_prec], t_vcycle, t_restrict, t_coarse, t_coarse_1mv, t_prolong, t_smoother, t_D_eo, t_dot_f4);
    fflush(stdout);
}

} // extern "C"
