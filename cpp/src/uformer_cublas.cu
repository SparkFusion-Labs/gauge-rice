#include "gauge_rice/uformer_cublas.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

// External proven sm_121 fine-decoder kernels from uformer_fast_cuda.cu
extern "C" {
void uformer_m_inv_bf16(const void* Mr, const void* Mi, void* out_inv, int total_sites, void* stream_ptr);
void uformer_m_inv_bf16_f16(const void* Mr, const void* Mi, void* out_inv, int total_sites, void* stream_ptr);
void uformer_combine_V_W(
    const void* cw, const void* sp_mod, const void* base_r_tbl,
    const void* Mr, const void* Mi, const void* V_blk, void* Phi_k_out,
    int Nb, int M_learn, void* stream_ptr
);
void uformer_combine_V_W_f16(
    const void* cw, const void* sp_mod, const void* base_r_tbl,
    const void* Mr, const void* Mi, const void* V_blk, void* Phi_k_out,
    int Nb, int M_learn, void* stream_ptr
);
}

namespace gauge_rice {

namespace {

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
    } \
} while(0)

#define CUBLAS_CHECK(expr) do { \
    cublasStatus_t _s = (expr); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS error code ") + std::to_string((int)_s) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
    } \
} while(0)

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// 1. Fused Fine->Coarse Block Pooling + s_blk / V_blk re-layout
//    Grid: (Nb), Block: (256)
__global__ void block_pool_252_bf16_k(
    const float*         __restrict__ s_grid,    // (V, 28) FP32 lex
    const float2*        __restrict__ V_tree,    // (V, 9) float2 lex
    const __nv_bfloat16* __restrict__ m_inv,     // (Nb, 256, 42) BF16
    const float*         __restrict__ dipoles_4, // (4, 256) FP32
    __nv_bfloat16*       __restrict__ s_blk,     // (Nb, 256, 28) BF16
    float2*              __restrict__ V_blk,     // (Nb, 256, 9) float2
    __nv_bfloat16*       __restrict__ blk_feat,  // (Nb, 252) BF16
    int L, int Lb
) {
    int b = blockIdx.x;
    int loc = threadIdx.x; // 0..255
    int tmp = b;
    int bx = tmp % Lb; tmp /= Lb;
    int by = tmp % Lb; tmp /= Lb;
    int bz = tmp % Lb; tmp /= Lb;
    int bt = tmp;

    int lx = loc & 3;
    int ly = (loc >> 2) & 3;
    int lz = (loc >> 4) & 3;
    int lt = (loc >> 6) & 3;

    int x = (bx << 2) + lx;
    int y = (by << 2) + ly;
    int z = (bz << 2) + lz;
    int t = (bt << 2) + lt;
    size_t lex = (((size_t)t * L + z) * L + y) * L + x;

    // Copy V_tree[lex] -> V_blk[b, loc]
    size_t vb_off = ((size_t)b * 256 + loc) * 9;
    size_t vl_off = lex * 9;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        V_blk[vb_off + j] = __ldg(&V_tree[vl_off + j]);
    }

    // Load dipoles for this local site
    float d0 = dipoles_4[0 * 256 + loc];
    float d1 = dipoles_4[1 * 256 + loc];
    float d2 = dipoles_4[2 * 256 + loc];
    float d3 = dipoles_4[3 * 256 + loc];

    __shared__ float smem[8];
    int lane = loc & 31;
    int warp = loc >> 5;

    auto block_reduce = [&](float val) -> float {
        val = warp_sum(val);
        if (lane == 0) smem[warp] = val;
        __syncthreads();
        float out = 0.0f;
        if (warp == 0) {
            out = (lane < 8) ? smem[lane] : 0.0f;
            out = warp_sum(out);
            if (lane == 0) smem[0] = out;
        }
        __syncthreads();
        float ret = smem[0];
        __syncthreads();
        return ret;
    };

    size_t sb_off = ((size_t)b * 256 + loc) * 28;
    size_t sg_off = lex * 28;
    size_t bf_off = (size_t)b * 252;

    // 28 scalar channels: copy to s_blk, compute mean, std, and 4 dipoles
    for (int c = 0; c < 28; ++c) {
        __nv_bfloat16 bv = __float2bfloat16(__ldg(&s_grid[sg_off + c]));
        s_blk[sb_off + c] = bv;
        float v = __bfloat162float(bv);
        float sum1 = block_reduce(v);
        float mean = sum1 * (1.0f / 256.0f);
        float diff = v - mean;
        float sum2 = block_reduce(diff * diff);
        float stdv = sqrtf(fmaxf(sum2 * (1.0f / 256.0f), 0.0f));
        float dip0 = block_reduce(d0 * v) * (1.0f / 256.0f);
        float dip1 = block_reduce(d1 * v) * (1.0f / 256.0f);
        float dip2 = block_reduce(d2 * v) * (1.0f / 256.0f);
        float dip3 = block_reduce(d3 * v) * (1.0f / 256.0f);
        if (loc == 0) {
            blk_feat[bf_off + c]               = __float2bfloat16(mean);
            blk_feat[bf_off + 28 + c]          = __float2bfloat16(stdv);
            blk_feat[bf_off + 56 + 0 * 28 + c] = __float2bfloat16(dip0);
            blk_feat[bf_off + 56 + 1 * 28 + c] = __float2bfloat16(dip1);
            blk_feat[bf_off + 56 + 2 * 28 + c] = __float2bfloat16(dip2);
            blk_feat[bf_off + 56 + 3 * 28 + c] = __float2bfloat16(dip3);
        }
    }

    // 42 matrix invariant channels: mean & std
    size_t mi_off = ((size_t)b * 256 + loc) * 42;
    for (int c = 0; c < 42; ++c) {
        float v = __bfloat162float(__ldg(&m_inv[mi_off + c]));
        float mean = block_reduce(v) * (1.0f / 256.0f);
        float diff = v - mean;
        float stdv = sqrtf(fmaxf(block_reduce(diff * diff) * (1.0f / 256.0f), 0.0f));
        if (loc == 0) {
            blk_feat[bf_off + 168 + c]      = __float2bfloat16(mean);
            blk_feat[bf_off + 168 + 42 + c] = __float2bfloat16(stdv);
        }
    }
}

// 2. RMSNorm (BF16 -> BF16, FP32 accumulation, eps = 1e-6)
//    Grid: (N_rows), Block: (min(256, next_pow2))
__global__ void rmsnorm_bf16_k(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16*       __restrict__ out,
    int N_rows, int D
) {
    int row = blockIdx.x;
    if (row >= N_rows) return;
    const __nv_bfloat16* xr = in + (size_t)row * D;
    __nv_bfloat16* yr = out + (size_t)row * D;

    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        s = fmaf(v, v, s);
    }
    __shared__ float smem[8];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) smem[0] = rsqrtf(t / (float)D + 1e-6f);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv_rms);
    }
}

// 3. Periodic 4D ±1 neighbor average on (Lb, Lb, Lb, Lb, D)
__global__ void periodic_4d_roll_avg_bf16_k(
    const __nv_bfloat16* __restrict__ xn,
    __nv_bfloat16*       __restrict__ p_out,
    __nv_bfloat16*       __restrict__ m_out,
    int Lb, int D
) {
    int Nb = Lb * Lb * Lb * Lb;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)Nb * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int b = (int)(idx / D);
    int tmp = b;
    int bx = tmp % Lb; tmp /= Lb;
    int by = tmp % Lb; tmp /= Lb;
    int bz = tmp % Lb; tmp /= Lb;
    int bt = tmp;

    auto flat = [&](int t, int z, int y, int x) -> size_t {
        return (size_t)((((t * Lb + z) * Lb + y) * Lb) + x) * D + d;
    };
    int tp = (bt + 1 == Lb) ? 0 : bt + 1, tm = (bt == 0) ? Lb - 1 : bt - 1;
    int zp = (bz + 1 == Lb) ? 0 : bz + 1, zm = (bz == 0) ? Lb - 1 : bz - 1;
    int yp = (by + 1 == Lb) ? 0 : by + 1, ym = (by == 0) ? Lb - 1 : by - 1;
    int xp = (bx + 1 == Lb) ? 0 : bx + 1, xm = (bx == 0) ? Lb - 1 : bx - 1;

    // torch.roll(xn, -1, dim) brings index +1 into index 0 -> p_out uses +1 neighbors!
    float p = 0.25f * (
        __bfloat162float(__ldg(&xn[flat(tp, bz, by, bx)])) +
        __bfloat162float(__ldg(&xn[flat(bt, zp, by, bx)])) +
        __bfloat162float(__ldg(&xn[flat(bt, bz, yp, bx)])) +
        __bfloat162float(__ldg(&xn[flat(bt, bz, by, xp)]))
    );
    float m = 0.25f * (
        __bfloat162float(__ldg(&xn[flat(tm, bz, by, bx)])) +
        __bfloat162float(__ldg(&xn[flat(bt, zm, by, bx)])) +
        __bfloat162float(__ldg(&xn[flat(bt, bz, ym, bx)])) +
        __bfloat162float(__ldg(&xn[flat(bt, bz, by, xm)]))
    );
    p_out[idx] = __float2bfloat16(p);
    m_out[idx] = __float2bfloat16(m);
}

// 4. Fused elementwise helpers (bias, SiLU, residual, SwiGLU)
__global__ void add_bias_silu_bf16_k(__nv_bfloat16* __restrict__ x, const float* __restrict__ bias, int rows, int D, bool apply_silu) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * D;
    if (idx >= total) return;
    float v = __bfloat162float(x[idx]) + (bias ? bias[idx % D] : 0.0f);
    if (apply_silu) v = v / (1.0f + expf(-v));
    x[idx] = __float2bfloat16(v);
}

__global__ void add_res_bias_bf16_k(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ add, const float* __restrict__ bias, int rows, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * D;
    if (idx >= total) return;
    float v = __bfloat162float(dst[idx]) + __bfloat162float(add[idx]) + (bias ? bias[idx % D] : 0.0f);
    dst[idx] = __float2bfloat16(v);
}

__global__ void swiglu_bf16_k(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float va = __bfloat162float(a[idx]);
    float vb = __bfloat162float(b[idx]);
    float out = (va / (1.0f + expf(-va))) * vb;
    a[idx] = __float2bfloat16(out);
}

__global__ void cast_f32_to_bf16_k(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16(in[idx]);
}

// 5. Q/K per-head RMSNorm on qkv: (Nb, 3, heads, dh) in-place
//    Grid: (Nb * 2 * heads), Block: (64)
__global__ void qk_rmsnorm_bf16_k(__nv_bfloat16* __restrict__ qkv, int Nb, int heads, int dh) {
    int gid = blockIdx.x;
    int h = gid % heads;
    int qk = (gid / heads) & 1; // 0 = Q, 1 = K
    int b = gid / (2 * heads);
    if (b >= Nb) return;
    __nv_bfloat16* ptr = qkv + (((size_t)b * 3 + qk) * heads + h) * dh;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        float v = __bfloat162float(ptr[i]);
        s = fmaf(v, v, s);
    }
    __shared__ float smem[4];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) smem[0] = rsqrtf(t / (float)dh + 1e-6f);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        ptr[i] = __float2bfloat16(__bfloat162float(ptr[i]) * inv_rms);
    }
}

// 6. Exact 4D Axial Scaled Dot-Product Attention (1 axis per launch, accumulates 0.25*out into ax_f32!)
//    Supports rope_mode: 0=none (EXP08), 1=axial (EXP14B), 3=phys_axial (EXP16A, kappa-calibrated, Nyquist-safe, floor zero-masked!)
//    Grid: (Lb^3, heads), Block: (blockDim.x >= dh, multiple of 32; supports Lb <= 32, dh <= 128)
__global__ void axial_axis_sdpa_k(
    const __nv_bfloat16* __restrict__ qkv,    // (Nb, 3, heads, dh)
    float*               __restrict__ ax_f32, // (Nb, heads, dh)
    int Lb, int heads, int dh, int axis, bool zero_first,
    int rope_mode, float kappa
) {
    int fiber = blockIdx.x;
    int h = blockIdx.y;
    int Lb3 = Lb * Lb * Lb;
    if (fiber >= Lb3) return;

    // Decode the 3 coordinates orthogonal to `axis`
    int c2 = fiber % Lb; int t0 = fiber / Lb;
    int c1 = t0 % Lb;    int c0 = t0 / Lb;

    auto token_idx = [&](int s) -> int {
        int tt, zz, yy, xx;
        if (axis == 0)      { tt = s;  zz = c0; yy = c1; xx = c2; }
        else if (axis == 1) { tt = c0; zz = s;  yy = c1; xx = c2; }
        else if (axis == 2) { tt = c0; zz = c1; yy = s;  xx = c2; }
        else                { tt = c0; zz = c1; yy = c2; xx = s;  }
        return (((tt * Lb + zz) * Lb + yy) * Lb) + xx;
    };

    extern __shared__ float smem_all[];
    float* sQ = smem_all;                       // [Lb * dh]
    float* sK = sQ + Lb * dh;                   // [Lb * dh]
    float* sV = sK + Lb * dh;                   // [Lb * dh]
    float* sScore = sV + Lb * dh;               // [Lb * Lb]

    // Cooperative load of Q, K, V along fiber of length Lb
    int tid = threadIdx.x;
    int n_elem = Lb * dh;
    for (int idx = tid; idx < n_elem; idx += blockDim.x) {
        int s = idx / dh;
        int d = idx % dh;
        int tok = token_idx(s);
        size_t base = ((size_t)tok * 3 * heads + h) * dh;
        sQ[idx] = __bfloat162float(__ldg(&qkv[base + d]));
        sK[idx] = __bfloat162float(__ldg(&qkv[base + (size_t)heads * dh + d]));
        sV[idx] = __bfloat162float(__ldg(&qkv[base + (size_t)2 * heads * dh + d]));
    }
    __syncthreads();

    // Optional Exact Toroidal Periodic 1D RoPE (matches gauge_rice_uformer.py _periodic_rope_cos_sin_1d bit-for-bit!)
    if (rope_mode == 1 || rope_mode == 3) {
        const float PI_F = 3.14159265358979323846f;
        const int half_dim = dh >> 1;
        const float denom = (float)((half_dim > 1) ? (half_dim - 1) : 1);
        const float log_w0 = logf(PI_F / 8.0f);
        float scale_k = 1.0f;
        float log_w1 = logf(PI_F);
        int k_max = (Lb / 2 > 1) ? (Lb / 2) : 1;
        if (rope_mode == 3) {
            const float kc = 0.16035f;
            float ratio = fmaxf(kc - kappa, 1e-4f) / (kc - 0.1595f);
            scale_k = fmaxf(0.70f, fminf(1.15f, 1.0f + 0.15f * logf(ratio)));
            log_w1 = logf(0.75f * PI_F);
            k_max = (Lb > 1) ? ((Lb - 1) / 2) : 0; // Strictly below Nyquist Lb/2!
        }
        const int n_rot = Lb * half_dim;
        for (int p = tid; p < n_rot; p += blockDim.x) {
            int s = p / half_dim;
            int j = p % half_dim;
            float omega_phys = expf(log_w0 + ((float)j / denom) * (log_w1 - log_w0)) * scale_k;
            float k_int;
            if (rope_mode == 3) {
                k_int = floorf(omega_phys * ((float)Lb / (2.0f * PI_F)) + 1e-4f);
                k_int = fmaxf(0.0f, fminf((float)k_max, k_int));
            } else {
                k_int = rintf(omega_phys * ((float)Lb / (2.0f * PI_F)));
                k_int = fmaxf(1.0f, fminf((float)k_max, k_int));
            }
            float angle = (float)s * ((2.0f * PI_F / (float)Lb) * k_int);
            float cs, sn;
            __sincosf(angle, &sn, &cs);
            int i0 = s * dh + (j << 1);
            float q0 = sQ[i0], q1 = sQ[i0 + 1];
            sQ[i0]     = fmaf(q0, cs, -q1 * sn);
            sQ[i0 + 1] = fmaf(q0, sn,  q1 * cs);
            float k0 = sK[i0], k1 = sK[i0 + 1];
            sK[i0]     = fmaf(k0, cs, -k1 * sn);
            sK[i0 + 1] = fmaf(k0, sn,  k1 * cs);
        }
        __syncthreads();
    }

    float scale = rsqrtf((float)dh);
    // Compute attention scores S[i, j] = (Q[i] . K[j]) / sqrt(dh)
    int n_pairs = Lb * Lb;
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        int i = p / Lb;
        int j = p % Lb;
        float dot = 0.0f;
        const float* qi = sQ + i * dh;
        const float* kj = sK + j * dh;
        #pragma unroll 4
        for (int d = 0; d < dh; ++d) dot = fmaf(qi[d], kj[d], dot);
        sScore[p] = dot * scale;
    }
    __syncthreads();

    // Row-wise softmax over j in 0..Lb-1
    if (tid < Lb) {
        float* row = sScore + tid * Lb;
        float mx = row[0];
        for (int j = 1; j < Lb; ++j) mx = fmaxf(mx, row[j]);
        float sum = 0.0f;
        for (int j = 0; j < Lb; ++j) {
            float e = expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        float inv = 1.0f / fmaxf(sum, 1e-20f);
        for (int j = 0; j < Lb; ++j) row[j] *= inv;
    }
    __syncthreads();

    // Compute output = 0.25 * sum_j softmax[i, j] * V[j]
    for (int idx = tid; idx < n_elem; idx += blockDim.x) {
        int i = idx / dh;
        int d = idx % dh;
        const float* w = sScore + i * Lb;
        float acc = 0.0f;
        for (int j = 0; j < Lb; ++j) acc = fmaf(w[j], sV[j * dh + d], acc);
        int tok = token_idx(i);
        size_t out_off = ((size_t)tok * heads + h) * dh + d;
        if (zero_first) ax_f32[out_off] = 0.25f * acc;
        else            ax_f32[out_off] += 0.25f * acc;
    }
}

// 7. Compute sp_mod: (Nb, 256, n_out * 2) BF16 directly from sp_w (Nb, n_out*2, 15) & spatial_15 (256, 15)
__global__ void compute_sp_mod_bf16_k(
    const __nv_bfloat16* __restrict__ sp_w,       // (Nb, n_out*2, 15)
    const float*         __restrict__ spatial_15, // (256, 15)
    __nv_bfloat16*       __restrict__ sp_mod,     // (Nb, 256, n_out*2)
    int Nb, int n_out2
) {
    int b = blockIdx.x;
    int loc = threadIdx.x; // 0..255
    if (b >= Nb) return;
    float sp[15];
    #pragma unroll
    for (int m = 0; m < 15; ++m) sp[m] = spatial_15[loc * 15 + m];

    const __nv_bfloat16* wb = sp_w + (size_t)b * n_out2 * 15;
    __nv_bfloat16* ob = sp_mod + ((size_t)b * 256 + loc) * n_out2;
    for (int c = 0; c < n_out2; ++c) {
        const __nv_bfloat16* wc = wb + (size_t)c * 15;
        float acc = 0.0f;
        #pragma unroll
        for (int m = 0; m < 15; ++m) acc = fmaf(__bfloat162float(wc[m]), sp[m], acc);
        ob[c] = __float2bfloat16(acc);
    }
}

// 8. Build fine MLP input chunk: [s_blk(28), m_inv(42), spatial_15(15)] -> (bc*256, 85) BF16
__global__ void build_fine_in_bf16_k(
    const __nv_bfloat16* __restrict__ s_blk_off,
    const __nv_bfloat16* __restrict__ m_inv_off,
    const float*         __restrict__ spatial_15,
    __nv_bfloat16*       __restrict__ fin_out,
    int total_sites
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= total_sites) return;
    int loc = s & 255;
    const __nv_bfloat16* sb = s_blk_off + (size_t)s * 28;
    const __nv_bfloat16* mi = m_inv_off + (size_t)s * 42;
    const float* sp = spatial_15 + loc * 15;
    __nv_bfloat16* out = fin_out + (size_t)s * 85;
    #pragma unroll
    for (int i = 0; i < 28; ++i) out[i] = sb[i];
    #pragma unroll
    for (int i = 0; i < 42; ++i) out[28 + i] = mi[i];
    #pragma unroll
    for (int i = 0; i < 15; ++i) out[70 + i] = __float2bfloat16(sp[i]);
}

// 9. Fused fine_mlp bias + SiLU + FiLM (scale=1+0.5*tanh(f0), shift=f1) + SiLU
__global__ void fine_film_silu_bf16_k(
    __nv_bfloat16*       __restrict__ hf,      // (bc*256, d_fine)
    const float*         __restrict__ mlp_b,   // (d_fine)
    const __nv_bfloat16* __restrict__ film,    // (bc, 2, d_fine)
    int total_sites, int d_fine
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)total_sites * d_fine;
    if (idx >= total) return;
    int d = (int)(idx % d_fine);
    int s = (int)(idx / d_fine);
    int b = s >> 8;
    float v = __bfloat162float(hf[idx]) + mlp_b[d];
    v = v / (1.0f + expf(-v)); // fine_mlp SiLU
    float f0 = __bfloat162float(film[((size_t)b * 2 + 0) * d_fine + d]);
    float f1 = __bfloat162float(film[((size_t)b * 2 + 1) * d_fine + d]);
    float sc = 1.0f + 0.5f * tanhf(f0);
    float u = v * sc + f1;
    u = u / (1.0f + expf(-u)); // outer FiLM SiLU
    hf[idx] = __float2bfloat16(u);
}

// 10. Exact 12-Step Newton-Schulz Symmetric Polar G^{-1/2} Block Orthonormalization (Nc=12 or Nc=24 Anchored!)
//     Grid: (Nb, 2) [block, chirality], Block: (256) [loc = 0..255]
//     Max supported K_l <= 12 (Nc <= 24).
__global__ void newton_schulz_polar_blocks_k(
    const float2* __restrict__ Phi_k,   // (Nb, 256, 2, K_l, 6) complex64
    const float2* __restrict__ V_blk,   // (Nb, 256, 9) complex64 (only used if anchor_ape12)
    float2*       __restrict__ P_aos,   // (Nb, 256, Nc, 6) complex64
    int Nb, int K_l, int K_ch, int anchor_ape12
) {
    int b = blockIdx.x;
    int ch = blockIdx.y;
    int loc = threadIdx.x; // 0..255
    if (b >= Nb) return;
    int Nc = 2 * K_ch;

    // Load local Phi(loc, 0..K_l-1, 0..5) into registers
    float pr[12][6], pi[12][6];
    size_t phi_off = (((size_t)b * 256 + loc) * 2 + ch) * K_l * 6;
    for (int k = 0; k < K_l; ++k) {
        #pragma unroll
        for (int sc = 0; sc < 6; ++sc) {
            float2 v = Phi_k[phi_off + k * 6 + sc];
            pr[k][sc] = v.x;
            pi[k][sc] = v.y;
        }
    }

    __shared__ float smem_red[8];
    int lane = loc & 31;
    int warp = loc >> 5;
    auto block_reduce = [&](float val) -> float {
        val = warp_sum(val);
        if (lane == 0) smem_red[warp] = val;
        __syncthreads();
        if (warp == 0) {
            float out = (lane < 8) ? smem_red[lane] : 0.0f;
            out = warp_sum(out);
            if (lane == 0) smem_red[0] = out;
        }
        __syncthreads();
        float ret = smem_red[0];
        __syncthreads();
        return ret;
    };

    // Optional Anchored Subspace Monotonicity: project out P_anc (6 modes = V_blk^T / 16)
    __shared__ float sProj_r[6][12], sProj_i[6][12];
    float vr[9], vi[9];
    if (anchor_ape12) {
        size_t vb = ((size_t)b * 256 + loc) * 9;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            float2 v = V_blk[vb + j];
            vr[j] = v.x * (1.0f / 16.0f);
            vi[j] = v.y * (1.0f / 16.0f);
        }
        // P_anc[a=0..2, sc=0..2] = V^T[a, sc] = V[sc*3 + a], P_anc[a=3..5, sc=3..5] = V^T[a-3, sc-3]
        // Write P_anc directly into P_aos[b, loc, ch*K_ch + 0..5, 0..5]
        size_t p_off = ((size_t)b * 256 + loc) * Nc * 6 + (size_t)(ch * K_ch) * 6;
        for (int a = 0; a < 6; ++a) {
            int ds = (a >= 3) ? 1 : 0;
            int ca = a - ds * 3;
            for (int sc = 0; sc < 6; ++sc) {
                int ds_s = (sc >= 3) ? 1 : 0;
                int cs = sc - ds_s * 3;
                float ar = (ds == ds_s) ? vr[cs * 3 + ca] : 0.0f;
                float ai = (ds == ds_s) ? vi[cs * 3 + ca] : 0.0f;
                P_aos[p_off + a * 6 + sc] = make_float2(ar, ai);
            }
        }
        // Compute proj[a, k] = sum_{loc, sc} conj(P_anc[loc, a, sc]) * Phi[loc, k, sc]
        for (int a = 0; a < 6; ++a) {
            int ds = (a >= 3) ? 1 : 0;
            int ca = a - ds * 3;
            for (int k = 0; k < K_l; ++k) {
                float tr = 0.0f, ti = 0.0f;
                for (int cs = 0; cs < 3; ++cs) {
                    int sc = ds * 3 + cs;
                    float ar = vr[cs * 3 + ca], ai = vi[cs * 3 + ca];
                    tr = fmaf(ar, pr[k][sc], fmaf(ai, pi[k][sc], tr));
                    ti = fmaf(ar, pi[k][sc], fmaf(-ai, pr[k][sc], ti));
                }
                float gr = block_reduce(tr);
                float gi = block_reduce(ti);
                if (loc == 0) { sProj_r[a][k] = gr; sProj_i[a][k] = gi; }
            }
        }
        __syncthreads();
        // Subtract X_anc @ proj
        for (int k = 0; k < K_l; ++k) {
            for (int ds = 0; ds < 2; ++ds) {
                for (int cs = 0; cs < 3; ++cs) {
                    int sc = ds * 3 + cs;
                    float sr = 0.0f, si = 0.0f;
                    for (int ca = 0; ca < 3; ++ca) {
                        int a = ds * 3 + ca;
                        float ar = vr[cs * 3 + ca], ai = vi[cs * 3 + ca];
                        float cr = sProj_r[a][k], ci = sProj_i[a][k];
                        sr = fmaf(ar, cr, fmaf(-ai, ci, sr));
                        si = fmaf(ar, ci, fmaf( ai, cr, si));
                    }
                    pr[k][sc] -= sr;
                    pi[k][sc] -= si;
                }
            }
        }
    }

    // Build K_l x K_l Hermitian Gram matrix G = X^H X + 1e-5 * I
    __shared__ float Yr[12][12], Yi[12][12], Zr[12][12], Zi[12][12], Tr[12][12], Ti[12][12];
    for (int i = 0; i < K_l; ++i) {
        for (int j = i; j < K_l; ++j) {
            float gr = 0.0f, gi = 0.0f;
            #pragma unroll
            for (int sc = 0; sc < 6; ++sc) {
                // conj(Phi_i) * Phi_j
                gr = fmaf(pr[i][sc], pr[j][sc], fmaf(pi[i][sc], pi[j][sc], gr));
                gi = fmaf(pr[i][sc], pi[j][sc], fmaf(-pi[i][sc], pr[j][sc], gi));
            }
            float sr = block_reduce(gr);
            float si = (i == j) ? 0.0f : block_reduce(gi);
            if (loc == 0) {
                if (i == j) sr += 1e-5f;
                Yr[i][j] = sr; Yi[i][j] = si;
                Yr[j][i] = sr; Yi[j][i] = -si;
            }
        }
    }
    __syncthreads();

    // 12-step coupled Newton-Schulz iteration in shared memory (parallelized over K_l x K_l threads!)
    __shared__ float inv_sqrt_tr;
    if (loc == 0) {
        float tr = 0.0f;
        for (int i = 0; i < K_l; ++i) tr += Yr[i][i];
        tr = fmaxf(tr, 1e-6f);
        float inv_tr = 1.0f / tr;
        inv_sqrt_tr = rsqrtf(tr);
        for (int i = 0; i < K_l; ++i) {
            for (int j = 0; j < K_l; ++j) {
                Yr[i][j] *= inv_tr;
                Yi[i][j] *= inv_tr;
                Zr[i][j] = (i == j) ? 1.0f : 0.0f;
                Zi[i][j] = 0.0f;
            }
        }
    }
    __syncthreads();

    int n_mat = K_l * K_l;
    for (int it = 0; it < 12; ++it) {
        // T = 0.5 * (3I - Z @ Y)
        if (loc < n_mat) {
            int i = loc / K_l, j = loc % K_l;
            float cr = 0.0f, ci = 0.0f;
            for (int m = 0; m < K_l; ++m) {
                cr = fmaf(Zr[i][m], Yr[m][j], fmaf(-Zi[i][m], Yi[m][j], cr));
                ci = fmaf(Zr[i][m], Yi[m][j], fmaf( Zi[i][m], Yr[m][j], ci));
            }
            Tr[i][j] = 0.5f * (((i == j) ? 3.0f : 0.0f) - cr);
            Ti[i][j] = -0.5f * ci;
        }
        __syncthreads();

        // Y_new = Y @ T, Z_new = T @ Z
        float nyr = 0.0f, nyi = 0.0f, nzr = 0.0f, nzi = 0.0f;
        if (loc < n_mat) {
            int i = loc / K_l, j = loc % K_l;
            for (int m = 0; m < K_l; ++m) {
                nyr = fmaf(Yr[i][m], Tr[m][j], fmaf(-Yi[i][m], Ti[m][j], nyr));
                nyi = fmaf(Yr[i][m], Ti[m][j], fmaf( Yi[i][m], Tr[m][j], nyi));
                nzr = fmaf(Tr[i][m], Zr[m][j], fmaf(-Ti[i][m], Zi[m][j], nzr));
                nzi = fmaf(Tr[i][m], Zi[m][j], fmaf( Ti[i][m], Zr[m][j], nzi));
            }
        }
        __syncthreads();
        if (loc < n_mat) {
            int i = loc / K_l, j = loc % K_l;
            Yr[i][j] = nyr; Yi[i][j] = nyi;
            Zr[i][j] = nzr; Zi[i][j] = nzi;
        }
        __syncthreads();
    }

    // Scale G^{-1/2} = Z * rsqrt(trG) and multiply X_orth = X @ G^{-1/2}
    if (loc < n_mat) {
        int i = loc / K_l, j = loc % K_l;
        Zr[i][j] *= inv_sqrt_tr;
        Zi[i][j] *= inv_sqrt_tr;
    }
    __syncthreads();

    int k_offset = ch * K_ch + (anchor_ape12 ? 6 : 0);
    size_t p_base = ((size_t)b * 256 + loc) * Nc * 6 + (size_t)k_offset * 6;
    for (int j = 0; j < K_l; ++j) {
        #pragma unroll
        for (int sc = 0; sc < 6; ++sc) {
            float or_v = 0.0f, oi_v = 0.0f;
            for (int m = 0; m < K_l; ++m) {
                or_v = fmaf(pr[m][sc], Zr[m][j], fmaf(-pi[m][sc], Zi[m][j], or_v));
                oi_v = fmaf(pr[m][sc], Zi[m][j], fmaf( pi[m][sc], Zr[m][j], oi_v));
            }
            P_aos[p_base + j * 6 + sc] = make_float2(or_v, oi_v);
        }
    }
}

// Helper: Row-major BF16 GEMM: Y (M, N) = alpha * X (M, K) @ W^T (K, N) + beta * Y (M, N)
// where W is stored row-major as (N, K) (standard PyTorch nn.Linear weight layout!).
inline void gemm_bf16_nt(
    cublasHandle_t handle,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K,
    float alpha = 1.0f, float beta = 0.0f
) {
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

} // anonymous namespace

UFormerCuBLAS::UFormerCuBLAS(int L) : L_(L), Lb_(L / 4) {
    if (L <= 0 || (L % 4) != 0) throw std::invalid_argument("Lattice L must be a positive multiple of 4");
    V_ = L * L * L * L;
    Nb_ = Lb_ * Lb_ * Lb_ * Lb_;
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
}

UFormerCuBLAS::~UFormerCuBLAS() {
    free_workspace();
    free_weights();
    if (cublas_) cublasDestroy(cublas_);
}

void UFormerCuBLAS::free_weights() {
    if (d_weight_slab_) { cudaFree(d_weight_slab_); d_weight_slab_ = nullptr; }
    layers_.clear();
}

void UFormerCuBLAS::free_workspace() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_s_blk_); freep(d_m_inv_); freep(d_V_blk_); freep(d_blk_feat_);
    freep(d_h_grid_); freep(d_h_norm_); freep(d_p_avg_); freep(d_m_avg_);
    freep(d_tmp_d_); freep(d_qkv_); freep(d_ax_f32_); freep(d_ff1_); freep(d_ff2_);
    freep(d_film_); freep(d_sp_w_); freep(d_sp_mod_);
    freep(d_fin_chunk_); freep(d_hf_chunk_); freep(d_cw_chunk_); freep(d_Phi_k_);
}

void UFormerCuBLAS::alloc_workspace() {
    free_workspace();
    int D = meta_.d_model;
    int d_ff = meta_.d_ff;
    int df = meta_.d_fine;
    chunk_blocks_ = (Nb_ < 1024) ? Nb_ : 1024;

    CUDA_CHECK(cudaMalloc(&d_s_blk_,    (size_t)Nb_ * 256 * 28 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_m_inv_,    (size_t)Nb_ * 256 * 42 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_V_blk_,    (size_t)Nb_ * 256 * 9  * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_blk_feat_, (size_t)Nb_ * 252      * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h_grid_,   (size_t)Nb_ * D        * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_h_norm_,   (size_t)Nb_ * D        * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_p_avg_,    (size_t)Nb_ * D        * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_m_avg_,    (size_t)Nb_ * D        * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tmp_d_,    (size_t)Nb_ * D        * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qkv_,      (size_t)Nb_ * 3 * D    * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ax_f32_,   (size_t)Nb_ * D        * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ff1_,      (size_t)Nb_ * d_ff     * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ff2_,      (size_t)Nb_ * d_ff     * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_film_,     (size_t)Nb_ * 2 * df   * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sp_w_,     (size_t)Nb_ * n_out_mats_ * 30 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sp_mod_,   (size_t)Nb_ * 256 * n_out_mats_ * 2 * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMalloc(&d_fin_chunk_, (size_t)chunk_blocks_ * 256 * 85 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hf_chunk_,  (size_t)chunk_blocks_ * 256 * df * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_cw_chunk_,  (size_t)chunk_blocks_ * 256 * n_out_mats_ * 30 * sizeof(__nv_bfloat16)));
    // Chunked Phi_k: saves 9.51 GB on 64^4 (150 MB vs 9.66 GB!) with identical exact Newton-Schulz output!
    CUDA_CHECK(cudaMalloc(&d_Phi_k_,     (size_t)chunk_blocks_ * 256 * 2 * (3 * n_learn_modes_) * 6 * sizeof(float2)));
}

void UFormerCuBLAS::load_grice(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open .grice weights file: " + path);
    size_t file_size = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    if (file_size < sizeof(GriceHeader)) throw std::runtime_error("Truncated .grice file: " + path);

    GriceHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(GriceHeader));
    if (std::memcmp(hdr.magic, GRICE_MAGIC, 8) != 0)
        throw std::runtime_error("Invalid .grice magic in file: " + path);
    if (hdr.version != GRICE_VERSION)
        throw std::runtime_error("Unsupported .grice version in file: " + path);
    if (hdr.arch_type != static_cast<uint32_t>(GriceArchType::UFORMER_V4))
        throw std::runtime_error("Unsupported .grice arch_type in file: " + path);

    std::vector<GriceTensorEntry> entries(hdr.n_tensors);
    f.read(reinterpret_cast<char*>(entries.data()), entries.size() * sizeof(GriceTensorEntry));
    if (!f || entries.empty()) throw std::runtime_error("Failed reading tensor directory in: " + path);

    uint64_t first_off = entries[0].byte_offset;
    if (first_off >= file_size) throw std::runtime_error("Corrupt tensor offset in: " + path);
    size_t payload_size = file_size - first_off;
    std::vector<uint8_t> payload(payload_size);
    f.seekg((std::streamoff)first_off, std::ios::beg);
    f.read(reinterpret_cast<char*>(payload.data()), (std::streamsize)payload_size);
    if (!f) throw std::runtime_error("Failed reading payload bytes in: " + path);

    uint64_t chk = fnv1a64(payload.data(), payload.size());
    if (chk != hdr.payload_fnv1a64) {
        throw std::runtime_error("FNV-1a64 checksum mismatch in .grice file: " + path);
    }

    // Upload entire payload in ONE contiguous cudaMemcpy!
    free_weights();
    CUDA_CHECK(cudaMalloc(&d_weight_slab_, payload_size));
    CUDA_CHECK(cudaMemcpy(d_weight_slab_, payload.data(), payload_size, cudaMemcpyHostToDevice));

    // Populate metadata
    meta_.name            = std::string(hdr.model_name, strnlen(hdr.model_name, sizeof(hdr.model_name)));
    meta_.notes           = std::string(hdr.notes, strnlen(hdr.notes, sizeof(hdr.notes)));
    meta_.n_params        = hdr.n_params;
    meta_.payload_fnv1a64 = hdr.payload_fnv1a64;
    meta_.M_modes         = (int)hdr.M_modes;
    meta_.Nc              = 6 * (int)hdr.M_modes;
    meta_.d_model         = (int)hdr.d_model;
    meta_.depth           = (int)hdr.depth;
    meta_.heads           = (int)hdr.heads;
    meta_.d_ff            = (int)hdr.d_ff;
    meta_.d_fine          = (int)hdr.d_fine;
    meta_.n_ape           = (int)hdr.n_ape;
    meta_.ape_alpha       = hdr.ape_alpha;
    meta_.anchor_ape12    = (hdr.anchor_ape12 != 0);
    meta_.rope_mode       = (int)hdr.rope_mode;
    if (meta_.rope_mode != 0 && meta_.rope_mode != 1 && meta_.rope_mode != 3) {
        throw std::runtime_error("UFormerCuBLAS: unsupported rope_mode=" + std::to_string(meta_.rope_mode) + " (supported: 0=none, 1=axial, 3=phys_axial)");
    }

    n_learn_modes_ = meta_.anchor_ape12 ? (meta_.M_modes - 2) : meta_.M_modes;
    n_out_mats_ = 4 * n_learn_modes_;

    std::unordered_map<std::string, uint8_t*> ptr_map;
    uint8_t* slab = static_cast<uint8_t*>(d_weight_slab_);
    for (const auto& e : entries) {
        std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
        ptr_map[nm] = slab + (e.byte_offset - first_off);
    }

    auto get_bf16 = [&](const std::string& k) -> __nv_bfloat16* {
        auto it = ptr_map.find(k);
        if (it == ptr_map.end()) throw std::runtime_error("Missing BF16 tensor in .grice: " + k);
        return reinterpret_cast<__nv_bfloat16*>(it->second);
    };
    auto get_f32 = [&](const std::string& k) -> float* {
        auto it = ptr_map.find(k);
        if (it == ptr_map.end()) throw std::runtime_error("Missing FP32 tensor in .grice: " + k);
        return reinterpret_cast<float*>(it->second);
    };

    d_spatial_15_ = get_f32("spatial_15");
    d_dipoles_4_  = get_f32("dipoles_4");
    d_base_r_tbl_ = get_f32("base_r_tbl");

    d_blk_in0_w_ = get_bf16("blk_in.0.weight");
    d_blk_in0_b_ = get_f32("blk_in.0.bias");
    d_blk_in2_w_ = get_bf16("blk_in.2.weight");
    d_blk_in2_b_ = get_f32("blk_in.2.bias");

    layers_.resize(meta_.depth);
    for (int l = 0; l < meta_.depth; ++l) {
        std::string p = "coarse_blocks." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.conv_self_w = get_bf16(p + "conv4d.proj_self.weight");
        lw.conv_self_b = get_f32(p + "conv4d.proj_self.bias");
        lw.conv_pos_w  = get_bf16(p + "conv4d.proj_pos.weight");
        lw.conv_neg_w  = get_bf16(p + "conv4d.proj_neg.weight");
        lw.conv_out_w  = get_bf16(p + "conv4d.out.weight");
        lw.conv_out_b  = get_f32(p + "conv4d.out.bias");
        lw.qkv_w       = get_bf16(p + "qkv.weight");
        lw.proj_w      = get_bf16(p + "proj.weight");
        lw.ff1_w       = get_bf16(p + "ff1.weight");
        lw.ff2_w       = get_bf16(p + "ff2.weight");
        lw.ff_out_w    = get_bf16(p + "ff_out.weight");
    }

    d_blk_to_fine_w_ = get_bf16("blk_to_fine.weight");
    d_blk_to_fine_b_ = get_f32("blk_to_fine.bias");
    d_fine_mlp_w_    = get_bf16("fine_mlp.0.weight");
    d_fine_mlp_b_    = get_f32("fine_mlp.0.bias");
    d_fine_head_w_   = get_bf16("fine_head.weight");
    d_fine_head_b_   = get_f32("fine_head.bias");
    d_blk_spatial_w_ = get_bf16("blk_spatial_head.weight");
    d_blk_spatial_b_ = get_f32("blk_spatial_head.bias");

    if (L_ < 48) {
        alloc_workspace();
    } else {
        free_workspace(); // Lazy transient alloc on 48^4+ to preserve massive MemAvailable headroom (2 concurrent 48^4 chains)!
    }
}

void UFormerCuBLAS::forward_from_features(
    const float*  d_s_grid,
    const void*   d_M_r,
    const void*   d_M_i,
    const float2* d_V_tree,
    float2*       d_P_aos,
    cudaStream_t  stream,
    float         kappa,
    bool          m_is_f16
) {
    if (!d_weight_slab_) throw std::runtime_error("UFormerCuBLAS: no .grice weights loaded!");
    ensure_workspace();
    CUBLAS_CHECK(cublasSetStream(cublas_, stream));

    const int D    = meta_.d_model;
    const int d_ff = meta_.d_ff;
    const int H    = meta_.heads;
    const int dh   = D / H;
    const int df   = meta_.d_fine;
    const int n_out2 = n_out_mats_ * 2;
    const int n_out30 = n_out_mats_ * 30;
    const size_t n_grid = (size_t)Nb_ * D;
    const int nb_256 = (int)((n_grid + 255) / 256);

    // 1. Matrix invariants (Nb*256, 42) BF16 + block pooling (Nb, 252) BF16
    if (m_is_f16) {
        uformer_m_inv_bf16_f16(d_M_r, d_M_i, d_m_inv_, Nb_ * 256, (void*)stream);
    } else {
        uformer_m_inv_bf16(d_M_r, d_M_i, d_m_inv_, Nb_ * 256, (void*)stream);
    }
    block_pool_252_bf16_k<<<Nb_, 256, 0, stream>>>(
        d_s_grid, d_V_tree, d_m_inv_, d_dipoles_4_, d_s_blk_, d_V_blk_, d_blk_feat_, L_, Lb_
    );

    // 2. blk_in: Linear(252->D) + SiLU + Linear(D->D)
    gemm_bf16_nt(cublas_, d_blk_feat_, d_blk_in0_w_, d_tmp_d_, Nb_, D, 252);
    add_bias_silu_bf16_k<<<nb_256, 256, 0, stream>>>(d_tmp_d_, d_blk_in0_b_, Nb_, D, true);
    gemm_bf16_nt(cublas_, d_tmp_d_, d_blk_in2_w_, d_h_grid_, Nb_, D, D);
    add_bias_silu_bf16_k<<<nb_256, 256, 0, stream>>>(d_h_grid_, d_blk_in2_b_, Nb_, D, false);

    // 3. Global 4D Patch-Transformer Stack on Lb^4
    const int norm_blk = (D >= 256) ? 256 : 128;
    const int Lb3 = Lb_ * Lb_ * Lb_;
    const int attn_threads = ((dh + 31) / 32) * 32;
    const size_t attn_smem = (size_t)(3 * Lb_ * dh + Lb_ * Lb_) * sizeof(float);

    for (int l = 0; l < meta_.depth; ++l) {
        const auto& lw = layers_[l];

        // (a) Periodic4DConvResBlock
        rmsnorm_bf16_k<<<Nb_, norm_blk, 0, stream>>>(d_h_grid_, d_h_norm_, Nb_, D);
        periodic_4d_roll_avg_bf16_k<<<nb_256, 256, 0, stream>>>(d_h_norm_, d_p_avg_, d_m_avg_, Lb_, D);
        gemm_bf16_nt(cublas_, d_h_norm_, lw.conv_self_w, d_tmp_d_, Nb_, D, D, 1.0f, 0.0f);
        gemm_bf16_nt(cublas_, d_p_avg_,  lw.conv_pos_w,  d_tmp_d_, Nb_, D, D, 1.0f, 1.0f);
        gemm_bf16_nt(cublas_, d_m_avg_,  lw.conv_neg_w,  d_tmp_d_, Nb_, D, D, 1.0f, 1.0f);
        add_bias_silu_bf16_k<<<nb_256, 256, 0, stream>>>(d_tmp_d_, lw.conv_self_b, Nb_, D, true);
        gemm_bf16_nt(cublas_, d_tmp_d_, lw.conv_out_w, d_h_norm_, Nb_, D, D, 1.0f, 0.0f);
        add_res_bias_bf16_k<<<nb_256, 256, 0, stream>>>(d_h_grid_, d_h_norm_, lw.conv_out_b, Nb_, D);

        // (b) 4D Axial FlashAttention (single QKV GEMM + Q/K RMSNorm + 4 axial passes)
        rmsnorm_bf16_k<<<Nb_, norm_blk, 0, stream>>>(d_h_grid_, d_h_norm_, Nb_, D);
        gemm_bf16_nt(cublas_, d_h_norm_, lw.qkv_w, d_qkv_, Nb_, 3 * D, D, 1.0f, 0.0f);
        qk_rmsnorm_bf16_k<<<Nb_ * 2 * H, 64, 0, stream>>>(d_qkv_, Nb_, H, dh);

        dim3 g_ax(Lb3, H);
        for (int axis = 0; axis < 4; ++axis) {
            axial_axis_sdpa_k<<<g_ax, attn_threads, attn_smem, stream>>>(
                d_qkv_, d_ax_f32_, Lb_, H, dh, axis, (axis == 0), meta_.rope_mode, kappa
            );
        }
        cast_f32_to_bf16_k<<<nb_256, 256, 0, stream>>>(d_ax_f32_, d_tmp_d_, n_grid);
        gemm_bf16_nt(cublas_, d_tmp_d_, lw.proj_w, d_h_norm_, Nb_, D, D, 1.0f, 0.0f);
        add_res_bias_bf16_k<<<nb_256, 256, 0, stream>>>(d_h_grid_, d_h_norm_, nullptr, Nb_, D);

        // (c) SwiGLU FFN
        rmsnorm_bf16_k<<<Nb_, norm_blk, 0, stream>>>(d_h_grid_, d_h_norm_, Nb_, D);
        gemm_bf16_nt(cublas_, d_h_norm_, lw.ff1_w, d_ff1_, Nb_, d_ff, D, 1.0f, 0.0f);
        gemm_bf16_nt(cublas_, d_h_norm_, lw.ff2_w, d_ff2_, Nb_, d_ff, D, 1.0f, 0.0f);
        size_t n_ff = (size_t)Nb_ * d_ff;
        swiglu_bf16_k<<<(int)((n_ff + 255) / 256), 256, 0, stream>>>(d_ff1_, d_ff2_, n_ff);
        gemm_bf16_nt(cublas_, d_ff1_, lw.ff_out_w, d_h_norm_, Nb_, D, d_ff, 1.0f, 0.0f);
        add_res_bias_bf16_k<<<nb_256, 256, 0, stream>>>(d_h_grid_, d_h_norm_, nullptr, Nb_, D);
    }

    // Final RMSNorm -> h_blk (d_h_norm_)
    rmsnorm_bf16_k<<<Nb_, norm_blk, 0, stream>>>(d_h_grid_, d_h_norm_, Nb_, D);

    // 4. Fine Hyper-Decoder: FiLM params + 15-mode spatial modulation + chunked fine MLP + fused V@W
    gemm_bf16_nt(cublas_, d_h_norm_, d_blk_to_fine_w_, d_film_, Nb_, 2 * df, D, 1.0f, 0.0f);
    add_bias_silu_bf16_k<<<(int)(((size_t)Nb_ * 2 * df + 255) / 256), 256, 0, stream>>>(d_film_, d_blk_to_fine_b_, Nb_, 2 * df, false);

    gemm_bf16_nt(cublas_, d_h_norm_, d_blk_spatial_w_, d_sp_w_, Nb_, n_out30, D, 1.0f, 0.0f);
    add_bias_silu_bf16_k<<<(int)(((size_t)Nb_ * n_out30 + 255) / 256), 256, 0, stream>>>(d_sp_w_, d_blk_spatial_b_, Nb_, n_out30, false);
    compute_sp_mod_bf16_k<<<Nb_, 256, 0, stream>>>(d_sp_w_, d_spatial_15_, d_sp_mod_, Nb_, n_out2);

    const int K_l = 3 * n_learn_modes_;
    for (int b0 = 0; b0 < Nb_; b0 += chunk_blocks_) {
        int bc = (b0 + chunk_blocks_ <= Nb_) ? chunk_blocks_ : (Nb_ - b0);
        int sites = bc * 256;
        build_fine_in_bf16_k<<<(sites + 255) / 256, 256, 0, stream>>>(
            d_s_blk_ + (size_t)b0 * 256 * 28,
            d_m_inv_ + (size_t)b0 * 256 * 42,
            d_spatial_15_, d_fin_chunk_, sites
        );
        gemm_bf16_nt(cublas_, d_fin_chunk_, d_fine_mlp_w_, d_hf_chunk_, sites, df, 85, 1.0f, 0.0f);
        fine_film_silu_bf16_k<<<(int)(((size_t)sites * df + 255) / 256), 256, 0, stream>>>(
            d_hf_chunk_, d_fine_mlp_b_, d_film_ + (size_t)b0 * 2 * df, sites, df
        );
        gemm_bf16_nt(cublas_, d_hf_chunk_, d_fine_head_w_, d_cw_chunk_, sites, n_out30, df, 1.0f, 0.0f);
        add_bias_silu_bf16_k<<<(int)(((size_t)sites * n_out30 + 255) / 256), 256, 0, stream>>>(
            d_cw_chunk_, d_fine_head_b_, sites, n_out30, false
        );
        if (m_is_f16) {
            uformer_combine_V_W_f16(
                d_cw_chunk_,
                d_sp_mod_ + (size_t)b0 * 256 * n_out2,
                d_base_r_tbl_,
                static_cast<const uint16_t*>(d_M_r) + (size_t)b0 * 256 * 14 * 9,
                static_cast<const uint16_t*>(d_M_i) + (size_t)b0 * 256 * 14 * 9,
                d_V_blk_ + (size_t)b0 * 256 * 9,
                d_Phi_k_,
                bc, n_learn_modes_, (void*)stream
            );
        } else {
            uformer_combine_V_W(
                d_cw_chunk_,
                d_sp_mod_ + (size_t)b0 * 256 * n_out2,
                d_base_r_tbl_,
                static_cast<const float*>(d_M_r) + (size_t)b0 * 256 * 14 * 9,
                static_cast<const float*>(d_M_i) + (size_t)b0 * 256 * 14 * 9,
                d_V_blk_ + (size_t)b0 * 256 * 9,
                d_Phi_k_,
                bc, n_learn_modes_, (void*)stream
            );
        }
        // 5. Exact 12-Step Newton-Schulz Symmetric Polar G^{-1/2} Block Orthonormalization (chunked!)
        dim3 g_pol(bc, 2);
        newton_schulz_polar_blocks_k<<<g_pol, 256, 0, stream>>>(
            d_Phi_k_,
            d_V_blk_ + (size_t)b0 * 256 * 9,
            d_P_aos + (size_t)b0 * 256 * meta_.Nc * 6,
            bc, K_l, meta_.Nc / 2, meta_.anchor_ape12 ? 1 : 0
        );
    }
}

} // namespace gauge_rice
