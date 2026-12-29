// uformer_fast_cuda.cu — Fused sm_121 Blackwell Kernels for Gauge-RICE U-Transformer Fine Decoder
// Eliminates ~350-400 ms of eager PyTorch intermediate allocations & millions of tiny batched matmuls on 32^4!
// Compile:
//   nvcc -O3 -arch=sm_121 --use_fast_math --shared -Xcompiler -fPIC uformer_fast_cuda.cu -o libuformer_fast_cuda.so

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

template <typename MType>
__device__ __forceinline__ float load_m_f32(const MType* p);
template <>
__device__ __forceinline__ float load_m_f32<float>(const float* p) { return __ldg(p); }
template <>
__device__ __forceinline__ float load_m_f32<__half>(const __half* p) { return __half2float(__ldg(p)); }

// 1. Fused per-site matrix invariant extractor: (Nb, 256, 14, 9) FP32 or FP16 -> m_inv (Nb, 256, 42) BF16
//    [0..13]: ||M_k||_F, [14..27]: Re Tr(M_k)/3, [28..41]: Im Tr(M_k)/3
template <typename MType>
__global__ void uformer_m_inv_bf16_k(
    const MType* __restrict__ Mr,
    const MType* __restrict__ Mi,
    __nv_bfloat16* __restrict__ out_inv,
    int total_sites
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= total_sites) return;
    size_t base_m = (size_t)s * 14 * 9;
    size_t base_o = (size_t)s * 42;
    #pragma unroll
    for (int k = 0; k < 14; ++k) {
        size_t mk = base_m + (size_t)k * 9;
        float n2 = 1e-5f;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            float r = load_m_f32(&Mr[mk + j]);
            float im = load_m_f32(&Mi[mk + j]);
            n2 = fmaf(r, r, fmaf(im, im, n2));
        }
        float tr_r = (load_m_f32(&Mr[mk + 0]) + load_m_f32(&Mr[mk + 4]) + load_m_f32(&Mr[mk + 8])) * (1.0f / 3.0f);
        float tr_i = (load_m_f32(&Mi[mk + 0]) + load_m_f32(&Mi[mk + 4]) + load_m_f32(&Mi[mk + 8])) * (1.0f / 3.0f);
        out_inv[base_o + k]      = __float2bfloat16(sqrtf(n2));
        out_inv[base_o + 14 + k] = __float2bfloat16(tr_r);
        out_inv[base_o + 28 + k] = __float2bfloat16(tr_i);
    }
}

// 2. Fused Fine Gauge-Covariant Synthesis (supports FP32 or FP16 Mr/Mi -> -8.5 GiB on 64^4!)
template <typename MType>
__global__ void uformer_combine_V_W_k(
    const __nv_bfloat16* __restrict__ cw,
    const __nv_bfloat16* __restrict__ sp_mod,
    const float* __restrict__ base_r_tbl,
    const MType* __restrict__ Mr,
    const MType* __restrict__ Mi,
    const float2* __restrict__ V_blk,
    float2* __restrict__ Phi_k_out,
    int Nb, int M_learn
) {
    int total_sites = Nb * 256;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= total_sites) return;
    int loc = s & 255;
    int n_out = 4 * M_learn; // 2 * M_learn * 2
    int K_l = 3 * M_learn;

    // Load V_x (3x3 complex) once into registers!
    float vr[9], vi[9];
    size_t vbase = (size_t)s * 9;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        float2 v = __ldg(&V_blk[vbase + j]);
        vr[j] = v.x; vi[j] = v.y;
    }

    size_t mbase = (size_t)s * 14 * 9;
    size_t cw_site = (size_t)s * n_out * 30;
    size_t sp_site = (size_t)s * n_out * 2;
    size_t phi_site = (size_t)s * 2 * K_l * 6;

    for (int o = 0; o < n_out; ++o) {
        int ch = o / (2 * M_learn);
        int rem = o % (2 * M_learn);
        int m = rem >> 1;
        int ds = rem & 1;

        float wr[9], wi[9];
        float cdr = __bfloat162float(__ldg(&cw[cw_site + o * 30 + 28]))
                  + __bfloat162float(__ldg(&sp_mod[sp_site + o * 2 + 0]))
                  + __ldg(&base_r_tbl[o * 256 + loc]);
        float cdi = __bfloat162float(__ldg(&cw[cw_site + o * 30 + 29]))
                  + __bfloat162float(__ldg(&sp_mod[sp_site + o * 2 + 1]));
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            bool is_diag = (j == 0 || j == 4 || j == 8);
            wr[j] = is_diag ? cdr : 0.f;
            wi[j] = is_diag ? cdi : 0.f;
        }

        // Accumulate sum_{k=0..13} c_k * M_k
        for (int k = 0; k < 14; ++k) {
            float cr = __bfloat162float(__ldg(&cw[cw_site + o * 30 + 2 * k + 0]));
            float ci = __bfloat162float(__ldg(&cw[cw_site + o * 30 + 2 * k + 1]));
            size_t mk = mbase + (size_t)k * 9;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                float mr = load_m_f32(&Mr[mk + j]);
                float mi = load_m_f32(&Mi[mk + j]);
                wr[j] = fmaf(cr, mr, fmaf(-ci, mi, wr[j]));
                wi[j] = fmaf(cr, mi, fmaf( ci, mr, wi[j]));
            }
        }

        // Compute Phi = V @ W (3x3) and scatter directly into Phi_k_out[s, ch, m*3 + b, ds*3 + a]!
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float pr = 0.f, pi = 0.f;
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float v_r = vr[a * 3 + c], v_i = vi[a * 3 + c];
                    float w_r = wr[c * 3 + b], w_i = wi[c * 3 + b];
                    pr = fmaf(v_r, w_r, fmaf(-v_i, w_i, pr));
                    pi = fmaf(v_r, w_i, fmaf( v_i, w_r, pi));
                }
                size_t out_idx = phi_site + ((size_t)ch * K_l + (m * 3 + b)) * 6 + (ds * 3 + a);
                Phi_k_out[out_idx] = make_float2(pr, pi);
            }
        }
    }
}

extern "C" {
void uformer_m_inv_bf16(const void* Mr, const void* Mi, void* out_inv, int total_sites, void* stream_ptr) {
    uformer_m_inv_bf16_k<float><<<(total_sites + 255) / 256, 256, 0, (cudaStream_t)stream_ptr>>>(
        (const float*)Mr, (const float*)Mi, (__nv_bfloat16*)out_inv, total_sites
    );
}
void uformer_m_inv_bf16_f16(const void* Mr, const void* Mi, void* out_inv, int total_sites, void* stream_ptr) {
    uformer_m_inv_bf16_k<__half><<<(total_sites + 255) / 256, 256, 0, (cudaStream_t)stream_ptr>>>(
        (const __half*)Mr, (const __half*)Mi, (__nv_bfloat16*)out_inv, total_sites
    );
}
void uformer_combine_V_W(
    const void* cw, const void* sp_mod, const void* base_r_tbl,
    const void* Mr, const void* Mi, const void* V_blk, void* Phi_k_out,
    int Nb, int M_learn, void* stream_ptr
) {
    int total_sites = Nb * 256;
    uformer_combine_V_W_k<float><<<(total_sites + 255) / 256, 256, 0, (cudaStream_t)stream_ptr>>>(
        (const __nv_bfloat16*)cw, (const __nv_bfloat16*)sp_mod, (const float*)base_r_tbl,
        (const float*)Mr, (const float*)Mi, (const float2*)V_blk, (float2*)Phi_k_out, Nb, M_learn
    );
}
void uformer_combine_V_W_f16(
    const void* cw, const void* sp_mod, const void* base_r_tbl,
    const void* Mr, const void* Mi, const void* V_blk, void* Phi_k_out,
    int Nb, int M_learn, void* stream_ptr
) {
    int total_sites = Nb * 256;
    uformer_combine_V_W_k<__half><<<(total_sites + 255) / 256, 256, 0, (cudaStream_t)stream_ptr>>>(
        (const __nv_bfloat16*)cw, (const __nv_bfloat16*)sp_mod, (const float*)base_r_tbl,
        (const __half*)Mr, (const __half*)Mi, (const float2*)V_blk, (float2*)Phi_k_out, Nb, M_learn
    );
}
}
