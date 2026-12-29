#include "gauge_rice/preconditioner.hpp"
#include "gauge_rice/uformer_cublas.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

#include <cuda_fp16.h>

// External proven sm_121 zero-sync MG kernels from mg_zerosync_v2_sm121.cu
extern "C" {
void zs_pack_gauge_and_ape_tree(
    const void* U_lex, void* U_f32, void* U_f16, void* U_sm_a, void* U_sm_b, void* V_out,
    int L, int n_ape_sweeps, float ape_alpha, void* stream_ptr
);
void zs_extract_features_v3(
    const void* U_raw_soa, const void* U_ape_soa, const void* V_tree,
    void* s_grid_out, void* M_r_out, void* M_i_out,
    int L, float kappa, void* stream_ptr
);
void zs_extract_features_v3_f16(
    const void* U_raw_soa, const void* U_ape_soa, const void* V_tree,
    void* s_grid_out, void* M_r_out_f16, void* M_i_out_f16,
    int L, float kappa, void* stream_ptr
);
void zs_pack_P_and_assemble_Dc(
    const void* U_f32, const void* P_aos, void* P_h_soa, void* Dc_f32, void* Dc_f16,
    int L, int K_ch, float kappa, void* stream_ptr
);
void zs_wilson_full_f32(
    const void* U_f32, const void* in_soa, void* out_soa,
    int L, float kappa, int dagger, void* stream_ptr
);
void zs_apply_vcycle(
    const void* U_f32, const void* U_f16, const void* P_h, const void* Dc_v, int use_fp16_dc,
    const void* r_in, void* z_out,
    void* tmp_f32, void* x_h, void* r_h, void* Ar_h, void* c_pool, void* d_st,
    int L, int K_ch, float kappa, int dagger, int nu_post, float omega_mr, int coarse_iters, void* stream_ptr
);
int zs_solve_pbicgstab_2level(
    const void* U_f32_v, const void* U_f16_v, const void* P_h_v, const void* Dc_v, int use_fp16_dc,
    const void* b_v, void* x_v,
    void* r_v, void* tmp_v, void* Z_pool_v, void* C_pool_v,
    void* x_h_v, void* r_h_v, void* Ar_h_v, void* c_pool_v, void* d_st_v,
    int L, int K_ch, float kappa, int dagger,
    float tol, int max_iter,
    int nu_post, float omega_mr, int coarse_iters, int use_cheb,
    float* out_true_res, void* stream_ptr
);
int zs_solve_fgcr_2level_ex(
    const void* U_f32_v, const void* U_f16_v, const void* P_h_v, const void* Dc_v, int use_fp16_dc,
    const void* b_v, void* x_v,
    void* r_v, void* tmp_v, void* Z_pool_v, void* C_pool_v,
    void* x_h_v, void* r_h_v, void* Ar_h_v, void* c_pool_v, void* d_st_v,
    int L, int K_ch, float kappa, int dagger,
    float tol, int m_restart, int max_iter,
    int nu_post, float omega_mr, int coarse_iters, int use_cheb,
    float* out_true_res, void* stream_ptr
);
void zs_profile_vcycle_breakdown(
    const void* U_f32_v, const void* U_f16_v, const void* P_h_v, const void* Dc_v, int use_fp16_dc,
    const void* r_in_v, void* z_out_v,
    void* tmp_f32_v, void* x_h_v, void* r_h_v, void* Ar_h_v, void* c_pool_v, void* d_st_v,
    int L, int K_ch, float kappa, int dagger, int nu_post, float omega_sor, int coarse_iters, int n_rep
);
// EXP17/EXP18 QUDA-borrowed v3.3 Blackwell sm_121a FP16/INT8-Q/FP8/NVFP4 kernels
void v3_pack_gauge_eo(const void* U_f32, void* U_eo_f32, void* U_eo_h, void* U_eo_f8, void* U_eo_f4, int L, void* stream_ptr);
void v3_prepare_P_and_Dc_soa(
    const void* P_h_soa, void* P_fp8_u32, void* P_scale_fp8,
    void* P_fp4_u16, void* P_scale_fp4,
    const void* Dc_aos_f16, void* Dc_soa_f16,
    int L, int K_ch, void* stream_ptr
);
void v3_apply_vcycle(
    const void* U_eo, int link_prec, int spin_prec,
    const void* P_v, const void* P_scale_eff, int p_prec,
    const void* Dc_soa_f16,
    const void* r_in_lex, void* z_out_lex,
    void* r_eo_tmp, void* z_eo_tmp,
    void* x_eo_sm, void* r_eo_sm, void* cp, void* d_st,
    int L, int K_ch, float kappa, int dagger,
    int nu_post, float omega_sor, int coarse_iters, void* stream_ptr
);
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
);
void v3_profile_vcycle_breakdown(
    const void* U_eo_f32_v, const void* U_eo_v, int link_prec, int spin_prec,
    const void* P_v, const void* P_scale_eff_v, int p_prec,
    const void* Dc_soa_f16_v,
    const void* r_in_lex_v, void* z_out_lex_v,
    void* r_eo_v, void* z_eo_v, void* tmp_eo_v, void* x_eo_sm_v, void* r_eo_sm_v, void* cp_v, void* d_st_v,
    int L, int K_ch, float kappa, int dagger, int nu_post, float omega_sor, int coarse_iters, int n_rep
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

// Build classical Polar-APE6 block-tree prolongator P_aos (Nb, 256, 12, 6) from V_tree (V, 9)
__global__ void build_classical_tree_P_k(
    const float2* __restrict__ V_tree,
    float2*       __restrict__ P_aos,
    int L, int Lb
) {
    int b = blockIdx.x;
    int loc = threadIdx.x; // 0..255
    int tmp = b;
    int bx = tmp % Lb; tmp /= Lb;
    int by = tmp % Lb; tmp /= Lb;
    int bz = tmp % Lb; tmp /= Lb;
    int bt = tmp;
    int lx = loc & 3, ly = (loc >> 2) & 3, lz = (loc >> 4) & 3, lt = (loc >> 6) & 3;
    size_t lex = (((size_t)((bt << 2) + lt) * L + ((bz << 2) + lz)) * L + ((by << 2) + ly)) * L + ((bx << 2) + lx);

    float2 V[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        float2 v = V_tree[lex * 9 + j];
        V[j] = make_float2(v.x * (1.0f / 16.0f), v.y * (1.0f / 16.0f));
    }

    // P_aos[b, loc, mode=0..11, sc=0..5]
    // ch=0: modes 0..5, ch=1: modes 6..11; each chirality block is diag(V^T, V^T) / 16
    size_t base = ((size_t)b * 256 + loc) * 12 * 6;
    for (int ch = 0; ch < 2; ++ch) {
        for (int a = 0; a < 6; ++a) {
            int ds = (a >= 3) ? 1 : 0;
            int ca = a - ds * 3;
            for (int sc = 0; sc < 6; ++sc) {
                int ds_s = (sc >= 3) ? 1 : 0;
                int cs = sc - ds_s * 3;
                float2 val = (ds == ds_s) ? V[cs * 3 + ca] : make_float2(0.0f, 0.0f);
                P_aos[base + (ch * 6 + a) * 6 + sc] = val;
            }
        }
    }
}

// Negate U_3(t = L-1, z, y, x) in-place on U_lex: (4, V, 9) float2 for antiperiodic temporal BC
__global__ void apply_antiperiodic_t_lex_k(float2* __restrict__ U_lex, int L) {
    int L3 = L * L * L;
    int idx3 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx3 >= L3) return;
    size_t V = (size_t)L3 * L;
    size_t lex = (size_t)(L - 1) * L3 + idx3;
    size_t base = (3 * V + lex) * 9;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        float2 v = U_lex[base + j];
        U_lex[base + j] = make_float2(-v.x, -v.y);
    }
}

// Convert QDP-EO (4, 2, Vh, 9) double2 -> lex (4, V, 9) float2 (optional antiperiodic t-BC)
__global__ void qdp_eo_f64_to_lex_f32_k(
    const double2* __restrict__ U_eo,
    float2*        __restrict__ U_lex,
    int L, bool antiperiodic_t
) {
    int V = L * L * L * L;
    int Vh = V >> 1;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    int parity = (x + y + z + t) & 1;
    int eo_idx = parity * Vh + (lex >> 1);

    for (int mu = 0; mu < 4; ++mu) {
        float sgn = (antiperiodic_t && mu == 3 && t == L - 1) ? -1.0f : 1.0f;
        size_t src = ((size_t)mu * V + eo_idx) * 9;
        size_t dst = ((size_t)mu * V + lex) * 9;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            double2 v = U_eo[src + j];
            U_lex[dst + j] = make_float2(sgn * (float)v.x, sgn * (float)v.y);
        }
    }
}

__global__ void qdp_eo_f32_to_lex_f32_k(
    const float2* __restrict__ U_eo,
    float2*       __restrict__ U_lex,
    int L, bool antiperiodic_t
) {
    int V = L * L * L * L;
    int Vh = V >> 1;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    int parity = (x + y + z + t) & 1;
    int eo_idx = parity * Vh + (lex >> 1);

    for (int mu = 0; mu < 4; ++mu) {
        float sgn = (antiperiodic_t && mu == 3 && t == L - 1) ? -1.0f : 1.0f;
        size_t src = ((size_t)mu * V + eo_idx) * 9;
        size_t dst = ((size_t)mu * V + lex) * 9;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            float2 v = U_eo[src + j];
            U_lex[dst + j] = make_float2(sgn * v.x, sgn * v.y);
        }
    }
}

// Convert QUDA even-parity DeGrand-Rossi double2 spinor (Vh, 4, 3) <-> Gauge-RICE full SoA (12, V) float2.
// Applies the exact unitary Clifford basis map S = gamma_1^QUDA * gamma_5 so D_QUDA = S D_GR S^dag identically!
//   Input:  v_GR = S^dag v_QUDA = (-v_q[3], +v_q[2], -v_q[1], +v_q[0])
//   Output: x_QUDA = S x_GR     = (+x_gr[3], -x_gr[2], +x_gr[1], -x_gr[0])
__global__ void quda_even_f64_to_gr_soa_f32_k(const double2* __restrict__ even_in, float2* __restrict__ soa_out, int L) {
    int V = L * L * L * L;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    int parity = (x + y + z + t) & 1;
    if (parity == 0) {
        int cb = lex >> 1;
        const int src_sp[4]   = {3, 2, 1, 0};
        const float src_sgn[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int qsp = src_sp[sp];
            float sg = src_sgn[sp];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                double2 v = even_in[(size_t)cb * 12 + qsp * 3 + c];
                soa_out[(size_t)(sp * 3 + c) * V + lex] = make_float2(sg * (float)v.x, sg * (float)v.y);
            }
        }
    } else {
        #pragma unroll
        for (int sc = 0; sc < 12; ++sc) {
            soa_out[(size_t)sc * V + lex] = make_float2(0.0f, 0.0f);
        }
    }
}

__global__ void gr_soa_f32_to_quda_even_f64_k(const float2* __restrict__ soa_in, double2* __restrict__ even_out, int L) {
    int V = L * L * L * L;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    if (((x + y + z + t) & 1) == 0) {
        int cb = lex >> 1;
        const int src_sp[4]   = {3, 2, 1, 0};
        const double src_sgn[4] = {1.0, -1.0, 1.0, -1.0};
        #pragma unroll
        for (int qsp = 0; qsp < 4; ++qsp) {
            int gsp = src_sp[qsp];
            double sg = src_sgn[qsp];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float2 v = soa_in[(size_t)(gsp * 3 + c) * V + lex];
                even_out[(size_t)cb * 12 + qsp * 3 + c] = make_double2(sg * (double)v.x, sg * (double)v.y);
            }
        }
    }
}

__global__ void gr_soa_f32_add_to_quda_even_f64_k(const float2* __restrict__ soa_in, double2* __restrict__ even_io, double scale, int L) {
    int V = L * L * L * L;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    if (((x + y + z + t) & 1) == 0) {
        int cb = lex >> 1;
        const int src_sp[4]   = {3, 2, 1, 0};
        const double src_sgn[4] = {1.0, -1.0, 1.0, -1.0};
        #pragma unroll
        for (int qsp = 0; qsp < 4; ++qsp) {
            int gsp = src_sp[qsp];
            double sg = scale * src_sgn[qsp];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float2 v = soa_in[(size_t)(gsp * 3 + c) * V + lex];
                double2 cur = even_io[(size_t)cb * 12 + qsp * 3 + c];
                even_io[(size_t)cb * 12 + qsp * 3 + c] = make_double2(cur.x + sg * (double)v.x, cur.y + sg * (double)v.y);
            }
        }
    }
}

// Expand Gauge-RICE block prolongator P_aos (Nb, 256, Nc, 6) into full-lattice QUDA DeGrand-Rossi
// SPACE_SPIN_COLOR even-odd FP32 vector k_vec in [0, n_vec): layout (2, Vh, 4, 3) float2.
// Applies exact Clifford map S = gamma_1^QUDA * gamma_5 (swapping upper/lower chirality with signs)
// and smooth orthogonal 4D intra-block harmonics {1, t+z, y+x, t-z+y-x} when n_vec > K_ch!
__global__ void expand_P_aos_to_quda_full_eo_f32_k(
    const float2* __restrict__ P_aos,
    float2*       __restrict__ out_eo,
    int L, int Lb, int Nc, int k_vec
) {
    int V = L * L * L * L;
    int Vh = V >> 1;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;

    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;

    int bx = x >> 2, lx = x & 3;
    int by = y >> 2, ly = y & 3;
    int bz = z >> 2, lz = z & 3;
    int bt = t >> 2, lt = t & 3;
    int b = (((bt * Lb + bz) * Lb + by) * Lb) + bx;
    int loc = (((lt << 2) + lz) << 4) + (ly << 2) + lx;

    int K_ch = Nc >> 1;
    int base_k = k_vec % K_ch;
    int harm   = k_vec / K_ch;

    // Smooth orthogonal 4D intra-block harmonic envelope in [-1, 1]^4
    float ft = -1.0f + (2.0f / 3.0f) * (float)lt;
    float fz = -1.0f + (2.0f / 3.0f) * (float)lz;
    float fy = -1.0f + (2.0f / 3.0f) * (float)ly;
    float fx = -1.0f + (2.0f / 3.0f) * (float)lx;
    float env = 1.0f;
    if (harm == 1)      env = (ft + fz) * 0.75f;
    else if (harm == 2) env = (fy + fx) * 0.75f;
    else if (harm == 3) env = (ft - fz + fy - fx) * 0.50f;
    else if (harm == 4) env = (ft * fz) * 1.25f;
    else if (harm == 5) env = (fy * fx) * 1.25f;

    // Load GR chiral pair: ch=0 (GR spins 0,1) and ch=1 (GR spins 2,3)
    size_t pbase = ((size_t)b * 256 + loc) * Nc * 6;
    float2 gr[4][3];
    #pragma unroll
    for (int ds = 0; ds < 2; ++ds) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float2 v0 = P_aos[pbase + (size_t)(0 * K_ch + base_k) * 6 + ds * 3 + c];
            float2 v1 = P_aos[pbase + (size_t)(1 * K_ch + base_k) * 6 + ds * 3 + c];
            gr[ds][c]     = make_float2(v0.x * env, v0.y * env);
            gr[ds + 2][c] = make_float2(v1.x * env, v1.y * env);
        }
    }

    // Apply exact Clifford map x_QUDA = S * x_GR = (+gr[3], -gr[2], +gr[1], -gr[0])
    int parity = (x + y + z + t) & 1;
    int eo_site = parity * Vh + (lex >> 1);
    float2* dst = out_eo + (size_t)eo_site * 12;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        dst[0 * 3 + c] = make_float2( gr[3][c].x,  gr[3][c].y);
        dst[1 * 3 + c] = make_float2(-gr[2][c].x, -gr[2][c].y);
        dst[2 * 3 + c] = make_float2( gr[1][c].x,  gr[1][c].y);
        dst[3 * 3 + c] = make_float2(-gr[0][c].x, -gr[0][c].y);
    }
}

__global__ void expand_P_aos_to_gr_soa_f32_k(
    const float2* __restrict__ P_aos, float2* __restrict__ soa, int L, int Lb, int Nc, int k_vec
) {
    int V = L * L * L * L;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    int b = (((((t >> 2) * Lb + (z >> 2)) * Lb + (y >> 2)) * Lb) + (x >> 2));
    int loc = ((((t & 3) << 2) + (z & 3)) << 4) + ((y & 3) << 2) + (x & 3);
    int K_ch = Nc >> 1;
    int base_k = k_vec % K_ch;
    int harm   = k_vec / K_ch;
    float ft = -1.0f + (2.0f / 3.0f) * (float)(t & 3);
    float fz = -1.0f + (2.0f / 3.0f) * (float)(z & 3);
    float fy = -1.0f + (2.0f / 3.0f) * (float)(y & 3);
    float fx = -1.0f + (2.0f / 3.0f) * (float)(x & 3);
    float env = 1.0f;
    if (harm == 1)      env = (ft + fz) * 0.75f;
    else if (harm == 2) env = (fy + fx) * 0.75f;
    else if (harm == 3) env = (ft - fz + fy - fx) * 0.50f;
    size_t pbase = ((size_t)b * 256 + loc) * Nc * 6;
    #pragma unroll
    for (int ds = 0; ds < 2; ++ds) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float2 v0 = P_aos[pbase + (size_t)(0 * K_ch + base_k) * 6 + ds * 3 + c];
            float2 v1 = P_aos[pbase + (size_t)(1 * K_ch + base_k) * 6 + ds * 3 + c];
            soa[(size_t)(ds * 3 + c) * V + lex]       = make_float2(v0.x * env, v0.y * env);
            soa[(size_t)((ds + 2) * 3 + c) * V + lex] = make_float2(v1.x * env, v1.y * env);
        }
    }
}

__global__ void gr_soa_f32_to_quda_full_eo_f32_k(const float2* __restrict__ soa, float2* __restrict__ out_eo, int L) {
    int V = L * L * L * L;
    int Vh = V >> 1;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    int parity = (x + y + z + t) & 1;
    int eo_site = parity * Vh + (lex >> 1);
    float2 *dst = out_eo + (size_t)eo_site * 12;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float2 g0 = soa[(size_t)(0 * 3 + c) * V + lex];
        float2 g1 = soa[(size_t)(1 * 3 + c) * V + lex];
        float2 g2 = soa[(size_t)(2 * 3 + c) * V + lex];
        float2 g3 = soa[(size_t)(3 * 3 + c) * V + lex];
        dst[0 * 3 + c] = make_float2( g3.x,  g3.y);
        dst[1 * 3 + c] = make_float2(-g2.x, -g2.y);
        dst[2 * 3 + c] = make_float2( g1.x,  g1.y);
        dst[3 * 3 + c] = make_float2(-g0.x, -g0.y);
    }
}

// Mask odd sites to zero in-place on SoA (12, V) float2 (for exact M_ee^dag M_ee Schur-complement 2-step solve!)
__global__ void mask_odd_zero_soa_k(float2* __restrict__ v_soa, int L) {
    int V = L * L * L * L;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    if (((x + y + z + t) & 1) == 1) {
        #pragma unroll
        for (int sc = 0; sc < 12; ++sc) v_soa[(size_t)sc * V + lex] = make_float2(0.0f, 0.0f);
    }
}

// Gauge transform U_lex' = Omega(x) U_mu(x) Omega^dag(x+mu) & spinor v' = Omega(x) v(x) for Gate #2 audit
__global__ void gauge_transform_U_k(const float2* __restrict__ U, const float2* __restrict__ Om, float2* __restrict__ U_out, int L) {
    int V = L * L * L * L;
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    int tmp = lex;
    int x = tmp % L; tmp /= L;
    int y = tmp % L; tmp /= L;
    int z = tmp % L; tmp /= L;
    int t = tmp;
    int nbr[4] = {
        (((t * L + z) * L + y) * L) + ((x + 1 == L) ? 0 : x + 1),
        (((t * L + z) * L + ((y + 1 == L) ? 0 : y + 1)) * L) + x,
        (((t * L + ((z + 1 == L) ? 0 : z + 1)) * L + y) * L) + x,
        (((((t + 1 == L) ? 0 : t + 1) * L + z) * L + y) * L) + x,
    };
    float2 Ox[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) Ox[j] = Om[(size_t)lex * 9 + j];

    auto cmul_add = [](float2& acc, float2 a, float2 b) {
        acc.x = fmaf(a.x, b.x, fmaf(-a.y, b.y, acc.x));
        acc.y = fmaf(a.x, b.y, fmaf( a.y, b.x, acc.y));
    };

    for (int mu = 0; mu < 4; ++mu) {
        float2 U0[9], Oy[9], T[9];
        size_t uoff = ((size_t)mu * V + lex) * 9;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            U0[j] = U[uoff + j];
            Oy[j] = Om[(size_t)nbr[mu] * 9 + j];
        }
        // T = Ox @ U0
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                float2 s = make_float2(0.0f, 0.0f);
                for (int k = 0; k < 3; ++k) cmul_add(s, Ox[i * 3 + k], U0[k * 3 + j]);
                T[i * 3 + j] = s;
            }
        // U_out = T @ Oy^dag
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                float2 s = make_float2(0.0f, 0.0f);
                for (int k = 0; k < 3; ++k) {
                    float2 b = Oy[j * 3 + k];
                    cmul_add(s, T[i * 3 + k], make_float2(b.x, -b.y));
                }
                U_out[uoff + i * 3 + j] = s;
            }
    }
}

// Exact FP32 coarse projector y = P P^dag v on SoA spinors (12, V) using P_aos (Nb, 256, Nc, 6)
// Used for Gate #2 formal local SU(3) equivariance audit (independent of FP16 smoother rounding!)
__global__ void apply_P_Pdag_f32_k(
    const float2* __restrict__ P_aos,
    const float2* __restrict__ v_in,
    float2*       __restrict__ v_out,
    int L, int Lb, int Nc
) {
    int b = blockIdx.x;
    int loc = threadIdx.x; // 0..255
    int tmp = b;
    int bx = tmp % Lb; tmp /= Lb;
    int by = tmp % Lb; tmp /= Lb;
    int bz = tmp % Lb; tmp /= Lb;
    int bt = tmp;
    int lx = loc & 3, ly = (loc >> 2) & 3, lz = (loc >> 4) & 3, lt = (loc >> 6) & 3;
    int V = L * L * L * L;
    size_t lex = (((size_t)((bt << 2) + lt) * L + ((bz << 2) + lz)) * L + ((by << 2) + ly)) * L + ((bx << 2) + lx);

    // Load v(lex, 0..11) into registers: ch=0 -> sc=0..5, ch=1 -> sc=6..11
    float vr[12], vi[12];
    #pragma unroll
    for (int sc = 0; sc < 12; ++sc) {
        float2 x = v_in[(size_t)sc * V + lex];
        vr[sc] = x.x; vi[sc] = x.y;
    }

    __shared__ float smem[8];
    int lane = loc & 31, warp = loc >> 5;
    auto breduce = [&](float val) -> float {
        for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
        if (lane == 0) smem[warp] = val;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
            if (lane == 0) smem[0] = s;
        }
        __syncthreads();
        float ret = smem[0];
        __syncthreads();
        return ret;
    };

    int K_ch = Nc >> 1;
    size_t pbase = ((size_t)b * 256 + loc) * Nc * 6;
    float or_v[12] = {0}, oi_v[12] = {0};

    for (int ch = 0; ch < 2; ++ch) {
        int sc0 = ch * 6;
        for (int k = 0; k < K_ch; ++k) {
            int mode = ch * K_ch + k;
            float pr[6], pi[6];
            float dr = 0.0f, di = 0.0f;
            #pragma unroll
            for (int s = 0; s < 6; ++s) {
                float2 p = P_aos[pbase + mode * 6 + s];
                pr[s] = p.x; pi[s] = p.y;
                // conj(P) * v
                dr = fmaf(p.x, vr[sc0 + s], fmaf( p.y, vi[sc0 + s], dr));
                di = fmaf(p.x, vi[sc0 + s], fmaf(-p.y, vr[sc0 + s], di));
            }
            float cr = breduce(dr);
            float ci = breduce(di);
            #pragma unroll
            for (int s = 0; s < 6; ++s) {
                or_v[sc0 + s] = fmaf(pr[s], cr, fmaf(-pi[s], ci, or_v[sc0 + s]));
                oi_v[sc0 + s] = fmaf(pr[s], ci, fmaf( pi[s], cr, oi_v[sc0 + s]));
            }
        }
    }

    #pragma unroll
    for (int sc = 0; sc < 12; ++sc) {
        v_out[(size_t)sc * V + lex] = make_float2(or_v[sc], oi_v[sc]);
    }
}

__global__ void gauge_transform_spinor_soa_k(const float2* __restrict__ Om, const float2* __restrict__ v_in, float2* __restrict__ v_out, int V) {
    int lex = blockIdx.x * blockDim.x + threadIdx.x;
    if (lex >= V) return;
    float2 Ox[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) Ox[j] = Om[(size_t)lex * 9 + j];
    for (int sp = 0; sp < 4; ++sp) {
        float2 s_in[3];
        for (int c = 0; c < 3; ++c) s_in[c] = v_in[(size_t)(sp * 3 + c) * V + lex];
        for (int a = 0; a < 3; ++a) {
            float r = 0.0f, im = 0.0f;
            for (int b = 0; b < 3; ++b) {
                float2 o = Ox[a * 3 + b];
                r = fmaf(o.x, s_in[b].x, fmaf(-o.y, s_in[b].y, r));
                im = fmaf(o.x, s_in[b].y, fmaf(o.y, s_in[b].x, im));
            }
            v_out[(size_t)(sp * 3 + a) * V + lex] = make_float2(r, im);
        }
    }
}

// Base shared ZeroSyncV2 GPU solver workspace (used by BOTH ClassicalPolarAPEMg and NeuralGaugeRice!)
class ZeroSyncMgWorkspace {
public:
    ZeroSyncMgWorkspace(int L, int K_ch, int krylov_m = 4, bool use_v3 = true, int link_prec = 1, int spinor_prec = 0, int P_prec = 2, bool low_mem = false, int c_pool_m = 3)
        : L_(L), Lb_(L / 4), V_(L*L*L*L), Nb_((L/4)*(L/4)*(L/4)*(L/4)), K_ch_(K_ch), Nc_(2 * K_ch),
          krylov_m_(std::max(4, krylov_m)), c_pool_m_(std::max(3, c_pool_m)), use_v3_(use_v3), link_prec_(link_prec), spinor_prec_(spinor_prec), P_prec_(P_prec),
          low_mem_(low_mem || (L >= 48)) {
        alloc();
    }
    ~ZeroSyncMgWorkspace() { free_all(); }

    void resize_K_ch(int new_K_ch) {
        if (new_K_ch == K_ch_) return;
        free_basis_dep();
        K_ch_ = new_K_ch;
        Nc_ = 2 * K_ch_;
        alloc_basis_dep();
    }

    // Staged 3-phase low-memory setup for 64^4+: cuts peak setup RAM from ~56 GB down to ~40 GB
    // so full 64^4 QUDA+Gauge-RICE HMC maintains >= 30 GiB MemAvailable at ALL times!
    void enter_setup_phase_a_features() {
        if (!low_mem_) return;
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_Z_pool); fp(d_C_pool); fp(d_r); fp(d_tmp); fp(d_y_tmp);
        if (use_v3_) {
            fp(d_U_eo_f32); fp(d_x_h); fp(d_r_h);
            fp(d_P_fp4_u16); fp(d_P_fp8_u32); fp(d_Dc_soa_f16);
        }
        if (!d_U_f32)  CUDA_CHECK(cudaMalloc(&d_U_f32,  (size_t)4 * 6 * V_ * sizeof(float2)));
        if (!d_U_sm_a) CUDA_CHECK(cudaMalloc(&d_U_sm_a, (size_t)4 * 6 * V_ * sizeof(float2)));
        if (!d_U_sm_b) CUDA_CHECK(cudaMalloc(&d_U_sm_b, (size_t)4 * 6 * V_ * sizeof(float2)));
        if (!d_V_tree) CUDA_CHECK(cudaMalloc(&d_V_tree, (size_t)V_ * 9 * sizeof(float2)));
        if (!d_s_grid) CUDA_CHECK(cudaMalloc(&d_s_grid, (size_t)V_ * 28 * sizeof(float)));
        // FP16 M_r/M_i: cuts 16.9 GiB -> 8.45 GiB on 64^4 AND halves setup DRAM bandwidth!
        if (!d_M_r)    CUDA_CHECK(cudaMalloc(&d_M_r,    (size_t)Nb_ * 256 * 14 * 9 * sizeof(__half)));
        if (!d_M_i)    CUDA_CHECK(cudaMalloc(&d_M_i,    (size_t)Nb_ * 256 * 14 * 9 * sizeof(__half)));
    }
    void setup_phase_b_free_smear_alloc_P() {
        if (!low_mem_) return;
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_U_sm_a); fp(d_U_sm_b); // -6.44 GB before NN forward!
        if (!d_P_aos) CUDA_CHECK(cudaMalloc(&d_P_aos, (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(float2)));
    }
    void setup_phase_c_free_feats_alloc_Dc() {
        if (!low_mem_) return;
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_V_tree); fp(d_s_grid); fp(d_M_r); fp(d_M_i); // -11.5 GB before Dc assembly!
        if (!d_P_h_soa) CUDA_CHECK(cudaMalloc(&d_P_h_soa, (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(half2)));
        if (!d_Dc_f32)  CUDA_CHECK(cudaMalloc(&d_Dc_f32,  (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(float2)));
        if (!d_Dc_f16)  CUDA_CHECK(cudaMalloc(&d_Dc_f16,  (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(half2)));
        if (use_v3_) {
            if (!d_U_eo_f32) CUDA_CHECK(cudaMalloc(&d_U_eo_f32, (size_t)4 * 6 * V_ * sizeof(float2)));
            if (P_prec_ == 1 && !d_P_fp8_u32) CUDA_CHECK(cudaMalloc(&d_P_fp8_u32, (size_t)Nb_ * 256 * Nc_ * 3 * sizeof(uint32_t)));
            if (P_prec_ == 2 && !d_P_fp4_u16) CUDA_CHECK(cudaMalloc(&d_P_fp4_u16, (size_t)Nb_ * 256 * Nc_ * 3 * sizeof(uint16_t)));
            if (!d_Dc_soa_f16) CUDA_CHECK(cudaMalloc(&d_Dc_soa_f16, (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(half2)));
        }
    }
    void enter_setup_phase() {
        enter_setup_phase_a_features();
        if (low_mem_) {
            if (!d_P_aos)   CUDA_CHECK(cudaMalloc(&d_P_aos,   (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(float2)));
            if (!d_P_h_soa) CUDA_CHECK(cudaMalloc(&d_P_h_soa, (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(half2)));
            if (!d_Dc_f32)  CUDA_CHECK(cudaMalloc(&d_Dc_f32,  (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(float2)));
            if (!d_Dc_f16)  CUDA_CHECK(cudaMalloc(&d_Dc_f16,  (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(half2)));
        }
    }

    void exit_setup_phase(bool keep_P_aos = false) {
        if (!low_mem_) return;
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_U_sm_a); fp(d_U_sm_b); fp(d_V_tree); fp(d_s_grid); fp(d_M_r); fp(d_M_i);
        if (!keep_P_aos) fp(d_P_aos);
        if (use_v3_ && P_prec_ > 0) fp(d_P_h_soa);
        if (use_v3_) { fp(d_U_f32); fp(d_Dc_f32); fp(d_Dc_f16); }
        ensure_solve_pools();
    }

    void ensure_solve_pools() {
        size_t N12 = (size_t)12 * V_;
        if (!d_r)      CUDA_CHECK(cudaMalloc(&d_r,      N12 * sizeof(float2)));
        if (!d_tmp)    CUDA_CHECK(cudaMalloc(&d_tmp,    N12 * sizeof(float2)));
        if (!d_Z_pool) CUDA_CHECK(cudaMalloc(&d_Z_pool, (size_t)krylov_m_ * N12 * sizeof(float2)));
        if (!d_C_pool) CUDA_CHECK(cudaMalloc(&d_C_pool, (size_t)c_pool_m_ * N12 * sizeof(float2)));
        if (!d_y_tmp)  CUDA_CHECK(cudaMalloc(&d_y_tmp,  N12 * sizeof(float2)));
        size_t sm_bytes = (use_v3_ && spinor_prec_ == 1) ? ((size_t)26 * V_)
                        : (use_v3_ && spinor_prec_ == 2) ? ((size_t)24 * V_)
                        : (N12 * sizeof(half2));
        if (!d_x_h)    CUDA_CHECK(cudaMalloc(&d_x_h,    sm_bytes));
        if (!d_r_h)    CUDA_CHECK(cudaMalloc(&d_r_h,    sm_bytes));
    }

    void release_solve_pools() {
        if (!low_mem_) return;
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_r); fp(d_tmp); fp(d_Z_pool); fp(d_C_pool); fp(d_y_tmp); fp(d_x_h); fp(d_r_h);
    }

    int L_, Lb_, V_, Nb_, K_ch_, Nc_, krylov_m_, c_pool_m_;
    bool use_v3_;
    int link_prec_, spinor_prec_, P_prec_;
    bool low_mem_;
    float2* d_U_f32 = nullptr;
    float2* d_U_eo_f32 = nullptr;
    half2*  d_U_f16 = nullptr;
    uint2*  d_U_eo_h = nullptr;
    uint32_t* d_U_eo_f8 = nullptr;
    uint16_t* d_U_eo_f4 = nullptr;
    float2* d_U_sm_a = nullptr;
    float2* d_U_sm_b = nullptr;
    float2* d_V_tree = nullptr;
    float*  d_s_grid = nullptr;
    __half* d_M_r = nullptr;
    __half* d_M_i = nullptr;

    float2* d_P_aos = nullptr;
    half2*  d_P_h_soa = nullptr;
    uint32_t* d_P_fp8_u32 = nullptr;
    float*  d_P_scale_eff = nullptr;
    uint16_t* d_P_fp4_u16 = nullptr;
    float*  d_P_scale_fp4 = nullptr;
    float2* d_Dc_f32 = nullptr;
    half2*  d_Dc_f16 = nullptr;
    half2*  d_Dc_soa_f16 = nullptr;

    float2* d_r = nullptr;
    float2* d_tmp = nullptr;
    float2* d_Z_pool = nullptr;
    float2* d_C_pool = nullptr;
    half2*  d_x_h = nullptr;
    half2*  d_r_h = nullptr;
    half2*  d_Ar_h = nullptr;
    float2* d_c_pool = nullptr;
    float*  d_st = nullptr;
    float2* d_y_tmp = nullptr;
    float2* d_U_bc_tmp = nullptr;

private:
    void alloc() {
        size_t N12 = (size_t)12 * V_;
        if (!low_mem_) {
            CUDA_CHECK(cudaMalloc(&d_U_f32,    (size_t)4 * 6 * V_ * sizeof(float2)));
        }
        if (!use_v3_) {
            CUDA_CHECK(cudaMalloc(&d_U_f16,    (size_t)4 * 6 * V_ * sizeof(half2)));
        }
        if (use_v3_) {
            if (!low_mem_) {
                CUDA_CHECK(cudaMalloc(&d_U_eo_f32, (size_t)4 * 6 * V_ * sizeof(float2)));
            }
            if (link_prec_ == 0) CUDA_CHECK(cudaMalloc(&d_U_eo_h,  (size_t)4 * 3 * V_ * sizeof(uint2)));
            if (link_prec_ == 1) CUDA_CHECK(cudaMalloc(&d_U_eo_f8, (size_t)4 * 3 * V_ * sizeof(uint32_t)));
            if (link_prec_ == 2) CUDA_CHECK(cudaMalloc(&d_U_eo_f4, (size_t)4 * 3 * V_ * sizeof(uint16_t)));
        }
        if (!low_mem_) {
            CUDA_CHECK(cudaMalloc(&d_U_sm_a,   (size_t)4 * 6 * V_ * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_U_sm_b,   (size_t)4 * 6 * V_ * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_V_tree,   (size_t)V_ * 9 * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_s_grid,   (size_t)V_ * 28 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_M_r,      (size_t)Nb_ * 256 * 14 * 9 * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_M_i,      (size_t)Nb_ * 256 * 14 * 9 * sizeof(__half)));
            ensure_solve_pools();
        }
        if (!use_v3_) {
            CUDA_CHECK(cudaMalloc(&d_Ar_h,   N12 * sizeof(half2)));
        }
        CUDA_CHECK(cudaMalloc(&d_st,     64 * sizeof(float)));
        d_U_bc_tmp = nullptr;

        alloc_basis_dep();
    }

    void alloc_basis_dep() {
        if (!low_mem_) {
            CUDA_CHECK(cudaMalloc(&d_P_aos,       (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_P_h_soa,     (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(half2)));
            CUDA_CHECK(cudaMalloc(&d_Dc_f32,      (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_Dc_f16,      (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(half2)));
        } else if (use_v3_ && P_prec_ == 0) {
            CUDA_CHECK(cudaMalloc(&d_P_h_soa,     (size_t)Nb_ * 256 * Nc_ * 6 * sizeof(half2)));
        }
        if (use_v3_ && P_prec_ == 1) {
            CUDA_CHECK(cudaMalloc(&d_P_fp8_u32,   (size_t)Nb_ * 256 * Nc_ * 3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_P_scale_eff, (size_t)Nb_ * Nc_ * sizeof(float)));
        }
        if (use_v3_ && P_prec_ == 2) {
            CUDA_CHECK(cudaMalloc(&d_P_fp4_u16,   (size_t)Nb_ * 256 * Nc_ * 3 * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_P_scale_fp4, (size_t)Nb_ * Nc_ * sizeof(float)));
        }
        if (use_v3_) {
            CUDA_CHECK(cudaMalloc(&d_Dc_soa_f16,  (size_t)Nb_ * 9 * Nc_ * Nc_ * sizeof(half2)));
        }
        CUDA_CHECK(cudaMalloc(&d_c_pool,      (size_t)8 * Nb_ * Nc_ * sizeof(float2)));
    }

    void free_basis_dep() {
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_P_aos); fp(d_P_h_soa); fp(d_P_fp8_u32); fp(d_P_scale_eff);
        fp(d_P_fp4_u16); fp(d_P_scale_fp4);
        fp(d_Dc_f32); fp(d_Dc_f16); fp(d_Dc_soa_f16); fp(d_c_pool);
    }

    void free_all() {
        free_basis_dep();
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_U_f32); fp(d_U_eo_f32); fp(d_U_f16); fp(d_U_eo_h); fp(d_U_eo_f8); fp(d_U_eo_f4); fp(d_U_sm_a); fp(d_U_sm_b); fp(d_V_tree);
        fp(d_s_grid); fp(d_M_r); fp(d_M_i);
        fp(d_r); fp(d_tmp); fp(d_Z_pool); fp(d_C_pool);
        fp(d_x_h); fp(d_r_h); fp(d_Ar_h); fp(d_st); fp(d_y_tmp); fp(d_U_bc_tmp);
    }
};

// ---------------------------------------------------------------------------
// 1. NullPreconditioner (--precond none)
// ---------------------------------------------------------------------------
class NullPreconditioner final : public IPreconditioner {
public:
    explicit NullPreconditioner(const PrecondConfig& cfg) : cfg_(cfg) {}
    PrecondMode mode() const override { return PrecondMode::NONE; }
    std::string name() const override { return "None (Unpreconditioned)"; }
    ModelMetadata metadata() const override { return ModelMetadata{"none", "No preconditioner"}; }
    int lattice_L() const override { return cfg_.L; }
    int Nc() const override { return 0; }
    void reload_weights(const std::string&) override {}
    double setup(const void*, float, bool, cudaStream_t) override { return 0.0; }
    void apply_vcycle(void* z, const void* r, float, bool, cudaStream_t stream) override {
        size_t bytes = (size_t)12 * cfg_.L * cfg_.L * cfg_.L * cfg_.L * sizeof(float2);
        CUDA_CHECK(cudaMemcpyAsync(z, r, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    void apply_D_f32(const void*, void*, float, bool, cudaStream_t) override {
        throw std::runtime_error("NullPreconditioner does not own a gauge operator; use QUDA directly.");
    }
    SolveResult solve_direct(void*, const void*, float, bool, double, int, cudaStream_t) override {
        throw std::runtime_error("NullPreconditioner: direct solve should route to QUDA.");
    }
    SolveResult solve_normop(void*, const void*, float, double, int, bool, cudaStream_t) override {
        throw std::runtime_error("NullPreconditioner: normop solve should route to QUDA.");
    }
    const void* get_P_aos_gpu() const override { return nullptr; }
private:
    PrecondConfig cfg_;
};

// ---------------------------------------------------------------------------
// 2. Shared Two-Level MG Base (Classical Polar-APE6 & Neural Gauge-RICE)
// ---------------------------------------------------------------------------
class TwoLevelMgPreconditionerBase : public IPreconditioner {
public:
    TwoLevelMgPreconditionerBase(const PrecondConfig& cfg, int K_ch)
        : cfg_(cfg), ws_(cfg.L, K_ch, (cfg.outer_solver == 1) ? std::min(16, std::max(4, cfg.fgcr_m)) : 4,
                         cfg.use_v3_quda_opt, cfg.link_prec, cfg.spinor_prec, cfg.P_prec, cfg.low_mem_mode,
                         (cfg.outer_solver == 1) ? std::min(16, std::max(4, cfg.fgcr_m)) : 3) {}

    void release_solve_scratch() override { ws_.release_solve_pools(); }

    int lattice_L() const override { return cfg_.L; }
    int Nc() const override { return ws_.Nc_; }
    const void* get_P_aos_gpu() const override { return ws_.d_P_aos; }

    const void* select_U_eo() const {
        if (cfg_.link_prec == 2) return ws_.d_U_eo_f4;
        if (cfg_.link_prec == 1) return ws_.d_U_eo_f8;
        return ws_.d_U_eo_h;
    }
    const void* select_P_v() const {
        if (cfg_.P_prec == 2) return ws_.d_P_fp4_u16;
        if (cfg_.P_prec == 1) return ws_.d_P_fp8_u32;
        return ws_.d_P_h_soa;
    }
    const void* select_P_sc() const {
        return (cfg_.P_prec == 2) ? (const void*)ws_.d_P_scale_fp4 : (const void*)ws_.d_P_scale_eff;
    }

    void profile_vcycle(const void* r_soa_in, void* z_soa_out, float kappa, bool dag, int n_rep) override {
        if (cfg_.use_v3_quda_opt && cfg_.smoother_mode == 2) {
            v3_profile_vcycle_breakdown(
                ws_.d_U_eo_f32, select_U_eo(), cfg_.link_prec, cfg_.spinor_prec,
                select_P_v(), select_P_sc(), cfg_.P_prec,
                ws_.d_Dc_soa_f16, r_soa_in, z_soa_out,
                ws_.d_r, ws_.d_tmp, ws_.d_y_tmp, ws_.d_x_h, ws_.d_r_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters, n_rep
            );
        } else {
            zs_profile_vcycle_breakdown(
                ws_.d_U_f32, ws_.d_U_f16, ws_.d_P_h_soa, ws_.d_Dc_f16, 1,
                r_soa_in, z_soa_out,
                ws_.d_tmp, ws_.d_x_h, ws_.d_r_h, ws_.d_Ar_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters, n_rep
            );
        }
    }

    void apply_D_f32(const void* in_soa, void* out_soa, float kappa, bool dag, cudaStream_t stream) override {
        zs_wilson_full_f32(ws_.d_U_f32, in_soa, out_soa, ws_.L_, kappa, dag ? 1 : 0, (void*)stream);
    }

    void apply_vcycle(void* z_soa_out, const void* r_soa_in, float kappa, bool dag, cudaStream_t stream) override {
        ws_.ensure_solve_pools();
        if (cfg_.use_v3_quda_opt && cfg_.smoother_mode == 2) {
            v3_apply_vcycle(
                select_U_eo(), cfg_.link_prec, cfg_.spinor_prec,
                select_P_v(), select_P_sc(), cfg_.P_prec,
                ws_.d_Dc_soa_f16, r_soa_in, z_soa_out,
                ws_.d_r, ws_.d_tmp,
                ws_.d_x_h, ws_.d_r_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters, (void*)stream
            );
        } else {
            zs_apply_vcycle(
                ws_.d_U_f32, ws_.d_U_f16, ws_.d_P_h_soa, ws_.d_Dc_f16, 1,
                r_soa_in, z_soa_out,
                ws_.d_tmp, ws_.d_x_h, ws_.d_r_h, ws_.d_Ar_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters, (void*)stream
            );
        }
    }

    SolveResult solve_direct(
        void* x_soa, const void* b_soa, float kappa, bool dag,
        double tol, int max_iter, cudaStream_t stream
    ) override {
        ws_.ensure_solve_pools();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        float tres = 1.0f;
        int it = 0;
        if (cfg_.outer_solver == 1) {
            it = zs_solve_fgcr_2level_ex(
                ws_.d_U_f32, ws_.d_U_f16, ws_.d_P_h_soa, ws_.d_Dc_f16, 1,
                b_soa, x_soa,
                ws_.d_r, ws_.d_tmp, ws_.d_Z_pool, ws_.d_C_pool,
                ws_.d_x_h, ws_.d_r_h, ws_.d_Ar_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0,
                (float)tol, ws_.krylov_m_, max_iter, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters, cfg_.smoother_mode,
                &tres, (void*)stream
            );
        } else if (cfg_.use_v3_quda_opt && cfg_.smoother_mode == 2) {
            it = v3_solve_pbicgstab_2level(
                ws_.d_U_eo_f32, select_U_eo(), cfg_.link_prec, cfg_.spinor_prec,
                select_P_v(), select_P_sc(), cfg_.P_prec,
                ws_.d_Dc_soa_f16, b_soa, x_soa,
                ws_.d_r, ws_.d_tmp, ws_.d_Z_pool, ws_.d_C_pool,
                ws_.d_x_h, ws_.d_r_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0,
                (float)tol, max_iter, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters,
                &tres, (void*)stream
            );
        } else {
            it = zs_solve_pbicgstab_2level(
                ws_.d_U_f32, ws_.d_U_f16, ws_.d_P_h_soa, ws_.d_Dc_f16, 1,
                b_soa, x_soa,
                ws_.d_r, ws_.d_tmp, ws_.d_Z_pool, ws_.d_C_pool,
                ws_.d_x_h, ws_.d_r_h, ws_.d_Ar_h, ws_.d_c_pool, ws_.d_st,
                ws_.L_, ws_.K_ch_, kappa, dag ? 1 : 0,
                (float)tol, max_iter, cfg_.nu_post, cfg_.omega_sor, cfg_.coarse_iters, cfg_.smoother_mode,
                &tres, (void*)stream
            );
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        SolveResult res;
        res.iters = it;
        res.outer_refinements = 1;
        res.true_res = (double)tres;
        res.solve_ms = ms;
        res.converged = (tres <= (float)tol * 1.05f);
        return res;
    }

    SolveResult solve_normop(
        void* x_soa, const void* b_soa, float kappa,
        double tol, int max_iter, bool even_odd_mask, cudaStream_t stream
    ) override {
        ws_.ensure_solve_pools();
        auto r1 = solve_direct(ws_.d_y_tmp, b_soa, kappa, true, tol, max_iter, stream);
        if (even_odd_mask) {
            mask_odd_zero_soa_k<<<(ws_.V_ + 255) / 256, 256, 0, stream>>>(ws_.d_y_tmp, ws_.L_);
        }
        auto r2 = solve_direct(x_soa, ws_.d_y_tmp, kappa, false, tol, max_iter, stream);
        SolveResult out;
        out.iters = r1.iters + r2.iters;
        out.outer_refinements = 1;
        out.true_res = std::max(r1.true_res, r2.true_res);
        out.solve_ms = r1.solve_ms + r2.solve_ms;
        out.converged = r1.converged && r2.converged;
        return out;
    }

protected:
    const void* prepare_bc_gauge(const void* U_lex_gpu, cudaStream_t stream) {
        if (!cfg_.antiperiodic_t) return U_lex_gpu;
        size_t bytes = (size_t)4 * ws_.V_ * 9 * sizeof(float2);
        if (!ws_.d_U_bc_tmp) {
            CUDA_CHECK(cudaMalloc(&ws_.d_U_bc_tmp, bytes));
        }
        CUDA_CHECK(cudaMemcpyAsync(ws_.d_U_bc_tmp, U_lex_gpu, bytes, cudaMemcpyDeviceToDevice, stream));
        int L3 = ws_.L_ * ws_.L_ * ws_.L_;
        apply_antiperiodic_t_lex_k<<<(L3 + 255) / 256, 256, 0, stream>>>(ws_.d_U_bc_tmp, ws_.L_);
        return ws_.d_U_bc_tmp;
    }

    PrecondConfig cfg_;
    ZeroSyncMgWorkspace ws_;
    bool basis_ready_ = false;
};

// ---------------------------------------------------------------------------
// 3. ClassicalPolarAPEMgPreconditioner (--precond classical)
// ---------------------------------------------------------------------------
class ClassicalPolarAPEMgPreconditioner final : public TwoLevelMgPreconditionerBase {
public:
    explicit ClassicalPolarAPEMgPreconditioner(const PrecondConfig& cfg)
        : TwoLevelMgPreconditionerBase(cfg, 6) {}

    PrecondMode mode() const override { return PrecondMode::CLASSICAL_APE6; }
    std::string name() const override { return "Classical Polar-APE6 Tree MG (Nc=12, RB-SOR)"; }
    ModelMetadata metadata() const override {
        ModelMetadata m;
        m.name = "classical_polar_ape6";
        m.notes = "Zero-weight analytical Polar-APE6 block-tree MG";
        m.n_params = 0; m.M_modes = 2; m.Nc = 12; m.n_ape = cfg_.classical_n_ape; m.ape_alpha = cfg_.classical_ape_alpha;
        return m;
    }
    void reload_weights(const std::string&) override {}

    double generate_basis_only(const void* U_lex_gpu, float kappa, cudaStream_t stream) override {
        (void)kappa;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        const void* U_use = prepare_bc_gauge(U_lex_gpu, stream);
        zs_pack_gauge_and_ape_tree(
            U_use, ws_.d_U_f32, ws_.d_U_f16, ws_.d_U_sm_a, ws_.d_U_sm_b, ws_.d_V_tree,
            ws_.L_, cfg_.classical_n_ape, cfg_.classical_ape_alpha, (void*)stream
        );
        build_classical_tree_P_k<<<ws_.Nb_, 256, 0, stream>>>(ws_.d_V_tree, ws_.d_P_aos, ws_.L_, ws_.Lb_);
        basis_ready_ = true;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    double setup(const void* U_lex_gpu, float kappa, bool reuse_basis, cudaStream_t stream) override {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        bool do_full = (!reuse_basis || !basis_ready_ || (ws_.low_mem_ && !ws_.d_P_aos));
        ws_.enter_setup_phase();
        const void* U_use = prepare_bc_gauge(U_lex_gpu, stream);
        if (do_full) {
            zs_pack_gauge_and_ape_tree(
                U_use, ws_.d_U_f32, ws_.d_U_f16, ws_.d_U_sm_a, ws_.d_U_sm_b, ws_.d_V_tree,
                ws_.L_, cfg_.classical_n_ape, cfg_.classical_ape_alpha, (void*)stream
            );
            build_classical_tree_P_k<<<ws_.Nb_, 256, 0, stream>>>(ws_.d_V_tree, ws_.d_P_aos, ws_.L_, ws_.Lb_);
            basis_ready_ = true;
        } else {
            zs_pack_gauge_and_ape_tree(
                U_use, ws_.d_U_f32, ws_.d_U_f16, ws_.d_U_sm_a, ws_.d_U_sm_b, ws_.d_V_tree,
                ws_.L_, 0, cfg_.classical_ape_alpha, (void*)stream
            );
        }
        zs_pack_P_and_assemble_Dc(
            ws_.d_U_f32, ws_.d_P_aos, ws_.d_P_h_soa, ws_.d_Dc_f32, ws_.d_Dc_f16,
            ws_.L_, ws_.K_ch_, kappa, (void*)stream
        );
        if (cfg_.use_v3_quda_opt) {
            v3_pack_gauge_eo(ws_.d_U_f32, ws_.d_U_eo_f32, ws_.d_U_eo_h, ws_.d_U_eo_f8, ws_.d_U_eo_f4, ws_.L_, (void*)stream);
            v3_prepare_P_and_Dc_soa(ws_.d_P_h_soa, ws_.d_P_fp8_u32, ws_.d_P_scale_eff, ws_.d_P_fp4_u16, ws_.d_P_scale_fp4, ws_.d_Dc_f16, ws_.d_Dc_soa_f16, ws_.L_, ws_.K_ch_, (void*)stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (ws_.low_mem_) ws_.exit_setup_phase(/*keep_P_aos=*/false);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};

// ---------------------------------------------------------------------------
// 4. NeuralGaugeRicePreconditioner (--precond gauge-rice --precond-weights ...)
// ---------------------------------------------------------------------------
class NeuralGaugeRicePreconditioner final : public TwoLevelMgPreconditionerBase {
public:
    explicit NeuralGaugeRicePreconditioner(const PrecondConfig& cfg)
        : TwoLevelMgPreconditionerBase(cfg, 6), net_(cfg.L) {
        if (!cfg.weights_path.empty()) {
            reload_weights(cfg.weights_path);
        }
    }

    PrecondMode mode() const override { return PrecondMode::GAUGE_RICE_NEURAL; }
    std::string name() const override {
        const auto& m = net_.metadata();
        return "Gauge-RICE Neural (" + m.name + ", " + std::to_string(m.n_params) + " params, Nc=" + std::to_string(m.Nc) + ")";
    }
    ModelMetadata metadata() const override { return net_.metadata(); }

    void reload_weights(const std::string& weights_path) override {
        net_.load_grice(weights_path);
        ws_.resize_K_ch(net_.K_ch());
        basis_ready_ = false;
    }

    double generate_basis_only(const void* U_lex_gpu, float kappa, cudaStream_t stream) override {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        ws_.enter_setup_phase();
        const void* U_use = prepare_bc_gauge(U_lex_gpu, stream);
        int n_ape = net_.n_ape();
        float alpha = net_.ape_alpha();
        zs_pack_gauge_and_ape_tree(
            U_use, ws_.d_U_f32, ws_.d_U_f16, ws_.d_U_sm_a, ws_.d_U_sm_b, ws_.d_V_tree,
            ws_.L_, n_ape, alpha, (void*)stream
        );
        const void* U_ape_soa = (n_ape % 2 == 1) ? (const void*)ws_.d_U_sm_a : (const void*)ws_.d_U_sm_b;
        zs_extract_features_v3_f16(
            ws_.d_U_f32, U_ape_soa, ws_.d_V_tree,
            ws_.d_s_grid, ws_.d_M_r, ws_.d_M_i,
            ws_.L_, kappa, (void*)stream
        );
        net_.forward_from_features(
            ws_.d_s_grid, ws_.d_M_r, ws_.d_M_i, ws_.d_V_tree, ws_.d_P_aos, stream, kappa, /*m_is_f16=*/true
        );
        basis_ready_ = true;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (ws_.low_mem_) {
            net_.release_workspace();
            ws_.exit_setup_phase(/*keep_P_aos=*/true);
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    double setup(const void* U_lex_gpu, float kappa, bool reuse_basis, cudaStream_t stream) override {
        void* non_owned = nullptr;
        return setup_impl(U_lex_gpu, non_owned, kappa, reuse_basis, stream);
    }

    double setup_and_consume(void*& U_lex_gpu_ptr, float kappa, bool reuse_basis, cudaStream_t stream) override {
        return setup_impl(U_lex_gpu_ptr, U_lex_gpu_ptr, kappa, reuse_basis, stream);
    }

private:
    double setup_impl(const void* U_lex_gpu, void*& consume_ptr, float kappa, bool reuse_basis, cudaStream_t stream) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();
        // In low_mem mode on 56^4+, d_P_aos is freed after setup so reuse_basis requires full refresh when !d_P_aos
        bool do_full = (!reuse_basis || !basis_ready_ || (ws_.low_mem_ && !ws_.d_P_aos));
        const void* U_use = prepare_bc_gauge(U_lex_gpu, stream);
        if (do_full) {
            ws_.enter_setup_phase_a_features();
            int n_ape = net_.n_ape();
            float alpha = net_.ape_alpha();
            zs_pack_gauge_and_ape_tree(
                U_use, ws_.d_U_f32, ws_.d_U_f16, ws_.d_U_sm_a, ws_.d_U_sm_b, ws_.d_V_tree,
                ws_.L_, n_ape, alpha, (void*)stream
            );
            if (consume_ptr) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(consume_ptr); consume_ptr = nullptr; // Free 4.5 GiB U_lex BEFORE feature/NN peak!
            }
            const void* U_ape_soa = (n_ape % 2 == 1) ? (const void*)ws_.d_U_sm_a : (const void*)ws_.d_U_sm_b;
            zs_extract_features_v3_f16(
                ws_.d_U_f32, U_ape_soa, ws_.d_V_tree,
                ws_.d_s_grid, ws_.d_M_r, ws_.d_M_i,
                ws_.L_, kappa, (void*)stream
            );
            if (ws_.low_mem_) CUDA_CHECK(cudaStreamSynchronize(stream));
            ws_.setup_phase_b_free_smear_alloc_P();
            net_.forward_from_features(
                ws_.d_s_grid, ws_.d_M_r, ws_.d_M_i, ws_.d_V_tree, ws_.d_P_aos, stream, kappa, /*m_is_f16=*/true
            );
            if (ws_.low_mem_) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                net_.release_workspace();
            }
            ws_.setup_phase_c_free_feats_alloc_Dc();
            basis_ready_ = true;
        } else {
            ws_.enter_setup_phase();
            zs_pack_gauge_and_ape_tree(
                U_use, ws_.d_U_f32, ws_.d_U_f16, ws_.d_U_sm_a, ws_.d_U_sm_b, ws_.d_V_tree,
                ws_.L_, 0, net_.ape_alpha(), (void*)stream
            );
            if (consume_ptr) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(consume_ptr); consume_ptr = nullptr;
            }
        }
        zs_pack_P_and_assemble_Dc(
            ws_.d_U_f32, ws_.d_P_aos, ws_.d_P_h_soa, ws_.d_Dc_f32, ws_.d_Dc_f16,
            ws_.L_, ws_.K_ch_, kappa, (void*)stream
        );
        if (cfg_.use_v3_quda_opt) {
            v3_pack_gauge_eo(ws_.d_U_f32, ws_.d_U_eo_f32, ws_.d_U_eo_h, ws_.d_U_eo_f8, ws_.d_U_eo_f4, ws_.L_, (void*)stream);
            v3_prepare_P_and_Dc_soa(ws_.d_P_h_soa, ws_.d_P_fp8_u32, ws_.d_P_scale_eff, ws_.d_P_fp4_u16, ws_.d_P_scale_fp4, ws_.d_Dc_f16, ws_.d_Dc_soa_f16, ws_.L_, ws_.K_ch_, (void*)stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (ws_.low_mem_) {
            // Keep P_aos only if reuse_k > 1 AND we have room; otherwise free all 9.66 GB of P_aos too!
            ws_.exit_setup_phase(/*keep_P_aos=*/false);
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    UFormerCuBLAS net_;
};

} // anonymous namespace

// ===========================================================================
// Public Factory & Utilities
// ===========================================================================
PrecondMode parse_precond_mode(const std::string& s) {
    std::string lo = s;
    std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) { return std::tolower(c); });
    if (lo == "none" || lo == "off" || lo == "quda") return PrecondMode::NONE;
    if (lo == "classical" || lo == "ape6" || lo == "tree") return PrecondMode::CLASSICAL_APE6;
    if (lo == "gauge-rice" || lo == "gauge_rice" || lo == "neural" || lo == "grice") return PrecondMode::GAUGE_RICE_NEURAL;
    throw std::invalid_argument("Unknown --precond mode: '" + s + "' (expected: none | classical | gauge-rice)");
}

std::string to_string(PrecondMode m) {
    switch (m) {
        case PrecondMode::NONE: return "none";
        case PrecondMode::CLASSICAL_APE6: return "classical";
        case PrecondMode::GAUGE_RICE_NEURAL: return "gauge-rice";
    }
    return "unknown";
}

std::unique_ptr<IPreconditioner> create_preconditioner(PrecondMode mode, const PrecondConfig& cfg) {
    switch (mode) {
        case PrecondMode::NONE:
            return std::make_unique<NullPreconditioner>(cfg);
        case PrecondMode::CLASSICAL_APE6:
            return std::make_unique<ClassicalPolarAPEMgPreconditioner>(cfg);
        case PrecondMode::GAUGE_RICE_NEURAL:
            if (cfg.weights_path.empty())
                throw std::invalid_argument("GAUGE_RICE_NEURAL requires PrecondConfig::weights_path (.grice file)!");
            return std::make_unique<NeuralGaugeRicePreconditioner>(cfg);
    }
    throw std::invalid_argument("Invalid PrecondMode");
}

void apply_antiperiodic_t_lex_gpu(void* d_U_lex, int L, cudaStream_t stream) {
    int L3 = L * L * L;
    apply_antiperiodic_t_lex_k<<<(L3 + 255) / 256, 256, 0, stream>>>((float2*)d_U_lex, L);
}

void qdp_eo_f64_to_lex_f32_gpu(const void* d_U_eo_f64, void* d_U_lex_f32, int L, bool antiperiodic_t, cudaStream_t stream) {
    int V = L * L * L * L;
    qdp_eo_f64_to_lex_f32_k<<<(V + 255) / 256, 256, 0, stream>>>((const double2*)d_U_eo_f64, (float2*)d_U_lex_f32, L, antiperiodic_t);
}

void qdp_eo_f32_to_lex_f32_gpu(const void* d_U_eo_f32, void* d_U_lex_f32, int L, bool antiperiodic_t, cudaStream_t stream) {
    int V = L * L * L * L;
    qdp_eo_f32_to_lex_f32_k<<<(V + 255) / 256, 256, 0, stream>>>((const float2*)d_U_eo_f32, (float2*)d_U_lex_f32, L, antiperiodic_t);
}

void quda_even_f64_to_gr_soa_f32(const void* d_even_f64, void* d_soa_f32, int L, cudaStream_t stream) {
    int V = L * L * L * L;
    quda_even_f64_to_gr_soa_f32_k<<<(V + 255) / 256, 256, 0, stream>>>((const double2*)d_even_f64, (float2*)d_soa_f32, L);
}

void gr_soa_f32_to_quda_even_f64(const void* d_soa_f32, void* d_even_f64, int L, cudaStream_t stream) {
    int V = L * L * L * L;
    gr_soa_f32_to_quda_even_f64_k<<<(V + 255) / 256, 256, 0, stream>>>((const float2*)d_soa_f32, (double2*)d_even_f64, L);
}

void gr_soa_f32_add_to_quda_even_f64(const void* d_soa_f32, void* d_even_f64, double scale, int L, cudaStream_t stream) {
    int V = L * L * L * L;
    gr_soa_f32_add_to_quda_even_f64_k<<<(V + 255) / 256, 256, 0, stream>>>((const float2*)d_soa_f32, (double2*)d_even_f64, scale, L);
}

void expand_P_aos_to_quda_full_eo_f32(
    const void* d_P_aos, int L, int Nc, int n_vec, int k_vec,
    void* d_out_full_eo_f32, cudaStream_t stream
) {
    (void)n_vec;
    int V = L * L * L * L;
    int Lb = L / 4;
    expand_P_aos_to_quda_full_eo_f32_k<<<(V + 255) / 256, 256, 0, stream>>>(
        (const float2*)d_P_aos, (float2*)d_out_full_eo_f32, L, Lb, Nc, k_vec
    );
}

void expand_P_aos_to_gr_soa_f32(
    const void* d_P_aos, int L, int Nc, int n_vec, int k_vec,
    void* d_out_gr_soa_f32, cudaStream_t stream
) {
    (void)n_vec;
    int V = L * L * L * L;
    int Lb = L / 4;
    expand_P_aos_to_gr_soa_f32_k<<<(V + 255) / 256, 256, 0, stream>>>(
        (const float2*)d_P_aos, (float2*)d_out_gr_soa_f32, L, Lb, Nc, k_vec
    );
}

void gr_soa_f32_to_quda_full_eo_f32(
    const void* d_gr_soa_f32, int L, void* d_out_full_eo_f32, cudaStream_t stream
) {
    int V = L * L * L * L;
    gr_soa_f32_to_quda_full_eo_f32_k<<<(V + 255) / 256, 256, 0, stream>>>(
        (const float2*)d_gr_soa_f32, (float2*)d_out_full_eo_f32, L
    );
}

void load_quda_bin_to_lex_gpu(const std::string& path, int L, void* d_U_lex_out, bool antiperiodic_t) {
    size_t V = (size_t)L * L * L * L;
    size_t n_c128 = 4 * V * 9;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open gauge file: " + path);
    std::vector<double2> host_eo(n_c128);
    f.read(reinterpret_cast<char*>(host_eo.data()), (std::streamsize)(n_c128 * sizeof(double2)));
    if (!f) throw std::runtime_error("Short read on gauge file: " + path);

    double2* d_eo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_eo, n_c128 * sizeof(double2)));
    CUDA_CHECK(cudaMemcpy(d_eo, host_eo.data(), n_c128 * sizeof(double2), cudaMemcpyHostToDevice));
    qdp_eo_f64_to_lex_f32_gpu(d_eo, d_U_lex_out, L, antiperiodic_t, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_eo);
}

double measure_local_su3_equivariance(IPreconditioner& precond, const void* d_U_lex, float kappa, uint64_t seed) {
    int L = precond.lattice_L();
    size_t V = (size_t)L * L * L * L;
    size_t N12 = 12 * V;

    // Generate random local SU(3) gauge field Omega(x) on host (Haar-like Gram-Schmidt per site)
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float2> h_Om(V * 9);
    for (size_t s = 0; s < V; ++s) {
        float2 r0[3], r1[3], r2[3];
        for (int c = 0; c < 3; ++c) { r0[c] = make_float2(nd(rng), nd(rng)); r1[c] = make_float2(nd(rng), nd(rng)); }
        float n0 = 0.0f;
        for (int c = 0; c < 3; ++c) n0 += r0[c].x * r0[c].x + r0[c].y * r0[c].y;
        n0 = 1.0f / std::sqrt(std::max(n0, 1e-12f));
        for (int c = 0; c < 3; ++c) { r0[c].x *= n0; r0[c].y *= n0; }
        // r1 -= <r0, r1> r0
        float dr = 0.0f, di = 0.0f;
        for (int c = 0; c < 3; ++c) {
            dr += r0[c].x * r1[c].x + r0[c].y * r1[c].y;
            di += r0[c].x * r1[c].y - r0[c].y * r1[c].x;
        }
        for (int c = 0; c < 3; ++c) {
            r1[c].x -= (dr * r0[c].x - di * r0[c].y);
            r1[c].y -= (dr * r0[c].y + di * r0[c].x);
        }
        float n1 = 0.0f;
        for (int c = 0; c < 3; ++c) n1 += r1[c].x * r1[c].x + r1[c].y * r1[c].y;
        n1 = 1.0f / std::sqrt(std::max(n1, 1e-12f));
        for (int c = 0; c < 3; ++c) { r1[c].x *= n1; r1[c].y *= n1; }
        auto cc = [](float2 a1, float2 b2, float2 a2, float2 b1) {
            float rr = a1.x * b2.x - a1.y * b2.y - (a2.x * b1.x - a2.y * b1.y);
            float ii = a1.x * b2.y + a1.y * b2.x - (a2.x * b1.y + a2.y * b1.x);
            return make_float2(rr, -ii);
        };
        r2[0] = cc(r0[1], r1[2], r0[2], r1[1]);
        r2[1] = cc(r0[2], r1[0], r0[0], r1[2]);
        r2[2] = cc(r0[0], r1[1], r0[1], r1[0]);
        for (int c = 0; c < 3; ++c) {
            h_Om[s * 9 + 0 + c] = r0[c];
            h_Om[s * 9 + 3 + c] = r1[c];
            h_Om[s * 9 + 6 + c] = r2[c];
        }
    }

    std::vector<float2> h_v(N12);
    for (size_t i = 0; i < N12; ++i) h_v[i] = make_float2(nd(rng), nd(rng));

    float2 *d_Om = nullptr, *d_U_tf = nullptr, *d_v = nullptr, *d_v_tf = nullptr, *d_z1 = nullptr, *d_z1_tf = nullptr, *d_z2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Om,    V * 9 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_U_tf,  4 * V * 9 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_v,     N12 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_v_tf,  N12 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_z1,    N12 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_z1_tf, N12 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_z2,    N12 * sizeof(float2)));

    CUDA_CHECK(cudaMemcpy(d_Om, h_Om.data(), V * 9 * sizeof(float2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v,  h_v.data(),  N12 * sizeof(float2),   cudaMemcpyHostToDevice));

    // Path 1: z1 = (P[U] P[U]^dag) v in exact FP32, then Omega z1
    int Lb = L / 4, Nb = Lb * Lb * Lb * Lb;
    precond.setup(d_U_lex, kappa, false, 0);
    apply_P_Pdag_f32_k<<<Nb, 256>>>((const float2*)precond.get_P_aos_gpu(), d_v, d_z1, L, Lb, precond.Nc());
    gauge_transform_spinor_soa_k<<<(int)((V + 255) / 256), 256>>>(d_Om, d_z1, d_z1_tf, (int)V);

    // Path 2: U' = Omega U Omega^dag, v' = Omega v, z2 = (P[U'] P[U']^dag) v' in exact FP32
    gauge_transform_U_k<<<(int)((V + 255) / 256), 256>>>((const float2*)d_U_lex, d_Om, d_U_tf, L);
    gauge_transform_spinor_soa_k<<<(int)((V + 255) / 256), 256>>>(d_Om, d_v, d_v_tf, (int)V);
    precond.setup(d_U_tf, kappa, false, 0);
    apply_P_Pdag_f32_k<<<Nb, 256>>>((const float2*)precond.get_P_aos_gpu(), d_v_tf, d_z2, L, Lb, precond.Nc());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float2> h_z1_tf(N12), h_z2(N12);
    CUDA_CHECK(cudaMemcpy(h_z1_tf.data(), d_z1_tf, N12 * sizeof(float2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_z2.data(),    d_z2,    N12 * sizeof(float2), cudaMemcpyDeviceToHost));

    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < N12; ++i) {
        double dr = (double)h_z2[i].x - (double)h_z1_tf[i].x;
        double di = (double)h_z2[i].y - (double)h_z1_tf[i].y;
        diff2 += dr * dr + di * di;
        ref2  += (double)h_z1_tf[i].x * h_z1_tf[i].x + (double)h_z1_tf[i].y * h_z1_tf[i].y;
    }

    // Restore setup on original gauge
    precond.setup(d_U_lex, kappa, false, 0);

    cudaFree(d_Om); cudaFree(d_U_tf); cudaFree(d_v); cudaFree(d_v_tf);
    cudaFree(d_z1); cudaFree(d_z1_tf); cudaFree(d_z2);
    return std::sqrt(diff2 / std::max(ref2, 1e-30));
}

} // namespace gauge_rice
