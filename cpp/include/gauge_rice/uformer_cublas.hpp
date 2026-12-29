#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

#include "gauge_rice/grice_format.hpp"
#include "gauge_rice/preconditioner.hpp"

namespace gauge_rice {

struct TransformerLayerWeights {
    __nv_bfloat16* conv_self_w = nullptr; // (D, D)
    float*         conv_self_b = nullptr; // (D)
    __nv_bfloat16* conv_pos_w  = nullptr; // (D, D)
    __nv_bfloat16* conv_neg_w  = nullptr; // (D, D)
    __nv_bfloat16* conv_out_w  = nullptr; // (D, D)
    float*         conv_out_b  = nullptr; // (D)
    __nv_bfloat16* qkv_w       = nullptr; // (3D, D)
    __nv_bfloat16* proj_w      = nullptr; // (D, D)
    __nv_bfloat16* ff1_w       = nullptr; // (d_ff, D)
    __nv_bfloat16* ff2_w       = nullptr; // (d_ff, D)
    __nv_bfloat16* ff_out_w    = nullptr; // (D, d_ff)
};

// Pure C++/CUDA/cuBLAS runtime for GaugeRICEUFormerNet (zero Python, zero LibTorch!)
class UFormerCuBLAS {
public:
    UFormerCuBLAS(int L);
    ~UFormerCuBLAS();

    UFormerCuBLAS(const UFormerCuBLAS&) = delete;
    UFormerCuBLAS& operator=(const UFormerCuBLAS&) = delete;

    // Load (or hot-swap) any .grice v1 checkpoint file on GPU; validates magic + FNV-1a64 checksum!
    void load_grice(const std::string& path);

    const ModelMetadata& metadata() const { return meta_; }
    int L() const { return L_; }
    int Nc() const { return meta_.Nc; }
    int K_ch() const { return meta_.Nc / 2; }
    int n_ape() const { return meta_.n_ape; }
    float ape_alpha() const { return meta_.ape_alpha; }

    // Run full BF16 Tensor-Core inference from extracted v3 features -> orthonormal P_aos (Nb, 256, Nc, 6) float2
    // If m_is_f16 == true, d_M_r and d_M_i are __half arrays (saves 8.5 GiB on 64^4 & faster setup bandwidth!).
    void forward_from_features(
        const float*  d_s_grid,   // (V, 28) FP32 lex
        const void*   d_M_r,      // (Nb, 256, 14, 9) FP32 or FP16
        const void*   d_M_i,      // (Nb, 256, 14, 9) FP32 or FP16
        const float2* d_V_tree,   // (V, 9) float2 lex
        float2*       d_P_aos,    // (Nb, 256, Nc, 6) float2 output
        cudaStream_t  stream = 0,
        float         kappa = 0.1595f,
        bool          m_is_f16 = false
    );

    void release_workspace() { free_workspace(); }
    void ensure_workspace() { if (!d_s_blk_) alloc_workspace(); }

private:
    void free_weights();
    void free_workspace();
    void alloc_workspace();

    int L_ = 32;
    int Lb_ = 8;
    int Nb_ = 4096;
    int V_ = 1048576;

    cublasHandle_t cublas_ = nullptr;
    ModelMetadata  meta_;
    int n_learn_modes_ = 2;
    int n_out_mats_ = 8;

    // Contiguous single GPU allocation holding all loaded model weights
    void* d_weight_slab_ = nullptr;

    // Static tables (FP32)
    float* d_spatial_15_ = nullptr; // (256, 15)
    float* d_dipoles_4_  = nullptr; // (4, 256)
    float* d_base_r_tbl_ = nullptr; // (n_out_mats, 256)

    // Encoder weights
    __nv_bfloat16* d_blk_in0_w_ = nullptr; // (D, 252)
    float*         d_blk_in0_b_ = nullptr; // (D)
    __nv_bfloat16* d_blk_in2_w_ = nullptr; // (D, D)
    float*         d_blk_in2_b_ = nullptr; // (D)

    // Transformer stack weights
    std::vector<TransformerLayerWeights> layers_;

    // Decoder weights
    __nv_bfloat16* d_blk_to_fine_w_   = nullptr; // (2*d_fine, D)
    float*         d_blk_to_fine_b_   = nullptr; // (2*d_fine)
    __nv_bfloat16* d_fine_mlp_w_      = nullptr; // (d_fine, 85)
    float*         d_fine_mlp_b_      = nullptr; // (d_fine)
    __nv_bfloat16* d_fine_head_w_     = nullptr; // (n_out*30, d_fine)
    float*         d_fine_head_b_     = nullptr; // (n_out*30)
    __nv_bfloat16* d_blk_spatial_w_   = nullptr; // (n_out*30, D)
    float*         d_blk_spatial_b_   = nullptr; // (n_out*30)

    // Reusable GPU scratch workspace
    __nv_bfloat16* d_s_blk_     = nullptr; // (Nb, 256, 28)
    __nv_bfloat16* d_m_inv_     = nullptr; // (Nb, 256, 42)
    float2*        d_V_blk_     = nullptr; // (Nb, 256, 9)
    __nv_bfloat16* d_blk_feat_  = nullptr; // (Nb, 252)
    __nv_bfloat16* d_h_grid_    = nullptr; // (Nb, D)
    __nv_bfloat16* d_h_norm_    = nullptr; // (Nb, D)
    __nv_bfloat16* d_p_avg_     = nullptr; // (Nb, D)
    __nv_bfloat16* d_m_avg_     = nullptr; // (Nb, D)
    __nv_bfloat16* d_tmp_d_     = nullptr; // (Nb, D)
    __nv_bfloat16* d_qkv_       = nullptr; // (Nb, 3*D)
    float*         d_ax_f32_    = nullptr; // (Nb, D)
    __nv_bfloat16* d_ff1_       = nullptr; // (Nb, d_ff)
    __nv_bfloat16* d_ff2_       = nullptr; // (Nb, d_ff)
    __nv_bfloat16* d_film_      = nullptr; // (Nb, 2*d_fine)
    __nv_bfloat16* d_sp_w_      = nullptr; // (Nb, n_out*30)
    __nv_bfloat16* d_sp_mod_    = nullptr; // (Nb, 256, n_out*2)

    // Fine chunk buffers (chunk_blocks = 1024)
    int chunk_blocks_ = 1024;
    __nv_bfloat16* d_fin_chunk_ = nullptr; // (chunk*256, 85)
    __nv_bfloat16* d_hf_chunk_  = nullptr; // (chunk*256, d_fine)
    __nv_bfloat16* d_cw_chunk_  = nullptr; // (chunk*256, n_out*30)
    float2*        d_Phi_k_     = nullptr; // (Nb, 256, 2, 3*n_learn, 6)
};

} // namespace gauge_rice
