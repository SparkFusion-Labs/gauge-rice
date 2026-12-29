// exp23_profile_tensor_cores.cpp — [T5] Direct CUDA-event profiling of Gauge-RICE BF16 Tensor-Core GEMMs
// and end-to-end UFormerCuBLAS forward pass across L in {32, 48, 64}.
// Writes results/EXP23_TENSOR_CORE_TFLOPS.json matching paper Fig. 2(a) & Sec. IV.C.

#include "gauge_rice/uformer_cublas.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace gauge_rice;

static void gemm_bf16_nt(
    cublasHandle_t h, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

int main(int argc, char** argv) {
    std::string weights_path = "weights/exp19b_contender16_rope_1500.grice";
    std::string out_json = "results/EXP23_TENSOR_CORE_TFLOPS.json";
    std::vector<int> Ls = {32, 48, 64};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--weights") weights_path = next();
        else if (a == "--out-json") out_json = next();
        else if (a == "--Ls") {
            Ls.clear();
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) Ls.push_back(std::stoi(tok));
        }
    }

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    std::ofstream jf(out_json);
    jf << std::setprecision(7);
    jf << "{\n"
       << "  \"weights\": \"" << weights_path << "\",\n"
       << "  \"gemm_precision\": \"CUDA_R_16BF (BF16 Tensor Cores, CUBLAS_COMPUTE_32F)\",\n"
       << "  \"results\": [\n";

    for (size_t idx = 0; idx < Ls.size(); ++idx) {
        int L = Ls[idx];
        int Lb = L / 4;
        int Nb = Lb * Lb * Lb * Lb;
        size_t V = (size_t)L * L * L * L;

        UFormerCuBLAS uformer(L);
        uformer.load_grice(weights_path);
        const auto m = uformer.metadata();
        const int D = m.d_model;
        const int depth = m.depth;
        const int heads = m.heads;
        const int d_ff = m.d_ff;
        const int df = m.d_fine;
        const int n_learn = m.anchor_ape12 ? (m.M_modes - 2) : m.M_modes;
        const int n_out30 = 4 * n_learn * 30;
        const int chunk = (Nb < 1024) ? Nb : 1024;

        // Exact analytical FLOP count of every BF16 cuBLAS GEMM inside UFormerCuBLAS::forward_from_features
        auto gflops = [](double M, double N, double K) { return 2.0 * M * N * K; };
        double gemm_flops = 0.0;
        gemm_flops += gflops(Nb, D, 252) + gflops(Nb, D, D);                                            // blk_in
        gemm_flops += (double)depth * (4.0 * gflops(Nb, D, D) + gflops(Nb, 3 * D, D) + gflops(Nb, D, D) // conv4d + qkv + proj
                                       + 3.0 * gflops(Nb, d_ff, D));                                    // SwiGLU FFN
        gemm_flops += gflops(Nb, 2 * df, D) + gflops(Nb, n_out30, D);                                   // FiLM + sp_w
        gemm_flops += gflops((double)V, df, 85) + gflops((double)V, n_out30, df);                       // chunked fine MLP + head
        double attn_flops = (double)depth * 4.0 * 4.0 * (double)Nb * (double)Lb * (double)D;            // 4 axial SDPA passes
        double gemm_tflop = gemm_flops * 1e-12;
        double attn_tflop = attn_flops * 1e-12;
        double total_tflop = gemm_tflop + attn_tflop;

        // 1. Profile exact sequence of BF16 cuBLAS GEMMs directly via CUDA events
        size_t max_in = std::max((size_t)Nb * std::max(D, d_ff), (size_t)chunk * 256 * std::max(85, df));
        size_t max_out = std::max((size_t)Nb * std::max(3 * D, std::max(d_ff, n_out30)), (size_t)chunk * 256 * n_out30);
        size_t max_w = (size_t)std::max(3 * D, std::max(d_ff, n_out30)) * std::max(D, d_ff);
        __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
        cudaMalloc(&dA, max_in * sizeof(__nv_bfloat16));
        cudaMalloc(&dB, max_w * sizeof(__nv_bfloat16));
        cudaMalloc(&dC, max_out * sizeof(__nv_bfloat16));
        cudaMemset(dA, 0, max_in * sizeof(__nv_bfloat16));
        cudaMemset(dB, 0, max_w * sizeof(__nv_bfloat16));

        auto run_gemms = [&]() {
            gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, 252);
            gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, D);
            for (int l = 0; l < depth; ++l) {
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, 3 * D, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, d_ff, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, d_ff, D);
                gemm_bf16_nt(cublas, dA, dB, dC, Nb, D, d_ff);
            }
            gemm_bf16_nt(cublas, dA, dB, dC, Nb, 2 * df, D);
            gemm_bf16_nt(cublas, dA, dB, dC, Nb, n_out30, D);
            for (int b0 = 0; b0 < Nb; b0 += chunk) {
                int bc = std::min(chunk, Nb - b0);
                int sites = bc * 256;
                gemm_bf16_nt(cublas, dA, dB, dC, sites, df, 85);
                gemm_bf16_nt(cublas, dA, dB, dC, sites, n_out30, df);
            }
        };

        run_gemms();
        cudaDeviceSynchronize();
        const int n_rep = (L <= 48) ? 5 : 3;
        cudaEventRecord(ev0);
        for (int r = 0; r < n_rep; ++r) run_gemms();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float gemm_ms_tot = 0.0f;
        cudaEventElapsedTime(&gemm_ms_tot, ev0, ev1);
        double gemm_ms = gemm_ms_tot / n_rep;
        cudaFree(dA); cudaFree(dB); cudaFree(dC);

        // 2. Profile full end-to-end UFormerCuBLAS::forward_from_features (FP16 features)
        float* d_s = nullptr;
        __half *d_mr = nullptr, *d_mi = nullptr;
        float2 *d_V = nullptr, *d_P = nullptr;
        cudaMalloc(&d_s, V * 28 * sizeof(float));
        cudaMalloc(&d_mr, (size_t)Nb * 256 * 14 * 9 * sizeof(__half));
        cudaMalloc(&d_mi, (size_t)Nb * 256 * 14 * 9 * sizeof(__half));
        cudaMalloc(&d_V, V * 9 * sizeof(float2));
        cudaMalloc(&d_P, (size_t)Nb * 256 * m.Nc * 6 * sizeof(float2));
        cudaMemset(d_s, 0, V * 28 * sizeof(float));
        cudaMemset(d_mr, 0, (size_t)Nb * 256 * 14 * 9 * sizeof(__half));
        cudaMemset(d_mi, 0, (size_t)Nb * 256 * 14 * 9 * sizeof(__half));
        cudaMemset(d_V, 0, V * 9 * sizeof(float2));

        uformer.forward_from_features(d_s, d_mr, d_mi, d_V, d_P, 0, 0.1601f, true);
        cudaDeviceSynchronize();
        cudaEventRecord(ev0);
        for (int r = 0; r < n_rep; ++r) {
            uformer.forward_from_features(d_s, d_mr, d_mi, d_V, d_P, 0, 0.1601f, true);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float fwd_ms_tot = 0.0f;
        cudaEventElapsedTime(&fwd_ms_tot, ev0, ev1);
        double fwd_ms = fwd_ms_tot / n_rep;

        cudaFree(d_s); cudaFree(d_mr); cudaFree(d_mi); cudaFree(d_V); cudaFree(d_P);

        double gemm_tflops = gemm_tflop / (gemm_ms * 1e-3);
        double e2e_tflops = total_tflop / (fwd_ms * 1e-3);
        double frac = gemm_ms / fwd_ms;
        printf("[EXP23] L=%2d^4 | GEMMs=%.3f TFLOP in %6.2f ms (%.2f TFLOP/s) | fwd=%7.2f ms | frac=%.1f%%\n",
               L, gemm_tflop, gemm_ms, gemm_tflops, fwd_ms, 100.0 * frac);

        jf << "    {\"L\": " << L << ", \"Lb\": " << Lb << ", \"Nb\": " << Nb << ", \"V\": " << V
           << ", \"d_model\": " << D << ", \"depth\": " << depth << ", \"heads\": " << heads
           << ", \"d_ff\": " << d_ff << ", \"d_fine\": " << df << ", \"n_out30\": " << n_out30
           << ", \"gemm_tflop\": " << gemm_tflop << ", \"attn_tflop\": " << attn_tflop
           << ", \"total_nn_tflop\": " << total_tflop << ", \"gemm_ms\": " << gemm_ms
           << ", \"gemm_bf16_tflops\": " << gemm_tflops << ", \"uformer_fwd_ms\": " << fwd_ms
           << ", \"uformer_e2e_tflops\": " << e2e_tflops << ", \"gemm_time_frac\": " << frac << "}"
           << (idx + 1 < Ls.size() ? "," : "") << "\n";
    }

    jf << "  ]\n}\n";
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cublasDestroy(cublas);
    printf("[EXP23] Saved %s\n", out_json.c_str());
    return 0;
}
