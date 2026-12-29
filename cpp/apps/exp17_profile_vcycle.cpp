// exp17_profile_vcycle.cpp — EXP17 v3.3b L2-Tiled EO + FP16-Spinor x (FP16/FP8/NVFP4 U & P) Sweep
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <string>
#include <vector>

#include "gauge_rice/preconditioner.hpp"

using namespace gauge_rice;

int main(int argc, char** argv) {
    std::string cfg_path = "";
    std::string w_path   = "weights/exp19b_contender16_rope_1500.grice";
    int L = 32;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--conf" && i + 1 < argc) cfg_path = argv[++i];
        else if (a == "--weights" && i + 1 < argc) w_path = argv[++i];
        else if (a == "--L" && i + 1 < argc) L = std::stoi(argv[++i]);
    }
    if (cfg_path.empty()) {
        fprintf(stderr, "Usage: %s --conf <gauge.bin> [--weights <model.grice>] [--L 32]\n", argv[0]);
        return 2;
    }
    const size_t V = (size_t)L * L * L * L;
    const size_t N12 = 12 * V;

    float2 *d_U_lex = nullptr, *d_b = nullptr, *d_x = nullptr;
    cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
    cudaMalloc(&d_b, N12 * sizeof(float2));
    cudaMalloc(&d_x, N12 * sizeof(float2));
    load_quda_bin_to_lex_gpu(cfg_path, L, d_U_lex, false);

    std::vector<float2> hb(N12);
    std::mt19937_64 rng(17001);
    std::normal_distribution<float> nd(0.f, 1.f);
    double n2 = 0.0;
    for (auto &v : hb) { v = make_float2(nd(rng), nd(rng)); n2 += (double)v.x * v.x + (double)v.y * v.y; }
    float inv = (float)(1.0 / std::sqrt(n2));
    for (auto &v : hb) { v.x *= inv; v.y *= inv; }
    cudaMemcpy(d_b, hb.data(), N12 * sizeof(float2), cudaMemcpyHostToDevice);

    printf("\n==========================================================================================\n");
    printf("  EXP17 v3.3b: L2-TILED EO + FP16/FP8/NVFP4 LINKS & PROLONGATOR WITH FP16 SPINORS (32^4)\n");
    printf("==========================================================================================\n");

    struct Mode { const char* name; bool v3; int lp; int sp; int pp; int nu; int cit; };
    std::vector<Mode> modes = {
        {"v2_BASE (FP16-LEX)",             false, 0, 0, 0, 6, 24},
        {"v33b_FP16_ALL",                  true,  0, 0, 0, 6, 24},
        {"v33b_FP8U_FP16S_FP8P",           true,  1, 0, 1, 6, 24},
        {"v33b_FP8U_FP16S_NVFP4P",         true,  1, 0, 2, 6, 24},
        {"v33b_NVFP4U_FP16S_FP8P",         true,  2, 0, 1, 6, 24},
        {"v33b_NVFP4U_FP16S_NVFP4P",       true,  2, 0, 2, 6, 24},
        {"v33b_NVFP4U_INT8Q_NVFP4P",       true,  2, 1, 2, 6, 24},
    };

    printf("\n--- CUDA-EVENT V-CYCLE PROFILE (kappa = 0.1601) ---\n");
    for (int i = 1; i < (int)modes.size(); ++i) {
        const auto& m = modes[i];
        PrecondConfig cfg;
        cfg.L = L; cfg.weights_path = w_path;
        cfg.nu_post = m.nu; cfg.coarse_iters = m.cit; cfg.omega_sor = 1.0f;
        cfg.use_v3_quda_opt = m.v3; cfg.link_prec = m.lp; cfg.spinor_prec = m.sp; cfg.P_prec = m.pp;
        auto pre = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);
        pre->setup(d_U_lex, 0.1601f, false, 0);
        pre->profile_vcycle(d_b, d_x, 0.1601f, false, 20);
    }

    for (double kappa : {0.1601, 0.1602}) {
        printf("\n--- END-TO-END EXACT SOLVE @ kappa = %.4f (cfg_004450.bin, tol=1e-6) ---\n", kappa);
        printf("  Variant                        | Setup(ms) |  It | ms/it  | Solve(ms) | 12-RHS(s) | TrueRes\n");
        printf("  -------------------------------+-----------+-----+--------+-----------+-----------+---------\n");
        for (const auto& m : modes) {
            PrecondConfig cfg;
            cfg.L = L; cfg.weights_path = w_path;
            cfg.nu_post = m.nu; cfg.coarse_iters = m.cit; cfg.omega_sor = 1.0f;
            cfg.use_v3_quda_opt = m.v3; cfg.link_prec = m.lp; cfg.spinor_prec = m.sp; cfg.P_prec = m.pp;
            auto pre = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);
            double sm = pre->setup(d_U_lex, (float)kappa, false, 0);
            auto sr = pre->solve_direct(d_x, d_b, (float)kappa, false, 1e-6, 150, 0);
            printf("  %-30s | %9.1f | %3d | %6.2f | %9.1f | %9.2f | %.2e\n",
                   m.name, sm, sr.iters, sr.solve_ms / std::max(1, sr.iters),
                   sr.solve_ms, (sm + 12.0 * sr.solve_ms) * 1e-3, sr.true_res);
            fflush(stdout);
        }
    }

    cudaFree(d_U_lex); cudaFree(d_b); cudaFree(d_x);
    return 0;
}
