// gauge_rice_cli.cpp — Pure C++/CUDA Gauge-RICE Verification, Benchmark & Hot-Swap Suite
// Zero Python! Links only libgauge_rice.so, libcudart, libcublas.

#include "gauge_rice/preconditioner.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace gauge_rice;

static void print_usage(const char* prog) {
    printf(
        "Usage: %s [options]\n"
        "  --gauge <path.bin>          32^4 QUDA QDP-EO FP64 gauge configuration\n"
        "  --precond <mode>            none | classical | gauge-rice  (purely optional, never conditional on kappa)\n"
        "  --precond-weights <f.grice> Swappable .grice weights file (for --precond gauge-rice)\n"
        "  --swap-weights <f1,f2,...>  Comma-separated list of .grice models to hot-swap at runtime\n"
        "  --kappa <float>             Hopping parameter (default: 0.1601)\n"
        "  --tol <float>               Target relative residual (default: 1e-6)\n"
        "  --max-iter <int>            Max outer P-BiCGstab iterations (default: 200)\n"
        "  --nu-post <int>             RB-SOR post-smoothing sweeps (default: 6)\n"
        "  --coarse-iters <int>        Coarse 8^4 BiCGstab iters (default: 24)\n"
        "  --check-equiv               Run formal local SU(3) equivariance Gate #2 audit\n"
        "  --out-json <path.json>      Optional JSON receipt output for [T1] audit\n"
        "  --dump-P <path.bin>         Dump computed P_aos (Nb,256,Nc,6) float2 for PyTorch parity check\n"
        "  --L <int>                   Lattice size (default: 32)\n",
        prog
    );
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t pos = s.find(',', start);
        if (pos == std::string::npos) pos = s.size();
        if (pos > start) out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    std::string gauge_path = "";
    std::string precond_str = "gauge-rice";
    std::string weights_path = "weights/exp19b_contender16_rope_1500.grice";
    std::string swap_list_str = "";
    std::string dump_P_path = "";
    std::string out_json_path = "";
    float kappa = 0.1601f;
    double tol = 1e-6;
    int max_iter = 200;
    int nu_post = 6;
    int coarse_iters = 24;
    int L = 32;
    bool check_equiv = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "--gauge") gauge_path = next();
        else if (a == "--precond") precond_str = next();
        else if (a == "--precond-weights" || a == "--weights") weights_path = next();
        else if (a == "--swap-weights") swap_list_str = next();
        else if (a == "--kappa") kappa = std::stof(next());
        else if (a == "--tol") tol = std::stod(next());
        else if (a == "--max-iter") max_iter = std::stoi(next());
        else if (a == "--nu-post") nu_post = std::stoi(next());
        else if (a == "--coarse-iters") coarse_iters = std::stoi(next());
        else if (a == "--L") L = std::stoi(next());
        else if (a == "--check-equiv") check_equiv = true;
        else if (a == "--out-json") out_json_path = next();
        else if (a == "--dump-P") dump_P_path = next();
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (gauge_path.empty()) {
        fprintf(stderr, "ERROR: --gauge <path.bin> is required.\n");
        print_usage(argv[0]);
        return 2;
    }

    size_t V = (size_t)L * L * L * L;
    size_t N12 = 12 * V;

    float2 *d_U_lex = nullptr, *d_b = nullptr, *d_x = nullptr;
    cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
    cudaMalloc(&d_b, N12 * sizeof(float2));
    cudaMalloc(&d_x, N12 * sizeof(float2));

    printf("[gauge_rice_cli] Loading %d^4 gauge config: %s\n", L, gauge_path.c_str());
    load_quda_bin_to_lex_gpu(gauge_path, L, d_U_lex, false);

    // Deterministic Gaussian RHS spinor
    std::mt19937_64 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float2> h_b(N12);
    for (size_t i = 0; i < N12; ++i) h_b[i] = make_float2(nd(rng), nd(rng));
    cudaMemcpy(d_b, h_b.data(), N12 * sizeof(float2), cudaMemcpyHostToDevice);

    PrecondMode mode = parse_precond_mode(precond_str);
    PrecondConfig cfg;
    cfg.L = L;
    cfg.weights_path = weights_path;
    cfg.nu_post = nu_post;
    cfg.coarse_iters = coarse_iters;
    cfg.smoother_mode = 2; // Red-Black FP16 SOR
    cfg.omega_sor = 1.0f;

    auto precond = create_preconditioner(mode, cfg);
    printf("[gauge_rice_cli] Created preconditioner: %s\n", precond->name().c_str());

    if (mode == PrecondMode::NONE) {
        printf("[gauge_rice_cli] Mode is NONE (bypass). Nothing to run in standalone MG CLI.\n");
        cudaFree(d_U_lex); cudaFree(d_b); cudaFree(d_x);
        return 0;
    }

    bool all_ok = true;
    auto run_eval = [&](const std::string& tag) {
        // Warmup setup + timed setup
        precond->setup(d_U_lex, kappa, false, 0);
        double setup_ms = precond->setup(d_U_lex, kappa, false, 0);
        auto res = precond->solve_direct(d_x, d_b, kappa, false, tol, max_iter, 0);
        double eq = -1.0;
        if (check_equiv) {
            eq = measure_local_su3_equivariance(*precond, d_U_lex, kappa, 777);
        }
        bool equiv_ok = (!check_equiv) || (eq < 1e-2);
        if (!res.converged || !equiv_ok) all_ok = false;
        auto m = precond->metadata();
        printf(
            "[RESULT] %-30s | params=%10llu | Nc=%2d | kappa=%.4f | setup=%6.1f ms | solve=%7.1f ms (%3d it) | 1-RHS=%7.1f ms | true_res=%.2e (%s)%s\n",
            tag.c_str(), (unsigned long long)m.n_params, m.Nc, kappa,
            setup_ms, res.solve_ms, res.iters, setup_ms + res.solve_ms,
            res.true_res, res.converged ? "PASS" : "FAIL",
            check_equiv ? (std::string(" | equiv=") + [&]{ char b[32]; snprintf(b, sizeof(b), "%.2e", eq); return std::string(b); }()).c_str() : ""
        );
        if (!out_json_path.empty()) {
            std::ofstream jf(out_json_path);
            jf << "{\n"
               << "  \"test\": \"T1_CPP_BF16_EQUIV\",\n"
               << "  \"model\": \"" << m.name << "\",\n"
               << "  \"L\": " << L << ",\n"
               << "  \"kappa\": " << kappa << ",\n"
               << "  \"setup_ms\": " << setup_ms << ",\n"
               << "  \"solve_ms\": " << res.solve_ms << ",\n"
               << "  \"iters\": " << res.iters << ",\n"
               << "  \"true_res\": " << res.true_res << ",\n"
               << "  \"converged\": " << (res.converged ? "true" : "false") << ",\n"
               << "  \"eps_equiv_bf16\": " << eq << ",\n"
               << "  \"pass\": " << ((res.converged && equiv_ok) ? "true" : "false") << "\n"
               << "}\n";
            printf("[gauge_rice_cli] Wrote JSON receipt: %s\n", out_json_path.c_str());
        }
    };

    run_eval(precond->metadata().name);

    if (!dump_P_path.empty()) {
        size_t Nb = (size_t)(L/4)*(L/4)*(L/4)*(L/4);
        size_t n_c64 = Nb * 256 * precond->Nc() * 6;
        std::vector<float2> h_P(n_c64);
        cudaMemcpy(h_P.data(), precond->get_P_aos_gpu(), n_c64 * sizeof(float2), cudaMemcpyDeviceToHost);
        std::ofstream out(dump_P_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(h_P.data()), (std::streamsize)(n_c64 * sizeof(float2)));
        printf("[gauge_rice_cli] Dumped P_aos (%zu complex64) to %s\n", n_c64, dump_P_path.c_str());
    }

    // Live runtime hot-swap demo across multiple .grice models in ONE process!
    if (!swap_list_str.empty() && mode == PrecondMode::GAUGE_RICE_NEURAL) {
        auto files = split_csv(swap_list_str);
        printf("\n=== Live Runtime Weight Hot-Swap Test (%zu models in one C++ instance!) ===\n", files.size());
        for (const auto& f : files) {
            auto t0 = std::chrono::steady_clock::now();
            precond->reload_weights(f);
            double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            printf("[HOT-SWAP] Loaded %s in %.1f ms -> %s\n", f.c_str(), load_ms, precond->name().c_str());
            run_eval(precond->metadata().name);
        }
    }

    cudaFree(d_U_lex); cudaFree(d_b); cudaFree(d_x);
    return all_ok ? 0 : 1;
}
