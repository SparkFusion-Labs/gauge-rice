// exp19_eval_32x4.cpp — Fast Pure-C++ Gauge-RICE v3.3 Multi-Config Evaluator (Apples-to-Apples EXP08 vs EXP16)
#include "gauge_rice/preconditioner.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace gauge_rice;

static double get_mem_available_gb() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    long kb = 0;
    while (f >> k) {
        if (k == "MemAvailable:") { f >> kb; return (double)kb / (1024.0 * 1024.0); }
        std::string rest; std::getline(f, rest);
    }
    return 0.0;
}

static void fill_random_soa_f32(std::vector<float2>& v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double n2 = 0.0;
    for (auto& x : v) {
        float r = nd(rng), im = nd(rng);
        x = make_float2(r, im);
        n2 += (double)r * r + (double)im * im;
    }
    float inv = (float)(1.0 / std::sqrt(n2));
    for (auto& x : v) { x.x *= inv; x.y *= inv; }
}

int main(int argc, char** argv) {
    std::string cfg_list = "";
    std::string weights_path = "";
    std::string tag = "MODEL";
    std::string out_json = "";
    int n_cfgs = 16;
    int link_prec = 1, spinor_prec = 0, p_prec = 2;
    double tol = 1e-6;
    int max_iter = 250;
    bool check_equiv = false;
    std::vector<double> kappas = {0.1595, 0.1601, 0.1602};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--cfg-list") cfg_list = next();
        else if (a == "--weights") weights_path = next();
        else if (a == "--tag") tag = next();
        else if (a == "--out-json") out_json = next();
        else if (a == "--n-cfgs") n_cfgs = std::stoi(next());
        else if (a == "--link-prec") link_prec = std::stoi(next());
        else if (a == "--spinor-prec") spinor_prec = std::stoi(next());
        else if (a == "--P-prec") p_prec = std::stoi(next());
        else if (a == "--tol") tol = std::stod(next());
        else if (a == "--max-iter") max_iter = std::stoi(next());
        else if (a == "--check-equiv") check_equiv = true;
        else if (a == "--kappas") {
            kappas.clear();
            std::string ks = next();
            size_t pos = 0;
            while (pos < ks.size()) {
                size_t c = ks.find(',', pos);
                if (c == std::string::npos) c = ks.size();
                kappas.push_back(std::stod(ks.substr(pos, c - pos)));
                pos = c + 1;
            }
        }
    }
    if (weights_path.empty()) {
        fprintf(stderr, "Usage: %s --weights <f.grice> [--tag NAME] [--n-cfgs 16] [--kappas 0.1595,0.1601,0.1602]\n", argv[0]);
        return 1;
    }

    std::vector<std::string> all_cfgs;
    {
        std::ifstream f(cfg_list);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty()) all_cfgs.push_back(line);
        }
    }
    if (all_cfgs.empty()) { fprintf(stderr, "No configs in %s\n", cfg_list.c_str()); return 1; }
    std::vector<std::string> cfgs;
    int take = std::min((int)all_cfgs.size(), n_cfgs);
    for (int i = 0; i < take; ++i) {
        int idx = (take == (int)all_cfgs.size()) ? i : (int)((size_t)i * (all_cfgs.size() - 1) / std::max(1, take - 1));
        cfgs.push_back(all_cfgs[idx]);
    }

    const int L = 32;
    const size_t V = (size_t)L * L * L * L;
    float2 *d_U = nullptr, *d_b = nullptr, *d_x = nullptr;
    cudaMalloc(&d_U, 4 * V * 9 * sizeof(float2));
    cudaMalloc(&d_b, 12 * V * sizeof(float2));
    cudaMalloc(&d_x, 12 * V * sizeof(float2));

    PrecondConfig pcfg;
    pcfg.L = L; pcfg.weights_path = weights_path;
    pcfg.nu_post = 6; pcfg.coarse_iters = 24; pcfg.smoother_mode = 2; pcfg.omega_sor = 1.0f;
    pcfg.use_v3_quda_opt = true;
    pcfg.link_prec = link_prec; pcfg.spinor_prec = spinor_prec; pcfg.P_prec = p_prec;
    auto gr = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, pcfg);
    auto meta = gr->metadata();

    // Warmup on cfg 0
    load_quda_bin_to_lex_gpu(cfgs[0], L, d_U, false);
    std::vector<float2> hb(12 * V);
    fill_random_soa_f32(hb, 19000);
    cudaMemcpy(d_b, hb.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);
    gr->setup(d_U, 0.1595f, false, 0);
    gr->solve_direct(d_x, d_b, 0.1595f, false, tol, max_iter, 0);

    double eps_equiv = -1.0;
    if (check_equiv) {
        eps_equiv = measure_local_su3_equivariance(*gr, d_U, 0.1595f, 2026);
    }

    struct KStat {
        std::vector<double> iters, setup_ms, solve_ms, res;
        int n_pass = 0;
    };
    std::vector<KStat> stats(kappas.size());

    for (int ci = 0; ci < (int)cfgs.size(); ++ci) {
        load_quda_bin_to_lex_gpu(cfgs[ci], L, d_U, false);
        fill_random_soa_f32(hb, 19001 + ci);
        cudaMemcpy(d_b, hb.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);
        for (size_t ki = 0; ki < kappas.size(); ++ki) {
            double k = kappas[ki];
            double sm = gr->setup(d_U, (float)k, false, 0);
            auto sr = gr->solve_direct(d_x, d_b, (float)k, false, tol, max_iter, 0);
            auto& st = stats[ki];
            st.iters.push_back((double)sr.iters);
            st.setup_ms.push_back(sm);
            st.solve_ms.push_back(sr.solve_ms);
            st.res.push_back(sr.true_res);
            if (sr.converged && sr.true_res <= tol * 1.05) st.n_pass++;
        }
    }

    auto mean = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / std::max<size_t>(1, v.size());
    };
    auto stdev = [&](const std::vector<double>& v) {
        double m = mean(v), s = 0.0;
        for (double x : v) s += (x - m) * (x - m);
        return std::sqrt(s / std::max<size_t>(1, v.size()));
    };

    double mem_av = get_mem_available_gb();
    printf("\n=== [EXP19-EVAL] %s | rope=%d | prec=(U:%d,S:%d,P:%d) | %d cfgs | equiv=%.2e | MemAvail=%.1f GiB ===\n",
           tag.c_str(), meta.rope_mode, link_prec, spinor_prec, p_prec, (int)cfgs.size(), eps_equiv, mem_av);
    for (size_t ki = 0; ki < kappas.size(); ++ki) {
        const auto& st = stats[ki];
        double itm = mean(st.iters), its = stdev(st.iters);
        double sm = mean(st.setup_ms), slv = mean(st.solve_ms);
        double rmax = *std::max_element(st.res.begin(), st.res.end());
        printf("  k=%.4f | it=%5.2f +- %4.2f | setup=%5.1f ms | solve=%6.1f ms | 1-RHS=%6.2f s | 12-RHS=%6.2f s | max_res=%.2e | pass=%d/%d\n",
               kappas[ki], itm, its, sm, slv, (sm + slv) * 1e-3, (sm + 12.0 * slv) * 1e-3, rmax, st.n_pass, (int)cfgs.size());
    }

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << "{\n  \"tag\": \"" << tag << "\",\n  \"weights\": \"" << weights_path << "\",\n"
           << "  \"rope_mode\": " << meta.rope_mode << ",\n  \"n_params\": " << meta.n_params << ",\n"
           << "  \"n_cfgs\": " << cfgs.size() << ",\n  \"link_prec\": " << link_prec << ",\n"
           << "  \"spinor_prec\": " << spinor_prec << ",\n  \"P_prec\": " << p_prec << ",\n"
           << "  \"eps_equiv_bf16\": " << eps_equiv << ",\n  \"mem_avail_gb\": " << mem_av << ",\n  \"kappas\": {\n";
        for (size_t ki = 0; ki < kappas.size(); ++ki) {
            const auto& st = stats[ki];
            double itm = mean(st.iters), its = stdev(st.iters);
            double sm = mean(st.setup_ms), slv = mean(st.solve_ms);
            double rmax = *std::max_element(st.res.begin(), st.res.end());
            char kbuf[32]; snprintf(kbuf, sizeof(kbuf), "%.4f", kappas[ki]);
            jf << "    \"" << kbuf << "\": {\"iters_mean\": " << itm << ", \"iters_std\": " << its
               << ", \"setup_ms\": " << sm << ", \"solve_ms\": " << slv
               << ", \"wall_1rhs_s\": " << (sm + slv) * 1e-3
               << ", \"wall_12rhs_s\": " << (sm + 12.0 * slv) * 1e-3
               << ", \"max_res\": " << rmax << ", \"n_pass\": " << st.n_pass << ", \"n_total\": " << cfgs.size()
               << "}" << (ki + 1 < kappas.size() ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
    }

    cudaFree(d_U); cudaFree(d_b); cudaFree(d_x);
    return 0;
}
