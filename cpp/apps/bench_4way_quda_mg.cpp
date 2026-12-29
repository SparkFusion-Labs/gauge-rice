// bench_4way_quda_mg.cpp — Head-to-Head Pure C++ Benchmark on Real 32^4 Dynamical QCD:
//   1. Production QUDA EO-CG (FP32/FP16 12-recon, HMC M_ee^dag M_ee)
//   2. Production QUDA EO-BiCGstab (FP32/FP16 12-recon, Direct M_ee)
//   3. Production QUDA Adaptive Multigrid (QUDA_MULTIGRID=ON, 2-level 4^4, nvec=24, GCR+MG):
//        Separately measures MG SETUP time vs SOLVE time (1-RHS & 12-RHS)!
//   4. Pure C++/CUDA Classical Polar-APE6 Tree MG (0 params, Nc=12, RB-SOR6)
//   5. Pure C++/CUDA/cuBLAS Gauge-RICE Neural MG (EXP08 19.55M .grice, Nc=12, RB-SOR6)
//
// Linked directly against quda-spark/build/lib/libquda.so (QUDA_MULTIGRID=ON) + libgauge_rice.so!

#include <quda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "gauge_rice/preconditioner.hpp"

using namespace gauge_rice;

static bool load_raw_gauge(const std::string &path, std::vector<double> &buf, size_t expected_bytes) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); return false; }
    size_t nr = fread(buf.data(), 1, expected_bytes, f);
    fclose(f);
    return nr == expected_bytes;
}

static void fill_random_spinor_f64(std::vector<double> &v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    double n2 = 0.0;
    for (size_t i = 0; i < v.size(); ++i) { v[i] = dist(rng); n2 += v[i] * v[i]; }
    double inv = 1.0 / std::sqrt(n2);
    for (size_t i = 0; i < v.size(); ++i) v[i] *= inv;
}

int main(int argc, char **argv) {
    std::string cfg_path = "";
    std::string cfg_list = "";
    std::string weights_path = "weights/exp19b_contender16_rope_1500.grice";
    std::string out_json = "results/results_4way_quda_mg.json";
    int n_cfgs = 4;
    double tol = 1e-6;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--conf") cfg_path = next();
        else if (a == "--cfg-list") cfg_list = next();
        else if (a == "--weights") weights_path = next();
        else if (a == "--n-cfgs") n_cfgs = std::stoi(next());
        else if (a == "--tol") tol = std::stod(next());
        else if (a == "--out-json") out_json = next();
    }

    // Load held-out unseen configs from --cfg-list or single --conf
    std::vector<std::string> cfg_paths;
    if (!cfg_list.empty()) {
        std::ifstream fin(cfg_list);
        std::string line;
        while (std::getline(fin, line) && (int)cfg_paths.size() < n_cfgs) {
            if (!line.empty()) cfg_paths.push_back(line);
        }
    }
    if (cfg_paths.empty() && !cfg_path.empty()) cfg_paths.push_back(cfg_path);
    if (cfg_paths.empty()) {
        fprintf(stderr, "Usage: %s (--conf <32x4.bin> | --cfg-list <list.txt>) [--weights <f.grice>] [--out-json <out.json>]\n", argv[0]);
        return 2;
    }

    std::vector<double> kappas = {0.1560, 0.1580, 0.1595, 0.1601, 0.1602};

    int grid[4] = {1, 1, 1, 1};
    initCommsGridQuda(4, grid, nullptr, nullptr);
    initQuda(0);
    setVerbosityQuda(QUDA_SILENT, "", stdout);

    const int L = 32;
    const size_t V = (size_t)L * L * L * L;
    const size_t gauge_doubles = 4 * V * 18;
    const size_t spinor_doubles = V * 24;

    QudaGaugeParam gp = newQudaGaugeParam();
    for (int d = 0; d < 4; ++d) gp.X[d] = L;
    gp.anisotropy = 1.0;
    gp.type = QUDA_WILSON_LINKS;
    gp.gauge_order = QUDA_QDP_GAUGE_ORDER;
    gp.t_boundary = QUDA_PERIODIC_T;
    gp.cpu_prec = QUDA_DOUBLE_PRECISION;
    gp.cuda_prec = QUDA_SINGLE_PRECISION;
    gp.reconstruct = QUDA_RECONSTRUCT_12;
    gp.cuda_prec_sloppy = QUDA_HALF_PRECISION;
    gp.reconstruct_sloppy = QUDA_RECONSTRUCT_12;
    gp.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
    gp.reconstruct_precondition = QUDA_RECONSTRUCT_12;
    gp.cuda_prec_refinement_sloppy = QUDA_HALF_PRECISION;
    gp.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_12;
    gp.gauge_fix = QUDA_GAUGE_FIXED_NO;
    gp.ga_pad = 0;

    std::vector<double> gauge_buf(gauge_doubles);
    void *gauge_ptrs[4];
    for (int d = 0; d < 4; ++d) gauge_ptrs[d] = gauge_buf.data() + (size_t)d * V * 18;
    std::vector<double> h_src(spinor_doubles), h_sol(spinor_doubles);

    // Prepare pure C++ Gauge-RICE Neural & Classical preconditioners
    PrecondConfig gr_cfg;
    gr_cfg.L = L; gr_cfg.weights_path = weights_path;
    gr_cfg.nu_post = 6; gr_cfg.coarse_iters = 24; gr_cfg.smoother_mode = 2; gr_cfg.omega_sor = 1.0f;
    auto gr_neural = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, gr_cfg);
    auto gr_class  = create_preconditioner(PrecondMode::CLASSICAL_APE6, gr_cfg);

    float2 *d_U_lex = nullptr, *d_b_soa = nullptr, *d_x_soa = nullptr;
    double2 *d_U_eo = nullptr;
    cudaMalloc(&d_U_eo,  4 * V * 9 * sizeof(double2));
    cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
    cudaMalloc(&d_b_soa, 12 * V * sizeof(float2));
    cudaMalloc(&d_x_soa, 12 * V * sizeof(float2));

    auto make_ip = [&](QudaInverterType inv_type, QudaSolveType solve_type, double kappa) {
        QudaInvertParam ip = newQudaInvertParam();
        ip.dslash_type = QUDA_WILSON_DSLASH;
        ip.inv_type = inv_type;
        ip.solve_type = solve_type;
        ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
        ip.solution_type = QUDA_MAT_SOLUTION;
        ip.mass_normalization = QUDA_KAPPA_NORMALIZATION;
        ip.solver_normalization = QUDA_DEFAULT_NORMALIZATION;
        ip.dagger = QUDA_DAG_NO;
        ip.kappa = kappa;
        ip.mass = 0.5 / kappa - 4.0;
        ip.cpu_prec = QUDA_DOUBLE_PRECISION;
        ip.cuda_prec = QUDA_SINGLE_PRECISION;
        ip.cuda_prec_sloppy = QUDA_HALF_PRECISION;
        ip.cuda_prec_precondition = QUDA_HALF_PRECISION;
        ip.cuda_prec_refinement_sloppy = QUDA_HALF_PRECISION;
        ip.cuda_prec_eigensolver = QUDA_SINGLE_PRECISION;
        ip.preserve_source = QUDA_PRESERVE_SOURCE_YES;
        ip.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
        ip.dirac_order = QUDA_DIRAC_ORDER;
        ip.input_location = QUDA_CPU_FIELD_LOCATION;
        ip.output_location = QUDA_CPU_FIELD_LOCATION;
        ip.tol = tol;
        ip.tol_restart = 5e3 * tol;
        ip.maxiter = 6000;
        ip.reliable_delta = 0.1;
        ip.compute_true_res = 1;
        ip.verbosity = QUDA_SILENT;
        ip.Ls = 1;
        return ip;
    };

    // Warmup QUDA, QUDA-MG, & Gauge-RICE on config 0 so JIT/tunecache/cuBLAS are 100% hot (fair timing!)
    load_raw_gauge(cfg_paths[0], gauge_buf, gauge_doubles * sizeof(double));
    loadGaugeQuda(gauge_ptrs, &gp);
    cudaMemcpy(d_U_eo, gauge_buf.data(), 4 * V * 9 * sizeof(double2), cudaMemcpyHostToDevice);
    qdp_eo_f64_to_lex_f32_gpu(d_U_eo, d_U_lex, L, false, 0);
    gr_neural->setup(d_U_lex, 0.1560f, false, 0);
    gr_class->setup(d_U_lex, 0.1560f, false, 0);

    auto make_mg_param = [&](QudaInvertParam &mg_ip_ref) {
        mg_ip_ref.gcrNkrylov = 10;
        mg_ip_ref.solution_type = QUDA_MAT_SOLUTION;
        mg_ip_ref.cuda_prec = QUDA_SINGLE_PRECISION;
        mg_ip_ref.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
        mg_ip_ref.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
        QudaMultigridParam mgp = newQudaMultigridParam();
        mgp.invert_param = &mg_ip_ref;
        mgp.n_level = 2;
        mgp.setup_type = QUDA_NULL_VECTOR_SETUP;
        mgp.pre_orthonormalize = QUDA_BOOLEAN_FALSE;
        mgp.post_orthonormalize = QUDA_BOOLEAN_TRUE;
        mgp.compute_null_vector = QUDA_COMPUTE_NULL_VECTOR_YES;
        mgp.generate_all_levels = QUDA_BOOLEAN_TRUE;
        mgp.run_verify = QUDA_BOOLEAN_FALSE;
        for (int d = 0; d < 4; ++d) mgp.geo_block_size[0][d] = 4;
        mgp.n_vec[0] = 24;
        mgp.spin_block_size[0] = 2;
        mgp.nu_pre[0] = 0;
        mgp.nu_post[0] = 4;
        mgp.smoother[0] = QUDA_MR_INVERTER;
        mgp.smoother_tol[0] = 0.25;
        mgp.smoother_solve_type[0] = QUDA_DIRECT_PC_SOLVE;
        mgp.setup_inv_type[0] = QUDA_BICGSTAB_INVERTER;
        mgp.setup_tol[0] = 5e-6;
        mgp.setup_maxiter[0] = 500;
        mgp.num_setup_iter[0] = 1;
        mgp.n_block_ortho[0] = 1;
        mgp.precision_null[0] = QUDA_SINGLE_PRECISION;
        mgp.coarse_solver[0] = QUDA_GCR_INVERTER;
        mgp.coarse_solver_tol[0] = 0.25;
        mgp.coarse_solver_maxiter[0] = 16;
        mgp.coarse_grid_solution_type[0] = QUDA_MATPC_SOLUTION;
        mgp.location[0] = QUDA_CUDA_FIELD_LOCATION;
        mgp.setup_location[0] = QUDA_CUDA_FIELD_LOCATION;

        mgp.smoother[1] = QUDA_GCR_INVERTER;
        mgp.smoother_tol[1] = 0.25;
        mgp.smoother_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
        mgp.coarse_solver[1] = QUDA_GCR_INVERTER;
        mgp.coarse_solver_tol[1] = 0.25;
        mgp.coarse_solver_maxiter[1] = 16;
        mgp.coarse_grid_solution_type[1] = QUDA_MATPC_SOLUTION;
        mgp.location[1] = QUDA_CUDA_FIELD_LOCATION;
        mgp.setup_location[1] = QUDA_CUDA_FIELD_LOCATION;
        for (int lv = 0; lv < QUDA_MAX_MG_LEVEL; ++lv) {
            mgp.cycle_type[lv] = QUDA_MG_CYCLE_RECURSIVE;
            mgp.verbosity[lv] = QUDA_SILENT;
            mgp.transfer_type[lv] = QUDA_TRANSFER_AGGREGATE;
            mgp.n_vec_batch[lv] = 1;
            mgp.omega[lv] = 0.85;
            mgp.setup_ca_basis[lv] = QUDA_POWER_BASIS;
            mgp.setup_ca_basis_size[lv] = 4;
            mgp.coarse_solver_ca_basis[lv] = QUDA_POWER_BASIS;
            mgp.coarse_solver_ca_basis_size[lv] = 4;
            mgp.smoother_halo_precision[lv] = QUDA_INVALID_PRECISION;
        }
        return mgp;
    };

    fill_random_spinor_f64(h_src, 12345);
    {
        auto ip_w = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, 0.1560);
        invertQuda(h_sol.data(), h_src.data(), &ip_w);
        auto ip_wcg = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, 0.1560);
        invertQuda(h_sol.data(), h_src.data(), &ip_wcg);
        // Warmup QUDA-MG autotuner once before timed loop!
        QudaInvertParam mg_ip_w = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_SOLVE, 0.1560);
        QudaMultigridParam mgp_w = make_mg_param(mg_ip_w);
        void *mg_w = newMultigridQuda(&mgp_w);
        QudaInvertParam ip_mg_w = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_PC_SOLVE, 0.1560);
        ip_mg_w.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
        ip_mg_w.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
        ip_mg_w.preconditioner = mg_w;
        ip_mg_w.inv_type_precondition = QUDA_MG_INVERTER;
        ip_mg_w.gcrNkrylov = 10;
        ip_mg_w.maxiter = 500;
        invertQuda(h_sol.data(), h_src.data(), &ip_mg_w);
        destroyMultigridQuda(mg_w);
    }

    // Prepare SoA FP32 RHS for Gauge-RICE
    std::vector<float2> h_b_soa(12 * V);
    for (size_t i = 0; i < 12 * V; ++i) h_b_soa[i] = make_float2((float)h_src[2*i], (float)h_src[2*i + 1]);
    cudaMemcpy(d_b_soa, h_b_soa.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);

    printf("\n========================================================================================================================\n");
    printf("  4-WAY PURE C++ BENCHMARK ON REAL 32^4 DYNAMICAL QCD (%zu Held-Out Configs, tol=%.1e, NVIDIA GB10 sm_121)\n", cfg_paths.size(), tol);
    printf("  Model: %s\n", gr_neural->name().c_str());
    printf("========================================================================================================================\n");

    std::ofstream jf(out_json);
    jf << "{\n  \"n_configs\": " << cfg_paths.size() << ",\n  \"tol\": " << tol << ",\n  \"model\": \"" << gr_neural->name() << "\",\n  \"results\": [\n";

    for (size_t ki = 0; ki < kappas.size(); ++ki) {
        double kappa = kappas[ki];
        double cg_ms = 0, cg_it = 0, cg_res = 0;
        double bi_ms = 0, bi_it = 0, bi_res = 0;
        double qmg_setup = 0, qmg_solve = 0, qmg_it = 0, qmg_res = 0;
        double cl_setup = 0, cl_solve = 0, cl_it = 0, cl_res = 0;
        double gr_setup = 0, gr_solve = 0, gr_it = 0, gr_res = 0;

        for (size_t ci = 0; ci < cfg_paths.size(); ++ci) {
            load_raw_gauge(cfg_paths[ci], gauge_buf, gauge_doubles * sizeof(double));
            freeGaugeQuda();
            loadGaugeQuda(gauge_ptrs, &gp);
            cudaMemcpy(d_U_eo, gauge_buf.data(), 4 * V * 9 * sizeof(double2), cudaMemcpyHostToDevice);
            qdp_eo_f64_to_lex_f32_gpu(d_U_eo, d_U_lex, L, false, 0);

            fill_random_spinor_f64(h_src, 1000 + ci * 31 + ki * 7);
            for (size_t i = 0; i < 12 * V; ++i) h_b_soa[i] = make_float2((float)h_src[2*i], (float)h_src[2*i + 1]);
            cudaMemcpy(d_b_soa, h_b_soa.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);

            // 1. QUDA EO-CG (HMC M_ee^dag M_ee)
            {
                auto ip = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, kappa);
                invertQuda(h_sol.data(), h_src.data(), &ip);
                cg_ms += ip.secs * 1e3; cg_it += ip.iter; cg_res = std::max(cg_res, ip.true_res[0]);
            }
            // 2. QUDA EO-BiCGstab (Direct M_ee)
            {
                auto ip = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, kappa);
                invertQuda(h_sol.data(), h_src.data(), &ip);
                bi_ms += ip.secs * 1e3; bi_it += ip.iter; bi_res = std::max(bi_res, ip.true_res[0]);
            }
            // 3. QUDA Adaptive Multigrid (QUDA_MULTIGRID=ON, 2-level 4^4, nvec=24, GCR+MG)
            {
                QudaInvertParam mg_ip = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_SOLVE, kappa);
                QudaMultigridParam mgp = make_mg_param(mg_ip);

                auto ts0 = std::chrono::steady_clock::now();
                void *mg_prec = newMultigridQuda(&mgp);
                double ms_s = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

                QudaInvertParam ip_mg = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_PC_SOLVE, kappa);
                ip_mg.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
                ip_mg.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
                ip_mg.preconditioner = mg_prec;
                ip_mg.inv_type_precondition = QUDA_MG_INVERTER;
                ip_mg.gcrNkrylov = 10;
                ip_mg.maxiter = 500;
                invertQuda(h_sol.data(), h_src.data(), &ip_mg);
                destroyMultigridQuda(mg_prec);

                qmg_setup += ms_s;
                qmg_solve += ip_mg.secs * 1e3;
                qmg_it += ip_mg.iter;
                qmg_res = std::max(qmg_res, ip_mg.true_res[0]);
            }
            // 4. Pure C++ Classical Polar-APE6 MG
            {
                double ms_s = gr_class->setup(d_U_lex, (float)kappa, false, 0);
                auto sr = gr_class->solve_direct(d_x_soa, d_b_soa, (float)kappa, false, tol, 200, 0);
                cl_setup += ms_s; cl_solve += sr.solve_ms; cl_it += sr.iters; cl_res = std::max(cl_res, sr.true_res);
            }
            // 5. Pure C++ Gauge-RICE Neural MG (EXP08 19.55M .grice)
            {
                double ms_s = gr_neural->setup(d_U_lex, (float)kappa, false, 0);
                auto sr = gr_neural->solve_direct(d_x_soa, d_b_soa, (float)kappa, false, tol, 200, 0);
                gr_setup += ms_s; gr_solve += sr.solve_ms; gr_it += sr.iters; gr_res = std::max(gr_res, sr.true_res);
            }
        }

        double nc = (double)cfg_paths.size();
        cg_ms /= nc; cg_it /= nc;
        bi_ms /= nc; bi_it /= nc;
        qmg_setup /= nc; qmg_solve /= nc; qmg_it /= nc;
        cl_setup /= nc; cl_solve /= nc; cl_it /= nc;
        gr_setup /= nc; gr_solve /= nc; gr_it /= nc;

        printf("\n--- kappa = %.4f ---\n", kappa);
        printf("  QUDA EO-CG     (HMC)    : %7.1f it | setup=    0.0 ms | solve=%8.1f ms | 1-RHS=%8.1f ms | 12-RHS=%8.1f ms | res=%.2e\n",
               cg_it, cg_ms, cg_ms, 12*cg_ms, cg_res);
        printf("  QUDA EO-BiCG   (Direct) : %7.1f it | setup=    0.0 ms | solve=%8.1f ms | 1-RHS=%8.1f ms | 12-RHS=%8.1f ms | res=%.2e\n",
               bi_it, bi_ms, bi_ms, 12*bi_ms, bi_res);
        printf("  QUDA Multigrid (nvec=24): %7.1f it | setup=%7.1f ms | solve=%8.1f ms | 1-RHS=%8.1f ms | 12-RHS=%8.1f ms | res=%.2e\n",
               qmg_it, qmg_setup, qmg_solve, qmg_setup + qmg_solve, qmg_setup + 12*qmg_solve, qmg_res);
        printf("  C++ Classical APE6 MG   : %7.1f it | setup=%7.1f ms | solve=%8.1f ms | 1-RHS=%8.1f ms | 12-RHS=%8.1f ms | res=%.2e\n",
               cl_it, cl_setup, cl_solve, cl_setup + cl_solve, cl_setup + 12*cl_solve, cl_res);
        printf("  C++ Gauge-RICE 19.55M   : %7.1f it | setup=%7.1f ms | solve=%8.1f ms | 1-RHS=%8.1f ms | 12-RHS=%8.1f ms | res=%.2e\n",
               gr_it, gr_setup, gr_solve, gr_setup + gr_solve, gr_setup + 12*gr_solve, gr_res);

        jf << "    {\"kappa\": " << kappa
           << ", \"quda_cg_it\": " << cg_it << ", \"quda_cg_ms\": " << cg_ms << ", \"quda_cg_res\": " << cg_res
           << ", \"quda_bicg_it\": " << bi_it << ", \"quda_bicg_ms\": " << bi_ms << ", \"quda_bicg_res\": " << bi_res
           << ", \"quda_mg_it\": " << qmg_it << ", \"quda_mg_setup_ms\": " << qmg_setup << ", \"quda_mg_solve_ms\": " << qmg_solve << ", \"quda_mg_res\": " << qmg_res
           << ", \"cpp_class_it\": " << cl_it << ", \"cpp_class_setup_ms\": " << cl_setup << ", \"cpp_class_solve_ms\": " << cl_solve << ", \"cpp_class_res\": " << cl_res
           << ", \"cpp_gr_it\": " << gr_it << ", \"cpp_gr_setup_ms\": " << gr_setup << ", \"cpp_gr_solve_ms\": " << gr_solve << ", \"cpp_gr_res\": " << gr_res
           << "}" << (ki + 1 < kappas.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    printf("\nSaved JSON benchmark to %s\n", out_json.c_str());

    cudaFree(d_U_eo); cudaFree(d_U_lex); cudaFree(d_b_soa); cudaFree(d_x_soa);
    freeGaugeQuda();
    endQuda();
    return 0;
}
