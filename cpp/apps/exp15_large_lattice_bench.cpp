// exp15_large_lattice_bench.cpp — Memory-Safe Large-Lattice Physical-Sea-Quark Benchmark (48^4 & 64^4)
//
// Strictly enforces /proc/meminfo MemAvailable >= min_headroom_gb (default 35 GiB) before EVERY stage.
// Never calls initQuda() twice in one process (clean --mode all | krylov_mg | gr | exp13)!
// In --mode exp13, Gauge-RICE generates the 24 near-null vectors, stages them to host RAM, and FREES
// all Gauge-RICE GPU buffers BEFORE initQuda() / QUDA-MG runs (caps 48^4 peak RAM to ~68 GiB!).

#include <quda.h>
#include <color_spinor_field.h>
#include <multigrid.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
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

static bool check_mem_budget(double need_gb, double min_headroom_gb, const char *stage) {
    double avail = get_mem_available_gb();
    printf("  [MEM-GUARD] Stage %-28s | MemAvailable = %5.1f GiB | EstNeed = %5.1f GiB | Floor = %4.1f GiB -> ",
           stage, avail, need_gb, min_headroom_gb);
    if (avail - need_gb < min_headroom_gb) {
        printf("SKIP (safety guardrail!)\n"); fflush(stdout); return false;
    }
    printf("OK (est rem = %.1f GiB)\n", avail - need_gb); fflush(stdout);
    return true;
}

static bool build_tiled_gauge_qdp_eo(const std::string &path32, int L, std::vector<double> &out_eo) {
    const int L0 = 32;
    const size_t V0 = (size_t)L0 * L0 * L0 * L0, V0h = V0 >> 1;
    std::vector<double> buf32(4 * V0 * 18);
    FILE *f = fopen(path32.c_str(), "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path32.c_str()); return false; }
    size_t nr = fread(buf32.data(), sizeof(double), buf32.size(), f);
    fclose(f);
    if (nr != buf32.size()) return false;

    const size_t V = (size_t)L * L * L * L, Vh = V >> 1;
    out_eo.assign(4 * V * 18, 0.0);
    for (int t = 0; t < L; ++t) {
        int t0 = t & 31;
        for (int z = 0; z < L; ++z) {
            int z0 = z & 31;
            for (int y = 0; y < L; ++y) {
                int y0 = y & 31;
                for (int x = 0; x < L; ++x) {
                    int x0 = x & 31;
                    size_t lex  = (((size_t)t * L + z) * L + y) * L + x;
                    size_t lex0 = (((size_t)t0 * L0 + z0) * L0 + y0) * L0 + x0;
                    size_t eo  = ((x + y + z + t) & 1) * Vh + (lex >> 1);
                    size_t eo0 = ((x0 + y0 + z0 + t0) & 1) * V0h + (lex0 >> 1);
                    for (int mu = 0; mu < 4; ++mu) {
                        memcpy(&out_eo[((size_t)mu * V + eo) * 18], &buf32[((size_t)mu * V0 + eo0) * 18], 18 * sizeof(double));
                    }
                }
            }
        }
    }
    return true;
}

static void fill_random_spinor_f64(std::vector<double> &v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    double n2 = 0.0;
    for (size_t i = 0; i < v.size(); ++i) { v[i] = dist(rng); n2 += v[i] * v[i]; }
    double inv = 1.0 / std::sqrt(n2);
    for (size_t i = 0; i < v.size(); ++i) v[i] *= inv;
}

static void fill_random_soa_f32(std::vector<float2> &v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    double n2 = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        float r = dist(rng), im = dist(rng);
        v[i] = make_float2(r, im);
        n2 += (double)r * r + (double)im * im;
    }
    float inv = (float)(1.0 / std::sqrt(n2));
    for (auto &x : v) { x.x *= inv; x.y *= inv; }
}

struct Row {
    std::string method;
    int L = 48;
    double kappa = 0.0;
    double iters = 0.0;
    double setup_s = 0.0;
    double solve_s = 0.0;
    double wall_1rhs_s = 0.0;
    double wall_12rhs_s = 0.0;
    double res = 0.0;
    double mem_avail_gb = 0.0;
    bool pass = false;
};

int main(int argc, char **argv) {
    int L = 48;
    std::string mode = "krylov_mg_gr"; // krylov_mg_gr | krylov_only | exp13_only
    std::string cfg32 = "";
    std::string w_exp08 = "weights/exp19b_contender16_rope_1500.grice";
    std::string out_json = "results/EXP15_L48_BENCH.json";
    double min_headroom_gb = 35.0;
    double tol = 1e-6;
    int link_prec = 1, spinor_prec = 0, p_prec = 2;
    std::string tag = "GR_Standalone_EXP17_v33";
    std::vector<double> kappas = {0.1595, 0.1601, 0.1602};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--L") L = std::stoi(next());
        else if (a == "--mode") mode = next();
        else if (a == "--cfg32") cfg32 = next();
        else if (a == "--weights") w_exp08 = next();
        else if (a == "--out-json") out_json = next();
        else if (a == "--min-headroom-gb") min_headroom_gb = std::stod(next());
        else if (a == "--tol") tol = std::stod(next());
        else if (a == "--link-prec") link_prec = std::stoi(next());
        else if (a == "--spinor-prec") spinor_prec = std::stoi(next());
        else if (a == "--P-prec") p_prec = std::stoi(next());
        else if (a == "--tag") tag = next();
        else if (a == "--kappas") {
            kappas.clear();
            std::string ks = next();
            size_t pos = 0;
            while (pos < ks.size()) {
                size_t comma = ks.find(',', pos);
                if (comma == std::string::npos) comma = ks.size();
                kappas.push_back(std::stod(ks.substr(pos, comma - pos)));
                pos = comma + 1;
            }
        }
    }

    const size_t V = (size_t)L * L * L * L;
    const size_t N12 = 12 * V;
    const double vol_ratio = (double)V / (double)(32ULL * 32 * 32 * 32);

    printf("\n========================================================================================================\n");
    printf("  EXP15: MEMORY-SAFE LARGE-LATTICE BENCHMARK (L=%d^4, V=%zu = %.2fx 32^4, mode=%s)\n",
           L, V, vol_ratio, mode.c_str());
    printf("  Initial MemAvailable = %.1f GiB | Safety Headroom Floor = %.1f GiB | tol = %.1e\n",
           get_mem_available_gb(), min_headroom_gb, tol);
    printf("========================================================================================================\n");
    fflush(stdout);

    double est_gauge_host_gb = (double)(4 * V * 18 * sizeof(double)) / (1024.0 * 1024.0 * 1024.0);
    double est_quda_cg_gb    = est_gauge_host_gb + (double)(4 * V * 12 * 4 + 8 * N12 * 8) / 1e9;
    double est_gr_gb         = (L == 48) ? 27.0 : (L == 32 ? 6.0 : 48.0);
    double est_mg_gb         = (L == 48) ? 62.0 : (L == 32 ? 5.0 : 195.0);

    std::vector<double> gauge_buf;
    if (!check_mem_budget(est_gauge_host_gb + 2.0, min_headroom_gb, "Load+Tile Gauge Field")) return 1;
    if (!build_tiled_gauge_qdp_eo(cfg32, L, gauge_buf)) return 1;
    printf("  Built %d^4 tiled gauge field (host %.2f GiB, MemAvail=%.1f GiB)\n", L, est_gauge_host_gb, get_mem_available_gb());
    fflush(stdout);

    std::vector<Row> rows;
    auto record = [&](const Row &r) {
        printf("  %-26s | k=%.4f | %6.1f it | Setup=%6.2fs | Solve=%6.2fs | 1-RHS=%6.2fs | 12-RHS=%7.2fs | res=%.2e (%s) | Avail=%.1fGiB\n",
               r.method.c_str(), r.kappa, r.iters, r.setup_s, r.solve_s, r.wall_1rhs_s, r.wall_12rhs_s,
               r.res, r.pass ? "PASS" : "FAIL", r.mem_avail_gb);
        fflush(stdout);
        rows.push_back(r);
    };

    double plaq_total = 0.0;
    double gr_equiv_classical = -1.0;

    auto make_gp = [&]() {
        QudaGaugeParam gp = newQudaGaugeParam();
        for (int d = 0; d < 4; ++d) gp.X[d] = L;
        gp.anisotropy = 1.0; gp.type = QUDA_WILSON_LINKS; gp.gauge_order = QUDA_QDP_GAUGE_ORDER;
        gp.t_boundary = QUDA_PERIODIC_T; gp.cpu_prec = QUDA_DOUBLE_PRECISION;
        gp.cuda_prec = QUDA_SINGLE_PRECISION; gp.reconstruct = QUDA_RECONSTRUCT_12;
        gp.cuda_prec_sloppy = QUDA_HALF_PRECISION; gp.reconstruct_sloppy = QUDA_RECONSTRUCT_12;
        gp.cuda_prec_precondition = QUDA_SINGLE_PRECISION; gp.reconstruct_precondition = QUDA_RECONSTRUCT_12;
        gp.cuda_prec_refinement_sloppy = QUDA_HALF_PRECISION; gp.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_12;
        gp.gauge_fix = QUDA_GAUGE_FIXED_NO; gp.ga_pad = 0;
        return gp;
    };
    auto make_ip = [&](QudaInverterType inv_type, QudaSolveType solve_type, double kappa) {
        QudaInvertParam ip = newQudaInvertParam();
        ip.dslash_type = QUDA_WILSON_DSLASH; ip.inv_type = inv_type; ip.solve_type = solve_type;
        ip.matpc_type = QUDA_MATPC_EVEN_EVEN; ip.solution_type = QUDA_MAT_SOLUTION;
        ip.mass_normalization = QUDA_KAPPA_NORMALIZATION; ip.solver_normalization = QUDA_DEFAULT_NORMALIZATION;
        ip.dagger = QUDA_DAG_NO; ip.kappa = kappa; ip.mass = 0.5 / kappa - 4.0;
        ip.cpu_prec = QUDA_DOUBLE_PRECISION; ip.cuda_prec = QUDA_SINGLE_PRECISION;
        ip.cuda_prec_sloppy = QUDA_HALF_PRECISION; ip.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
        ip.cuda_prec_refinement_sloppy = QUDA_HALF_PRECISION; ip.cuda_prec_eigensolver = QUDA_SINGLE_PRECISION;
        ip.preserve_source = QUDA_PRESERVE_SOURCE_YES; ip.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
        ip.dirac_order = QUDA_DIRAC_ORDER; ip.input_location = QUDA_CPU_FIELD_LOCATION; ip.output_location = QUDA_CPU_FIELD_LOCATION;
        ip.tol = tol; ip.tol_restart = 5e3 * tol; ip.maxiter = 6000; ip.reliable_delta = 0.1;
        ip.compute_true_res = 1; ip.verbosity = QUDA_SILENT; ip.Ls = 1;
        return ip;
    };
    auto make_mgp = [&](QudaInvertParam &mip, int sit) {
        mip.gcrNkrylov = 10; mip.solution_type = QUDA_MAT_SOLUTION;
        mip.cuda_prec = QUDA_SINGLE_PRECISION; mip.cuda_prec_sloppy = QUDA_SINGLE_PRECISION; mip.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
        QudaMultigridParam mgp = newQudaMultigridParam();
        mgp.invert_param = &mip; mgp.n_level = 2; mgp.setup_type = QUDA_NULL_VECTOR_SETUP;
        mgp.pre_orthonormalize = QUDA_BOOLEAN_FALSE; mgp.post_orthonormalize = QUDA_BOOLEAN_TRUE;
        mgp.compute_null_vector = QUDA_COMPUTE_NULL_VECTOR_YES; mgp.generate_all_levels = QUDA_BOOLEAN_TRUE; mgp.run_verify = QUDA_BOOLEAN_FALSE;
        for (int d = 0; d < 4; ++d) mgp.geo_block_size[0][d] = 4;
        mgp.n_vec[0] = 24; mgp.spin_block_size[0] = 2;
        mgp.nu_pre[0] = 0; mgp.nu_post[0] = 4;
        mgp.smoother[0] = QUDA_MR_INVERTER; mgp.smoother_tol[0] = 0.25; mgp.smoother_solve_type[0] = QUDA_DIRECT_PC_SOLVE;
        mgp.setup_inv_type[0] = QUDA_BICGSTAB_INVERTER; mgp.setup_tol[0] = 5e-6;
        mgp.setup_maxiter[0] = sit; mgp.setup_maxiter_refresh[0] = 0;
        mgp.num_setup_iter[0] = (sit > 0) ? 1 : 0;
        mgp.n_block_ortho[0] = 1; mgp.precision_null[0] = QUDA_SINGLE_PRECISION;
        mgp.coarse_solver[0] = QUDA_GCR_INVERTER; mgp.coarse_solver_tol[0] = 0.25; mgp.coarse_solver_maxiter[0] = 16;
        mgp.coarse_grid_solution_type[0] = QUDA_MATPC_SOLUTION;
        mgp.location[0] = QUDA_CUDA_FIELD_LOCATION; mgp.setup_location[0] = QUDA_CUDA_FIELD_LOCATION;
        mgp.smoother[1] = QUDA_GCR_INVERTER; mgp.smoother_tol[1] = 0.25; mgp.smoother_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
        mgp.coarse_solver[1] = QUDA_GCR_INVERTER; mgp.coarse_solver_tol[1] = 0.25; mgp.coarse_solver_maxiter[1] = 16;
        mgp.coarse_grid_solution_type[1] = QUDA_MATPC_SOLUTION;
        mgp.location[1] = QUDA_CUDA_FIELD_LOCATION; mgp.setup_location[1] = QUDA_CUDA_FIELD_LOCATION;
        for (int lv = 0; lv < QUDA_MAX_MG_LEVEL; ++lv) {
            mgp.cycle_type[lv] = QUDA_MG_CYCLE_RECURSIVE; mgp.verbosity[lv] = QUDA_SILENT;
            mgp.transfer_type[lv] = QUDA_TRANSFER_AGGREGATE; mgp.n_vec_batch[lv] = 1; mgp.omega[lv] = 0.85;
            mgp.setup_ca_basis[lv] = QUDA_POWER_BASIS; mgp.setup_ca_basis_size[lv] = 4;
            mgp.coarse_solver_ca_basis[lv] = QUDA_POWER_BASIS; mgp.coarse_solver_ca_basis_size[lv] = 4;
            mgp.smoother_halo_precision[lv] = QUDA_INVALID_PRECISION;
        }
        return mgp;
    };

    if (mode == "gr_only") {
        // Standalone Gauge-RICE large-lattice benchmark (no QUDA init needed!)
        if (check_mem_budget(est_gr_gb, min_headroom_gb, tag.c_str())) {
            float2 *d_U_lex = nullptr, *d_b = nullptr, *d_x = nullptr;
            cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
            cudaMalloc(&d_b, 12 * V * sizeof(float2));
            cudaMalloc(&d_x, 12 * V * sizeof(float2));
            {
                double2 *d_eo = nullptr;
                cudaMalloc(&d_eo, 4 * V * 9 * sizeof(double2));
                cudaMemcpy(d_eo, gauge_buf.data(), 4 * V * 9 * sizeof(double2), cudaMemcpyHostToDevice);
                qdp_eo_f64_to_lex_f32_gpu(d_eo, d_U_lex, L, false, 0);
                cudaDeviceSynchronize();
                cudaFree(d_eo);
                std::vector<double>().swap(gauge_buf); // Free 9.66 GiB host gauge on 64^4!
            }
            {
                std::vector<float2> hb(12 * V);
                std::mt19937_64 rng(15001);
                std::normal_distribution<float> nd(0.f, 1.f);
                double n2 = 0.0;
                for (auto &v : hb) { v = make_float2(nd(rng), nd(rng)); n2 += (double)v.x * v.x + (double)v.y * v.y; }
                float inv = (float)(1.0 / std::sqrt(n2));
                for (auto &v : hb) { v.x *= inv; v.y *= inv; }
                cudaMemcpy(d_b, hb.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);
            }

            PrecondConfig pcfg;
            pcfg.L = L; pcfg.weights_path = w_exp08;
            pcfg.nu_post = 6; pcfg.coarse_iters = 24; pcfg.smoother_mode = 2; pcfg.omega_sor = 1.0f;
            pcfg.link_prec = link_prec; pcfg.spinor_prec = spinor_prec; pcfg.P_prec = p_prec;
            auto gr = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, pcfg);
            double mem_after_alloc = get_mem_available_gb();
            for (double kappa : kappas) {
                double setup_ms = gr->setup(d_U_lex, (float)kappa, false, 0);
                double mem_after_setup = get_mem_available_gb();
                auto sr = gr->solve_direct(d_x, d_b, (float)kappa, false, tol, 250, 0);
                double mem_after_solve = get_mem_available_gb();
                double setup_s = setup_ms * 1e-3, solve_s = sr.solve_ms * 1e-3;
                record(Row{tag, L, kappa, (double)sr.iters, setup_s, solve_s,
                           setup_s + solve_s, setup_s + 12.0 * solve_s, sr.true_res, mem_after_solve, sr.converged});
                printf("  [%d^4 MEM k=%.4f] MemAvail: after_alloc=%.1f GiB | after_setup=%.1f GiB | after_solve=%.1f GiB\n",
                       L, kappa, mem_after_alloc, mem_after_setup, mem_after_solve);
            }
            gr.reset();
            cudaFree(d_U_lex); cudaFree(d_b); cudaFree(d_x);
        }
    } else if (mode == "krylov_mg_gr" || mode == "krylov_only") {
        // STAGE 1 & 2: Single QUDA session
        if (check_mem_budget(est_quda_cg_gb, min_headroom_gb, "QUDA_EO_CG + BiCGstab")) {
            int grid[4] = {1, 1, 1, 1};
            initCommsGridQuda(4, grid, nullptr, nullptr);
            initQuda(0);
            setVerbosityQuda(QUDA_SILENT, "", stdout);

            QudaGaugeParam gp = make_gp();
            void *gauge_ptrs[4];
            for (int d = 0; d < 4; ++d) gauge_ptrs[d] = gauge_buf.data() + (size_t)d * V * 18;
            loadGaugeQuda(gauge_ptrs, &gp);

            double plaq[3] = {0, 0, 0};
            plaqQuda(plaq);
            plaq_total = plaq[0];
            printf("  [%d^4 GAUGE PLAQUETTE] <P> = %.6f (spatial=%.6f, temporal=%.6f) | MemAvail=%.1f GiB\n",
                   L, plaq[0], plaq[1], plaq[2], get_mem_available_gb());
            fflush(stdout);

            std::vector<double> h_src(V * 24), h_sol(V * 24);
            fill_random_spinor_f64(h_src, 15001);
            // Warmup once
            {
                auto ip1 = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, 0.1560);
                invertQuda(h_sol.data(), h_src.data(), &ip1);
                auto ip2 = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, 0.1560);
                invertQuda(h_sol.data(), h_src.data(), &ip2);
            }
            for (double kappa : kappas) {
                {
                    auto ip = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, kappa);
                    invertQuda(h_sol.data(), h_src.data(), &ip);
                    record(Row{"QUDA_EO_CG", L, kappa, (double)ip.iter, 0.0, ip.secs, ip.secs, 12.0 * ip.secs,
                               ip.true_res[0], get_mem_available_gb(), ip.true_res[0] <= tol * 1.05});
                }
                {
                    auto ip = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, kappa);
                    invertQuda(h_sol.data(), h_src.data(), &ip);
                    record(Row{"QUDA_EO_BiCGstab", L, kappa, (double)ip.iter, 0.0, ip.secs, ip.secs, 12.0 * ip.secs,
                               ip.true_res[0], get_mem_available_gb(), ip.true_res[0] <= tol * 1.05});
                }
            }
            if (mode == "krylov_mg_gr" && check_mem_budget(est_mg_gb, min_headroom_gb, "QUDA_MG_Rand_64it")) {
                for (double kappa : kappas) {
                    QudaInvertParam mip = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_SOLVE, kappa);
                    QudaMultigridParam mp = make_mgp(mip, 64);
                    auto t0 = std::chrono::steady_clock::now();
                    void *rmg = newMultigridQuda(&mp);
                    cudaDeviceSynchronize();
                    double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    auto ipm = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_PC_SOLVE, kappa);
                    ipm.cuda_prec_sloppy = QUDA_SINGLE_PRECISION; ipm.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
                    ipm.preconditioner = rmg; ipm.inv_type_precondition = QUDA_MG_INVERTER;
                    ipm.gcrNkrylov = 10; ipm.maxiter = 500;
                    invertQuda(h_sol.data(), h_src.data(), &ipm);
                    double av = get_mem_available_gb();
                    destroyMultigridQuda(rmg);
                    record(Row{"QUDA_MG_Rand_64it", L, kappa, (double)ipm.iter, setup_s, ipm.secs,
                               setup_s + ipm.secs, setup_s + 12.0 * ipm.secs, ipm.true_res[0], av, ipm.true_res[0] <= tol * 1.05});
                }
            }
            freeGaugeQuda();
            endQuda();
            cudaDeviceSynchronize();
            printf("  [MEM-GUARD] Released QUDA cleanly -> MemAvailable = %.1f GiB\n", get_mem_available_gb());
            fflush(stdout);
        }

        // STAGE 3: Pure C++ Gauge-RICE Standalone (EXP08 ZERO-SHOT on L^4!)
        if (mode == "krylov_mg_gr" && check_mem_budget(est_gr_gb, min_headroom_gb, "GaugeRICE_Standalone_EXP08")) {
            double2 *d_U_eo = nullptr;
            float2 *d_U_lex = nullptr, *d_b = nullptr, *d_x = nullptr;
            cudaMalloc(&d_U_eo,  4 * V * 9 * sizeof(double2));
            cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
            cudaMemcpy(d_U_eo, gauge_buf.data(), 4 * V * 9 * sizeof(double2), cudaMemcpyHostToDevice);
            qdp_eo_f64_to_lex_f32_gpu(d_U_eo, d_U_lex, L, false, 0);
            cudaDeviceSynchronize();
            cudaFree(d_U_eo);

            cudaMalloc(&d_b, N12 * sizeof(float2));
            cudaMalloc(&d_x, N12 * sizeof(float2));
            {
                std::vector<float2> hb(N12);
                fill_random_soa_f32(hb, 15002);
                cudaMemcpy(d_b, hb.data(), N12 * sizeof(float2), cudaMemcpyHostToDevice);
            }

            PrecondConfig cfg;
            cfg.L = L; cfg.weights_path = w_exp08;
            cfg.nu_post = 6; cfg.coarse_iters = 24; cfg.smoother_mode = 2; cfg.omega_sor = 1.0f;
            auto gr = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);
            gr->setup(d_U_lex, 0.1595f, false, 0);
            gr->solve_direct(d_x, d_b, 0.1595f, false, tol, 250, 0);

            for (double kappa : kappas) {
                double sm_s = gr->setup(d_U_lex, (float)kappa, false, 0) * 1e-3;
                double reuse_s = gr->setup(d_U_lex, (float)kappa, true, 0) * 1e-3;
                auto sr = gr->solve_direct(d_x, d_b, (float)kappa, false, tol, 250, 0);
                double av = get_mem_available_gb();
                record(Row{"GR_Standalone_Direct", L, kappa, (double)sr.iters, sm_s, sr.solve_ms * 1e-3,
                           sm_s + sr.solve_ms * 1e-3, sm_s + 12.0 * sr.solve_ms * 1e-3, sr.true_res, av,
                           sr.converged && sr.true_res <= tol * 1.05});
                // Also record reuse_basis HMC force solve time (2 direct solves: D^dag + D at inner_tol=2e-4!)
                auto s1 = gr->solve_direct(d_x, d_b, (float)kappa, true,  1e-4, 250, 0);
                auto s2 = gr->solve_direct(d_x, d_b, (float)kappa, false, 1e-4, 250, 0);
                double hmc_slv = (s1.solve_ms + s2.solve_ms) * 1e-3;
                record(Row{"GR_HMC_Force_Pass1", L, kappa, (double)(s1.iters + s2.iters), reuse_s, hmc_slv,
                           reuse_s + hmc_slv, sm_s + 12.0 * hmc_slv, std::max(s1.true_res, s2.true_res),
                           get_mem_available_gb(), s1.converged && s2.converged});
            }
            gr.reset();
            cudaFree(d_U_lex); cudaFree(d_b); cudaFree(d_x);
            cudaDeviceSynchronize();
        }
    } else if (mode == "exp13_only") {
        // ULTRA-SAFE MEMORY-STAGED EXP13 ON LARGE LATTICE:
        //   Phase A: Gauge-RICE generates 24 null vectors (k=4) -> stages to 12.2 GiB host buffer -> FREES GR (27 GiB)!
        //   Phase B: Single initQuda() -> builds QUDA-MG from staged vectors -> solves! Peak <= 72 GiB (> 40 GiB free)!
        double stage_host_gb = (double)(24ULL * N12 * sizeof(float2)) / (1024.0 * 1024.0 * 1024.0);
        if (!check_mem_budget(std::max(est_gr_gb + stage_host_gb, est_mg_gb + stage_host_gb), min_headroom_gb, "EXP13_Staged_Peak")) {
            return 0;
        }
        // Run one kappa at a time? No — single initQuda() can only run once! So we run ALL kappas' Phase A first?
        // Better: run the flagship light-quark kappas one per process OR stage 24 vectors for 1 kappa per run (~12.2 GiB)!
        double kappa = kappas[0];
        std::vector<std::vector<float2>> staged_B(24, std::vector<float2>(N12));
        double gr_nullgen_s = 0.0;

        // Phase A: Pure Gauge-RICE NullGen (ZERO QUDA memory allocated!)
        {
            double2 *d_U_eo = nullptr;
            float2 *d_U_lex = nullptr, *d_vec_f32 = nullptr, *d_v = nullptr, *d_Dv = nullptr, *d_z = nullptr;
            cudaMalloc(&d_U_eo,  4 * V * 9 * sizeof(double2));
            cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
            cudaMemcpy(d_U_eo, gauge_buf.data(), 4 * V * 9 * sizeof(double2), cudaMemcpyHostToDevice);
            qdp_eo_f64_to_lex_f32_gpu(d_U_eo, d_U_lex, L, false, 0);
            cudaFree(d_U_eo);

            cudaMalloc(&d_vec_f32, N12 * sizeof(float2));
            cudaMalloc(&d_v, N12 * sizeof(float2));
            cudaMalloc(&d_Dv, N12 * sizeof(float2));
            cudaMalloc(&d_z, N12 * sizeof(float2));

            PrecondConfig cfg;
            cfg.L = L; cfg.weights_path = w_exp08;
            cfg.nu_post = 6; cfg.coarse_iters = 24; cfg.smoother_mode = 2; cfg.omega_sor = 1.0f;
            auto gr = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);
            gr->setup(d_U_lex, (float)kappa, false, 0); // warmup

            cublasHandle_t cub; cublasCreate(&cub);
            const float minus_one = -1.0f;
            std::vector<float2> h_eta(N12);

            auto ts0 = std::chrono::steady_clock::now();
            gr->setup(d_U_lex, (float)kappa, false, 0);
            gr_nullgen_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

            for (int k = 0; k < 24; ++k) {
                fill_random_soa_f32(h_eta, 7000 + k * 131);
                cudaMemcpy(d_v, h_eta.data(), N12 * sizeof(float2), cudaMemcpyHostToDevice);
                cudaDeviceSynchronize();
                auto tk0 = std::chrono::steady_clock::now();
                gr->apply_D_f32(d_v, d_Dv, (float)kappa, false, 0);
                gr->solve_direct(d_z, d_Dv, (float)kappa, false, 1e-4, 4, 0);
                cublasSaxpy(cub, (int)(2 * N12), &minus_one, (const float*)d_z, 1, (float*)d_v, 1);
                gr_soa_f32_to_quda_full_eo_f32(d_v, L, d_vec_f32, 0);
                cudaDeviceSynchronize();
                gr_nullgen_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tk0).count();
                cudaMemcpy(staged_B[k].data(), d_vec_f32, N12 * sizeof(float2), cudaMemcpyDeviceToHost);
            }
            cublasDestroy(cub);
            gr.reset();
            cudaFree(d_U_lex); cudaFree(d_vec_f32); cudaFree(d_v); cudaFree(d_Dv); cudaFree(d_z);
            cudaDeviceSynchronize();
            printf("  [EXP13 Phase A] Generated 24 null vectors on %d^4 in %.2f s, FREED Gauge-RICE -> MemAvail = %.1f GiB\n",
                   L, gr_nullgen_s, get_mem_available_gb());
            fflush(stdout);
        }

        // Phase B: Single initQuda() -> inject staged_B into QUDA-MG -> solve!
        {
            int grid[4] = {1, 1, 1, 1};
            initCommsGridQuda(4, grid, nullptr, nullptr);
            initQuda(0);
            setVerbosityQuda(QUDA_SILENT, "", stdout);

            QudaGaugeParam gp = make_gp();
            void *gauge_ptrs[4];
            for (int d = 0; d < 4; ++d) gauge_ptrs[d] = gauge_buf.data() + (size_t)d * V * 18;
            loadGaugeQuda(gauge_ptrs, &gp);

            std::vector<double> h_src(V * 24), h_sol(V * 24);
            fill_random_spinor_f64(h_src, 15001);

            QudaInvertParam s_ip = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_SOLVE, kappa);
            QudaMultigridParam s_mp = make_mgp(s_ip, 0);
            void *mg_shell = newMultigridQuda(&s_mp);
            auto *mg_solver = static_cast<quda::multigrid_solver*>(mg_shell);

            quda::ColorSpinorParam hParam(mg_solver->B[0]);
            hParam.location = QUDA_CPU_FIELD_LOCATION; hParam.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
            hParam.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS; hParam.setPrecision(QUDA_SINGLE_PRECISION);
            hParam.create = QUDA_REFERENCE_FIELD_CREATE;

            auto tu0 = std::chrono::steady_clock::now();
            for (int k = 0; k < 24; ++k) {
                hParam.v = staged_B[k].data();
                quda::ColorSpinorField h_src_k(hParam);
                mg_solver->B[k] = h_src_k;
            }
            staged_B.clear(); staged_B.shrink_to_fit(); // free 12.2 GiB host staging immediately!
            s_mp.thin_update_only = QUDA_BOOLEAN_FALSE;
            updateMultigridQuda(mg_shell, &s_mp);
            cudaDeviceSynchronize();
            double quda_coarse_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
            double total_setup_s = gr_nullgen_s + quda_coarse_s;

            auto ipm = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_PC_SOLVE, kappa);
            ipm.cuda_prec_sloppy = QUDA_SINGLE_PRECISION; ipm.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
            ipm.preconditioner = mg_shell; ipm.inv_type_precondition = QUDA_MG_INVERTER;
            ipm.gcrNkrylov = 10; ipm.maxiter = 500;
            invertQuda(h_sol.data(), h_src.data(), &ipm);
            double av = get_mem_available_gb();
            record(Row{"EXP13_GR_Null4_24v", L, kappa, (double)ipm.iter, total_setup_s, ipm.secs,
                       total_setup_s + ipm.secs, total_setup_s + 12.0 * ipm.secs, ipm.true_res[0], av, ipm.true_res[0] <= tol * 1.05});

            destroyMultigridQuda(mg_shell);
            freeGaugeQuda();
            endQuda();
        }
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"exp_id\": \"EXP15_LARGE_LATTICE\",\n  \"L\": " << L << ",\n  \"mode\": \"" << mode << "\",\n  \"V\": " << V
       << ",\n  \"vol_ratio_vs_32\": " << vol_ratio << ",\n  \"plaq\": " << plaq_total << ",\n  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto &r = rows[i];
        jf << "    {\"method\": \"" << r.method << "\", \"L\": " << r.L << ", \"kappa\": " << r.kappa
           << ", \"iters\": " << r.iters << ", \"setup_s\": " << r.setup_s << ", \"solve_s\": " << r.solve_s
           << ", \"wall_1rhs_s\": " << r.wall_1rhs_s << ", \"wall_12rhs_s\": " << r.wall_12rhs_s
           << ", \"res\": " << r.res << ", \"pass\": " << (r.pass ? "true" : "false")
           << ", \"mem_avail_gb\": " << r.mem_avail_gb << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    printf("\nSaved EXP15 JSON -> %s (Final MemAvailable = %.1f GiB)\n", out_json.c_str(), get_mem_available_gb());
    return 0;
}
